import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

/// Counts the GPU jobs inside the backend at once, and the releases that arrive while one runs.
private actor GPUGauge {
    private(set) var current = 0, peak = 0, finished = 0, releasesDuringAJob = 0, releases = 0
    func enter() { current += 1; peak = max(peak, current) }
    func leave() { current -= 1; finished += 1 }
    func release() {
        releases += 1
        if current > 0 { releasesDuringAJob += 1 }
    }
}

/// The stub with GPU jobs that take a moment, like the real ones.
private struct SlowBackend: EngineBackend {
    let gauge: GPUGauge
    var duration: Duration = .milliseconds(60)
    let stub = StubBackend()
    var name: String { "slow" }
    var capabilities: EngineCapabilities { .all }

    private func job<T: Sendable>(_ work: () async throws -> T) async throws -> T {
        await gauge.enter()
        try? await Task.sleep(for: duration)
        await gauge.leave()
        return try await work()
    }

    func generate(_ request: GenerationRequest, progress: ProgressHandler?) async throws -> GenerationResult {
        try await job { try await stub.generate(request, progress: progress) }
    }
    func enhancePrompt(_ request: PromptEnhanceRequest, progress: ProgressHandler?) async throws -> String { try await job { "a longer prompt" } }
    func chat(_ request: ChatRequest, progress: ProgressHandler?, onText: TextStreamHandler?) async throws -> String { try await job { "hello" } }
    func upscale(_ request: UpscaleRequest, progress: ProgressHandler?) async throws -> UpscaleResult {
        try await job { try await stub.upscale(request, progress: progress) }
    }
    func caption(_ request: CaptionRequest, progress: ProgressHandler?) async throws -> MossCaption {
        try await job { try await stub.caption(request, progress: progress) }
    }
    func runModelTool(_ request: ModelToolRequest, progress: ProgressHandler?) async throws -> ModelToolResult {
        try await job { try await stub.runModelTool(request, progress: progress) }
    }
    func trainLoRA(_ request: TrainingRequest, samples: [TrainingSample], progress: ProgressHandler?) async throws -> TrainingResult {
        try await job { try await stub.trainLoRA(request, samples: samples, progress: progress) }
    }
    func releaseResidentModels() async { await gauge.release() }
}

private func smallRequest() -> GenerationRequest {
    GenerationRequest(prompt: "a fox", variant: .turbo, width: 64, height: 64, seed: 1)
}

/// One GPU, one set of resident models: the engine itself runs one job at a time, whoever calls it.
@Suite struct SingleGPUJobTests {
    @Test func theEngineRunsOneJobAtATimeWithoutAQueue() async throws {
        let gauge = GPUGauge()
        let engine = MossEngine(backend: SlowBackend(gauge: gauge))
        async let image = engine.generate(smallRequest())
        async let text = engine.enhancePrompt(PromptEnhanceRequest(prompt: "a fox"))
        async let reply = engine.chat(ChatRequest(messages: [.init(.user, "hi")]))
        _ = try await (image, text, reply)
        #expect(await gauge.finished == 3)
        #expect(await gauge.peak == 1)
    }

    @Test func releasingModelsWaitsForTheRunningJob() async throws {
        let gauge = GPUGauge()
        let engine = MossEngine(backend: SlowBackend(gauge: gauge))
        async let image = engine.generate(smallRequest())
        while await gauge.current == 0 { try await Task.sleep(for: .milliseconds(1)) }
        await engine.releaseResidentModels()
        _ = try await image
        #expect(await gauge.releases == 1)
        #expect(await gauge.releasesDuringAJob == 0)
    }

    @Test func releasingModelsHappensEvenFromACancelledTask() async throws {
        let gauge = GPUGauge()
        let engine = MossEngine(backend: SlowBackend(gauge: gauge))
        let task = Task {
            while !Task.isCancelled { await Task.yield() }
            await engine.releaseResidentModels()
        }
        task.cancel()
        await task.value
        #expect(await gauge.releases == 1)
    }

    @Test func theEnhanceRouteTakesItsTurnInTheQueue() async throws {
        // It called the engine directly: beside a generation, and invisible to idle unload.
        let gauge = GPUGauge()
        let router = MossServerRouter(
            engine: MossEngine(backend: SlowBackend(gauge: gauge, duration: .milliseconds(200))), modelsDirectory: URL(fileURLWithPath: "/nowhere"))
        async let enhanced = router.handle(HTTPRequest(method: "POST", path: "/v1/moss/enhance", body: Data(#"{"prompt":"a fox"}"#.utf8)))
        while await gauge.current == 0 { try await Task.sleep(for: .milliseconds(1)) }
        #expect(await router.queue.pending == 1)
        #expect(await enhanced.status == 200)
    }

    @Test func aReplyInProgressSurvivesAServerRestart() async throws {
        // A settings change drops the old server object while its request is still generating.
        let gauge = GPUGauge()
        var server: MossHTTPServer? = MossHTTPServer(router: MossServerRouter(
            engine: MossEngine(backend: SlowBackend(gauge: gauge, duration: .milliseconds(300))), modelsDirectory: URL(fileURLWithPath: "/nowhere")))
        let port = try await server!.start(port: 0, policy: NetworkPolicy())
        var request = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/v1/moss/enhance")!)
        request.httpMethod = "POST"
        request.httpBody = Data(#"{"prompt":"a fox"}"#.utf8)
        request.timeoutInterval = 5
        async let reply = URLSession.shared.data(for: request)
        while await gauge.current == 0 { try await Task.sleep(for: .milliseconds(1)) }
        server!.stop()
        server = nil
        #expect((try await reply.1 as? HTTPURLResponse)?.statusCode == 200)
    }
}

@Suite struct CancelledWaiterTests {
    private actor Log {
        private(set) var ran: [String] = []
        func add(_ s: String) { ran.append(s) }
    }

    @Test func aCancelledWaiterLeavesAtOnceAndNeverRuns() async throws {
        let queue = InferenceQueue()
        let log = Log()
        let first = Task { try await queue.run { try await Task.sleep(for: .milliseconds(400)); await log.add("first") } }
        while await queue.pending < 1 { await Task.yield() }
        let second = Task { try await queue.run { await log.add("second") } }
        while await queue.pending < 2 { await Task.yield() }
        let third = Task { try await queue.run { await log.add("third") } }
        while await queue.pending < 3 { await Task.yield() }
        second.cancel()
        await #expect(throws: CancellationError.self) { try await second.value }
        #expect(await log.ran.isEmpty)  // it left while the first job was still running
        #expect(await queue.pending == 2)
        try await first.value
        try await third.value
        #expect(await log.ran == ["first", "third"])
        #expect(await queue.pending == 0)
    }

    @Test func anAlreadyCancelledTaskDoesNotStartAJob() async throws {
        let queue = InferenceQueue()
        let log = Log()
        let task = Task {
            while !Task.isCancelled { await Task.yield() }
            try await queue.run { await log.add("ran") }
        }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        #expect(await log.ran.isEmpty)
        #expect(try await queue.run { 42 } == 42)
    }

    @Test func cancellingManyWaitersNeverWedgesTheQueue() async throws {
        let queue = InferenceQueue()
        let tasks = (0..<200).map { i in Task { try await queue.run { try? await Task.sleep(for: .microseconds(i % 7 * 50)) } } }
        for (i, t) in tasks.enumerated() where i % 3 != 0 { t.cancel() }
        for t in tasks { _ = try? await t.value }
        #expect(await queue.pending == 0)
        #expect(try await queue.run { 1 } == 1)
    }
}
