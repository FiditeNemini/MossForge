import Foundation
import MossForgeCore

/// The single object the app, CLI and server talk to. Swapping the stub for the MLX backend is
/// one line at construction: `MossEngine(backend: MossBackend(...))` (MossForgeMLX package).
public struct MossEngine: Sendable {
    public let backend: any EngineBackend

    public init(backend: any EngineBackend = StubBackend()) {
        self.backend = backend
    }

    public var capabilities: EngineCapabilities { backend.capabilities }
    public var backendName: String { backend.name }

    public func generate(_ request: GenerationRequest, progress: ProgressHandler? = nil) async throws -> GenerationResult {
        try request.validate()
        return try await backend.generate(request, progress: progress)
    }

    public func enhancePrompt(_ request: PromptEnhanceRequest, progress: ProgressHandler? = nil) async throws -> String {
        try await backend.enhancePrompt(request, progress: progress)
    }

    public func upscale(_ request: UpscaleRequest, progress: ProgressHandler? = nil) async throws -> UpscaleResult {
        try await backend.upscale(request, progress: progress)
    }

    /// A control map for a ControlNet-style LoRA (see `MossControlKind`). Canny is built here with no
    /// weights, so it works on every backend.
    public func controlMap(_ request: ControlMapRequest, progress: ProgressHandler? = nil) async throws -> ControlMapResult {
        if request.kind.runsOnBackend {
            try ControlMapper.checkModel(request)
            return try await backend.controlMap(request, progress: progress)
        }
        return try await Task.detached(priority: .userInitiated) { try ControlMapper.make(request) }.value
    }

    public func caption(_ request: CaptionRequest, progress: ProgressHandler? = nil) async throws -> MossCaption {
        try await backend.caption(request, progress: progress)
    }

    public func ground(_ request: GroundingRequest, progress: ProgressHandler? = nil) async throws -> GroundingResult {
        guard capabilities.contains(.grounding) else { throw EngineError.notImplemented(capability: "region grounding") }
        guard !CaptionGrounding.words(request.caption).isEmpty else { throw EngineError.invalidRequest("nothing to find: the caption is empty") }
        return try await backend.ground(request, progress: progress)
    }

    public func segment(_ request: SegmentationRequest, progress: ProgressHandler? = nil) async throws -> SegmentationResult {
        guard capabilities.contains(.segmentation) else { throw EngineError.notImplemented(capability: "segmentation") }
        return try await backend.segment(request, progress: progress)
    }

    /// Edit → Find region: instruction → target phrase (edit verb stripped) → grounding → the matching
    /// phrase → the instance a spatial word picks → (segmenter outline) → the Edit mask on the image's
    /// 16 px token grid. Without a segmenter the boxes are the mask.
    public func findRegion(_ request: RegionRequest, progress: ProgressHandler? = nil) async throws -> RegionResult {
        let target = CaptionGrounding.target(fromInstruction: request.instruction)
        guard !target.isEmpty else { throw EngineError.invalidRequest("type what to find, e.g. \"the left cat\"") }
        let caption = request.caption.flatMap { $0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? nil : $0 } ?? target
        let grounding = try await ground(GroundingRequest(image: request.image, caption: caption), progress: progress)
        guard let phrase = CaptionGrounding.pick(grounding.phrases, target: target) else {
            throw EngineError.invalidRequest("couldn't find \"\(target)\" in the image")
        }
        let boxes = CaptionGrounding.select(phrase.boxes, hint: target)
        var mask = CaptionGrounding.tokenMask(boxes: boxes, width: grounding.width, height: grounding.height, margin: request.margin)
        var segmented = false
        if request.segment, capabilities.contains(.segmentation) {
            let seg = try await segment(SegmentationRequest(image: request.image, boxes: boxes, phrase: phrase.text), progress: progress)
            let union = seg.union
            if !union.isEmpty {
                let fine = EditMask.resampled(from: union, width: seg.width, height: seg.height, toWidth: mask.width, toHeight: mask.height)
                // Any cell the object touches is redrawn, then grown like the box mask.
                let touched = EditMask(width: fine.width, height: fine.height, values: fine.values.map { $0 > 0.05 ? 1 : 0 })
                mask = touched.dilated(by: request.margin)
                segmented = true
            }
        }
        return RegionResult(target: target, grounding: grounding, phrase: phrase, boxes: boxes, mask: mask, segmented: segmented)
    }

    /// Train a LoRA (validated here, before any weights load).
    public func trainLoRA(_ request: TrainingRequest, samples: [TrainingSample], progress: ProgressHandler? = nil) async throws -> TrainingResult {
        guard capabilities.contains(.loRATraining) else { throw EngineError.notImplemented(capability: "LoRA training") }
        try request.validate(sampleCount: samples.count)
        return try await backend.trainLoRA(request, samples: samples, progress: progress)
    }

    /// Run a convert / fuse / merge, then give the output its sidecar (family, built-in Turbo recipe)
    /// and copy what a built-in data-space Turbo still needs beside it.
    public func runModelTool(_ request: ModelToolRequest, progress: ProgressHandler? = nil) async throws -> ModelToolResult {
        guard capabilities.contains(.modelTooling) else { throw EngineError.notImplemented(capability: "model tooling") }
        try request.validate()
        let result = try await backend.runModelTool(request, progress: progress)
        let source = ModelSidecar.load(for: request.input, isLoRA: false)
        let (sidecar, copies) = ModelToolRequest.outputSidecar(
            source: source, operation: request.operation, precision: request.precision,
            sourceName: request.input.deletingPathExtension().lastPathComponent, output: request.output)
        for (from, to) in copies where !FileManager.default.fileExists(atPath: to.path) {
            try FileManager.default.copyItem(at: from, to: to)
        }
        try sidecar.write(for: request.output)
        return result
    }

    /// Chat with the on-device language model. The transcript must end on a user turn.
    public func chat(_ request: ChatRequest, progress: ProgressHandler? = nil, onText: TextStreamHandler? = nil) async throws -> String {
        guard capabilities.contains(.chat) else { throw EngineError.notImplemented(capability: "chat (no language model loaded)") }
        guard request.messages.last?.role == .user else { throw EngineError.invalidRequest("a chat must end with a user message") }
        return try await backend.chat(request, progress: progress, onText: onText)
    }

    public func diagnostics() async -> [DiagnosticSection.Item] {
        await backend.diagnostics()
    }

    public func inspectModel(_ url: URL) async throws -> MossModelKind {
        try await backend.inspectModel(url)
    }

    public func releaseResidentModels() async {
        await backend.releaseResidentModels()
    }

    /// Progress as an `AsyncStream` for SwiftUI; the result arrives via `onResult`.
    public func generateStream(
        _ request: GenerationRequest,
        onResult: @escaping @Sendable (Result<GenerationResult, any Error>) -> Void
    ) -> AsyncStream<GenerationProgress> {
        AsyncStream { continuation in
            let task = Task {
                do {
                    onResult(.success(try await generate(request) { continuation.yield($0) }))
                } catch {
                    onResult(.failure(error))
                }
                continuation.finish()
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }
}
