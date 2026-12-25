import Foundation
import MossForgeCore
import MossForgeEngine
import Observation
@preconcurrency import Vision

/// One row of test images: a merge at some settings, or one of the models it came from.
struct MergeTestRun: Identifiable, Codable, Equatable {
    var id = UUID()
    var date = Date()
    var title: String
    /// The recipe, so a good result can be repeated.
    var detail: String
    var quick: Bool
    /// The Turbo mix it was rendered with, if it was.
    var mix: TurboMix?
    /// The exact merge, so it can be exported later. Absent for single models and for merges rendered before 0.2.26.
    var plan: SmartMergePlan?
    /// Prompt id → text accuracy (0…100); absent for prompts without text.
    var text: [String: Double] = [:]
    /// Prompt id → words nobody asked for.
    var stray: [String: [String]]?
    /// Prompt id → every piece of text a hard prompt asked for, scored.
    var checks: [String: [TextCheck]]?

    static let onItsOwn = "On its own"
    var isMerge: Bool { !detail.hasPrefix(Self.onItsOwn) }
    var folder: URL { MergeTests.root.appendingPathComponent(id.uuidString) }
    func image(_ prompt: String) -> URL { folder.appendingPathComponent("\(prompt).png") }
    func has(_ prompt: String) -> Bool { FileManager.default.fileExists(atPath: image(prompt).path) }
    var qualityTitle: String { mix != nil ? "Turbo mix" : quick ? "Quick" : "Full" }
    var strayCount: Int { stray?.values.map(\.count).reduce(0, +) ?? 0 }
    private static func mean(_ v: [Double]) -> Double? { v.isEmpty ? nil : v.reduce(0, +) / Double(v.count) }
    /// Averages over the hard prompts, one vote per prompt.
    var averagePlace: Double? { Self.mean((checks ?? [:]).values.compactMap { Self.mean($0.compactMap(\.place)) }) }
    var averageColour: Double? { Self.mean((checks ?? [:]).values.compactMap { Self.mean($0.compactMap(\.colour)) }) }
    var averageText: Double? { text.isEmpty ? nil : text.values.reduce(0, +) / Double(text.count) }
}

@MainActor @Observable final class MergeTests {
    /// Kept out of the output folder, so test images don't fill the Gallery.
    nonisolated static let root = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("MossForge/merge-tests")

    var runs: [MergeTestRun] = []  // newest first
    var prompts = Set(MergeTestPrompt.suite.map(\.id))
    enum Quality: String, CaseIterable, Identifiable {
        /// The standard 4-step Turbo.
        case quick
        case mix
        /// 25 steps with CFG 3.
        case full
        var id: String { rawValue }
        var title: String {
            switch self {
            case .quick: "Quick, 4 steps"
            case .mix: "Turbo mix"
            case .full: "Full, 25 steps"
            }
        }
    }
    /// Both remembered between launches.
    var quality = Quality.quick { didSet { UserDefaults.standard.set(quality.rawValue, forKey: "mergeTestQuality") } }
    var mix = TurboMix() {
        didSet { if mix != oldValue { UserDefaults.standard.set(try? JSONEncoder().encode(mix), forKey: "mergeTurboMix") } }
    }
    var canRender: Bool { !prompts.isEmpty && (quality != .mix || mix.isUsable) }

    init() {
        quality = UserDefaults.standard.string(forKey: "mergeTestQuality").flatMap(Quality.init) ?? .quick
        if var saved = UserDefaults.standard.data(forKey: "mergeTurboMix").flatMap({ try? JSONDecoder().decode(TurboMix.self, from: $0) }) {
            saved.loras.removeAll { !FileManager.default.fileExists(atPath: $0.url.path) }
            mix = saved
        }
        let folders = (try? FileManager.default.contentsOfDirectory(at: Self.root, includingPropertiesForKeys: nil)) ?? []
        runs = folders.compactMap { f in
            (try? Data(contentsOf: f.appendingPathComponent("run.json"))).flatMap { try? JSONDecoder().decode(MergeTestRun.self, from: $0) }
        }
        .sorted { $0.date > $1.date }
    }

    func save(_ run: MergeTestRun) {
        if let i = runs.firstIndex(where: { $0.id == run.id }) { runs[i] = run } else { runs.insert(run, at: 0) }
        try? FileManager.default.createDirectory(at: run.folder, withIntermediateDirectories: true)
        try? JSONEncoder().encode(run).write(to: run.folder.appendingPathComponent("run.json"), options: .atomic)
    }

    func trash(_ run: MergeTestRun) {
        runs.removeAll { $0.id == run.id }
        try? FileManager.default.trashItem(at: run.folder, resultingItemURL: nil)
    }

    /// The text OCR reads in an image, without spelling correction (that would hide the model's mistakes).
    nonisolated static func readText(_ image: URL) -> [String] {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false
        request.recognitionLanguages = ["en-US"]
        try? VNImageRequestHandler(url: image).perform([request])
        return (request.results ?? []).compactMap { $0.topCandidates(1).first?.string }
    }
}

extension AppStore {
    /// Render the chosen test prompts with the merge as it's set now.
    func testMerge() {
        guard let plan = mergePlan(.model) else { return }
        let n = merge.tests.runs.filter { $0.title.hasPrefix("Merge ") }.compactMap { Int($0.title.dropFirst(6)) }.max() ?? 0
        renderMergeTests(title: "Merge \(n + 1)", detail: String(format: "%.0f%% SFT · ", 100 * plan.sftLevel) + plan.summary, plan: plan) { $0.merge = plan }
    }

    /// The same prompts on one model, to compare the merge with.
    func testMergeSource(_ url: URL) {
        renderMergeTests(title: url.deletingPathExtension().lastPathComponent, detail: MergeTestRun.onItsOwn) { $0.model = url }
    }

    private func renderMergeTests(title: String, detail: String, plan: SmartMergePlan? = nil, configure: (inout GenerationRequest) -> Void) {
        let prompts = MergeTestPrompt.suite.filter { merge.tests.prompts.contains($0.id) }
        let quality = merge.tests.quality
        guard !merge.isRunning, merge.tests.canRender, !prompts.isEmpty else { return }
        let mix = quality == .mix ? merge.tests.mix : nil
        let run = MergeTestRun(
            title: title, detail: detail + (mix.map { "\nTurbo: \($0.summary)" } ?? ""), quick: quality == .quick, mix: mix, plan: plan)
        let jobs = prompts.map { p -> (MergeTestPrompt, GenerationRequest) in
            var r = quality != .full
                ? GenerationRequest(prompt: p.prompt, variant: .turbo, width: p.width, height: p.height, seed: p.seed)
                : GenerationRequest(
                    prompt: p.prompt, negativePrompt: MossNegativePrompt.recommended, width: p.width, height: p.height, steps: 25, cfg: 3, shift: 5,
                    seed: p.seed)
            if let mix { r.apply(mix) }
            configure(&r)
            return (p, r)
        }
        merge.tests.save(run)
        runMerge("test images") { [engine, run] report in
            var text: [String: Double] = [:]
            var stray: [String: [String]] = [:]
            var checks: [String: [TextCheck]] = [:]
            for (i, (p, request)) in jobs.enumerated() {
                try Task.checkCancellation()
                let result = try await engine.generate(request) { q in
                    report(GenerationProgress(step: i * 100 + Int(100 * (q.fraction ?? 0)), totalSteps: jobs.count * 100, message: "\(p.title): \(q.message)"))
                }
                try result.imagePNG.write(to: run.image(p.id), options: .atomic)
                if !p.targets.isEmpty, let r = TestImageReader.check(p, image: run.image(p.id)) {
                    text[p.id] = r.checks.map(\.text).reduce(0, +) / Double(r.checks.count)
                    checks[p.id] = r.checks
                    stray[p.id] = r.stray
                } else if case let found = MergeTests.readText(run.image(p.id)), let score = TextAccuracy.score(expected: p.expected, found: found) {
                    text[p.id] = score
                    stray[p.id] = TextAccuracy.strayWords(expected: p.expected, found: found)
                }
                let (scores, extra, lines) = (text, stray, checks)
                await MainActor.run {
                    var updated = run
                    updated.text = scores
                    updated.stray = extra
                    updated.checks = lines
                    self.merge.tests.save(updated)
                }
            }
            return { "" }
        } onStop: { [run] in
            if !prompts.contains(where: { run.has($0.id) }) { self.merge.tests.trash(run) }
        }
    }
}
