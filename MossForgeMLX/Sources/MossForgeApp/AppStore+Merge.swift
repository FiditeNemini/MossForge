import AppKit
import CryptoKit
import Foundation
import MossForgeCore
import MossForgeEngine
import Observation
import UniformTypeIdentifiers

/// The Merge page's state: which models, how much the user wants each one, and the cached analysis. Moving a
/// slider only re-solves (instant); files are read again only when the set of models changes.
@MainActor @Observable final class MergeDraft {
    struct Source: Identifiable, Equatable, Codable {
        var url: URL
        /// Relative importance: 1 = normal, 0 = leave out.
        var preference = 1.0
        /// A ratio the user chose, instead of one worked out from `preference`.
        var manualRatio: Double?
        /// Areas of the network this model may change (`MergeArea.id`).
        var areas: Set<String>
        var id: URL { url }
        var name: String { url.deletingPathExtension().lastPathComponent }
    }

    static let areas = MergeArea.choices

    let tests = MergeTests()

    /// Remembered between launches.
    var sources: [Source] = [] {
        didSet { if sources != oldValue { UserDefaults.standard.set(try? JSONEncoder().encode(sources), forKey: Self.key) } }
    }
    private static let key = "mergeSources"
    /// nil = the models' own average, weighted by preference.
    var sftLevel: Double?
    var writesModel = true
    var writesLoRA = false
    /// The test images' Turbo mix as one LoRA.
    var writesTurbo = false
    var precision: WeightPrecision = .bfloat16
    var rank = 128
    var name = "my-merge"

    var stats: SmartMergeStats?
    var analysed: SmartMergeInputs?
    var progress: GenerationProgress?
    var status = ""
    var failed = false
    @ObservationIgnored var task: Task<Void, Never>?

    init() {
        let saved = UserDefaults.standard.data(forKey: Self.key).flatMap { try? JSONDecoder().decode([Source].self, from: $0) } ?? []
        sources = saved.filter { FileManager.default.fileExists(atPath: $0.url.path) }
    }

    var isRunning: Bool { progress != nil }

    func isBlend(_ i: Int) -> Bool { stats?.isPlainBlend(i) ?? false }
    func isBlend(_ s: Source) -> Bool { stats?.models == sources.count && sources.firstIndex(of: s).map(isBlend) ?? false }

    /// Where a hand-set ratio starts: the one worked out so far.
    func currentRatio(_ s: Source) -> Double {
        guard let i = sources.firstIndex(of: s), let solution else { return 0.5 }
        return ((solution.ratios.map { $0[i] }.max() ?? 0.5) * 100).rounded() / 100
    }

    var solution: SmartMergeSolution? {
        guard let stats, stats.models == sources.count else { return nil }
        let preferences = Self.areas.map { area in
            sources.indices.map { isBlend($0) || !sources[$0].areas.contains(area.id) ? 0 : weight(sources[$0]) }
        }
        let fixed = Dictionary(uniqueKeysWithValues: sources.enumerated().compactMap { i, s in s.manualRatio.map { (i, $0) } })
        return SmartMergeSolver.solve(stats, preferences: preferences, areas: Self.areas, fixed: fixed)
    }

    /// Hand-set models keep a voice, so the others make room for them.
    private func weight(_ s: Source) -> Double { s.manualRatio == nil ? s.preference : max(s.preference, 1) }

    /// A plain blend still votes here: how much SFT is all it has to say.
    var automaticLevel: Double {
        guard let stats, stats.models == sources.count else { return 0.5 }
        let total = sources.reduce(0) { $0 + $1.preference }
        guard total > 0 else { return 0.5 }
        return min(1, max(0, zip(sources, stats.sftShare).reduce(0) { $0 + $1.0.preference * $1.1 } / total))
    }
    var level: Double { sftLevel ?? automaticLevel }
}

extension AppStore {
    /// The official full-precision file of a family, which parentage is measured from.
    func mergeAnchor(_ family: MossFamily) -> ModelItem? {
        library.dits.first { d in
            d.name.lowercased().hasPrefix("moss_image_\(family.rawValue)")
                && ["bf16", "fp16", "fp32"].contains { d.summary.hasSuffix($0) }
        }
    }

    var mergeInputs: SmartMergeInputs? {
        guard let base = mergeAnchor(.base), let sft = mergeAnchor(.sft), !merge.sources.isEmpty else { return nil }
        return SmartMergeInputs(base: base.url, sft: sft.url, models: merge.sources.map(\.url))
    }
    var mergeIsAnalysed: Bool { merge.stats != nil && merge.analysed == mergeInputs }

    func addMergeSources(_ urls: [URL]) {
        let anchors = Set([mergeAnchor(.base), mergeAnchor(.sft)].compactMap { $0?.url.standardizedFileURL })
        for url in urls.map(\.standardizedFileURL) where url.pathExtension == "safetensors" {
            guard !anchors.contains(url), !merge.sources.contains(where: { $0.url == url }) else { continue }
            guard merge.sources.count < SmartMergeInputs.maxModels else { break }
            merge.sources.append(.init(url: url, areas: Set(MergeDraft.areas.map(\.id))))
        }
        mergeSourcesChanged()
    }

    func removeMergeSource(_ id: URL) {
        merge.sources.removeAll { $0.id == id }
        mergeSourcesChanged()
    }

    /// Also run when the library (and so the official Base and SFT) has loaded.
    func mergeSourcesChanged() {
        guard !merge.isRunning else { return }
        merge.status = ""
        merge.stats = nil
        guard let inputs = mergeInputs, let cached = Self.cachedMergeStats(inputs) else { return }
        merge.stats = cached
        merge.analysed = inputs
    }

    func pickMergeSources() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.allowedContentTypes = [UTType(filenameExtension: "safetensors") ?? .data]
        panel.message = "Choose full MOSS-Image models (bf16, fp16 or fp32)"
        if panel.runModal() == .OK { addMergeSources(panel.urls) }
    }

    func analyseMerge() {
        guard !merge.isRunning, let inputs = mergeInputs else { return }
        runMerge("reading models") { [engine] report in
            let stats = try await engine.analyseMerge(inputs, progress: report)
            Self.cacheMergeStats(stats, for: inputs)
            return {
                guard self.mergeInputs == inputs else { return "" }
                self.merge.stats = stats
                self.merge.analysed = inputs
                return ""
            }
        }
    }

    /// The merge as it's set now; nil until it's analysed.
    func mergePlan(_ product: SmartMergePlan.Product) -> SmartMergePlan? {
        guard let inputs = mergeInputs, mergeIsAnalysed, let stats = merge.stats, let solution = merge.solution else { return nil }
        let groups = Set(stats.groups + ["other"])
        let ratios = Dictionary(uniqueKeysWithValues: groups.map { g in
            (g, inputs.models.indices.map { solution.ratio(model: $0, group: g) })
        })
        return SmartMergePlan(inputs: inputs, sftShare: stats.sftShare, sftLevel: merge.level, ratios: ratios, product: product)
    }

    /// What Export writes; empty while something ticked isn't ready.
    func mergeOutputs() -> [ModelToolRequest] {
        guard let base = mergeAnchor(.base)?.url else { return [] }
        let models = settings.modelsDirectory
        var out: [ModelToolRequest] = []
        if merge.writesModel {
            guard let model = mergePlan(.model) else { return [] }
            let stem = MossExport.outputStem(merge.name, precision: merge.precision, suffix: nil)
            out.append(.init(
                input: base, operation: .smartMerge(model), precision: merge.precision,
                output: base.deletingLastPathComponent().appendingPathComponent(stem + ".safetensors")))
        }
        if merge.writesLoRA {
            guard let lora = mergePlan(.lora(rank: merge.rank)) else { return [] }
            out.append(.init(
                input: base, operation: .smartMerge(lora), precision: .bfloat16,
                output: MossLoRAExtraction.outputURL(stem: "\(merge.name)-lora-r\(merge.rank)", models: models)))
        }
        if merge.writesTurbo {
            let mix = merge.tests.mix
            guard mix.isUsable else { return [] }
            out.append(.init(
                input: base, operation: .joinTurbo(mix), precision: .float32,
                output: MossLoRAExtraction.outputURL(stem: "\(merge.name)-turbo-\(mix.steps)step", models: models)))
        }
        return out
    }

    func exportMerge() {
        let outputs = mergeOutputs()
        guard !merge.isRunning, !outputs.isEmpty else { return }
        if let taken = outputs.first(where: { FileManager.default.fileExists(atPath: $0.output.path) }) {
            merge.failed = true
            merge.status = "\(taken.output.lastPathComponent) already exists. Pick another name."
            return
        }
        runMerge("merging") { [engine] report in
            var lines: [String] = []
            for o in outputs {
                let r = try await engine.runModelTool(o, progress: report)
                lines.append(String(format: "Wrote %@ (%.2f GB) in %.0f s.", r.output.lastPathComponent, Double(r.bytes) / 1e9, r.seconds)
                    + (r.report.isEmpty ? "" : " " + r.report))
            }
            return {
                self.refreshLibrary()
                return lines.joined(separator: "\n")
            }
        }
    }

    func cancelMerge() { merge.task?.cancel() }

    func runMerge(
        _ what: String, _ body: @escaping @Sendable (@escaping ProgressHandler) async throws -> (@MainActor () -> String),
        onStop: @escaping @MainActor () -> Void = {}
    ) {
        merge.progress = GenerationProgress(step: 0, totalSteps: 0, message: "queued")
        merge.status = ""
        merge.failed = false
        let queue = inferenceQueue
        merge.task = Task {
            do {
                let finish = try await queue.run {
                    try await body { p in Task { @MainActor in if self.merge.isRunning { self.merge.progress = p } } }
                }
                merge.status = finish()
            } catch is CancellationError {
                merge.status = "Stopped."
            } catch {
                merge.failed = true
                merge.status = "\(error)"
                note(.error, "merge", "\(what): \(error)")
            }
            merge.progress = nil
            merge.task = nil
            onStop()
        }
    }

    // MARK: analysis cache (reading six 10 GB models takes a minute or two)

    private nonisolated static func mergeCacheURL(_ i: SmartMergeInputs) -> URL? {
        let parts = ([i.base, i.sft] + i.models).map { u -> String in
            let a = try? FileManager.default.attributesOfItem(atPath: u.path)
            return "\(u.path)|\(a?[.size] ?? 0)|\((a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)"
        }
        let hash = SHA256.hash(data: Data((["v1"] + parts).joined(separator: "\n").utf8)).map { String(format: "%02x", $0) }.joined()
        return FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("MossForge/smart-merge/\(hash).json")
    }
    private nonisolated static func cachedMergeStats(_ i: SmartMergeInputs) -> SmartMergeStats? {
        mergeCacheURL(i).flatMap { try? Data(contentsOf: $0) }.flatMap { try? JSONDecoder().decode(SmartMergeStats.self, from: $0) }
    }
    private nonisolated static func cacheMergeStats(_ s: SmartMergeStats, for i: SmartMergeInputs) {
        guard let url = mergeCacheURL(i), let data = try? JSONEncoder().encode(s) else { return }
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try? data.write(to: url, options: .atomic)
    }
}
