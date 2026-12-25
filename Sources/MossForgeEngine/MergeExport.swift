import Foundation
import MossForgeCore

/// Which files to write for a merge. The recipe comes separately, so an earlier merge exports the same way as the
/// current one.
public struct MergeExport: Sendable, Equatable {
    public var name: String
    /// Precision of the full model; nil = not wanted.
    public var model: WeightPrecision?
    public var loraRank: Int?
    public var turbo: TurboMix?

    public init(name: String, model: WeightPrecision? = nil, loraRank: Int? = nil, turbo: TurboMix? = nil) {
        self.name = name
        self.model = model
        self.loraRank = loraRank
        self.turbo = turbo
    }

    /// One job per file; empty while something asked for isn't ready.
    public func requests(for plan: SmartMergePlan, models: URL) -> [ModelToolRequest] {
        guard !name.trimmingCharacters(in: .whitespaces).isEmpty, turbo?.isUsable ?? true else { return [] }
        let base = plan.inputs.base
        var out: [ModelToolRequest] = []
        if let model {
            out.append(.init(
                input: base, operation: .smartMerge(plan.making(.model)), precision: model,
                output: base.deletingLastPathComponent()
                    .appendingPathComponent(MossExport.outputStem(name, precision: model, suffix: nil) + ".safetensors")))
        }
        if let loraRank {
            out.append(.init(
                input: base, operation: .smartMerge(plan.making(.lora(rank: loraRank))), precision: .bfloat16,
                output: MossLoRAExtraction.outputURL(stem: MossLoRAExtraction.outputStem(source: name, rank: loraRank), models: models)))
        }
        if let turbo {
            out.append(.init(
                input: base, operation: .joinTurbo(turbo), precision: .float32,
                output: MossLoRAExtraction.outputURL(stem: "\(name)-turbo-\(turbo.steps)step", models: models)))
        }
        return out
    }

    /// Files the export reads that are gone: an earlier merge can outlive the models it was made from.
    public func missingFiles(
        for plan: SmartMergePlan, exists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) }
    ) -> [URL] {
        var needed: [URL] = []
        if model != nil || loraRank != nil { needed += [plan.inputs.base, plan.inputs.sft] + plan.inputs.models }
        if let turbo { needed += turbo.loras.filter { $0.strength != 0 }.map(\.url) }
        return needed.filter { !exists($0) }
    }
}
