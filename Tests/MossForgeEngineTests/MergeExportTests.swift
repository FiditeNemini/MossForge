import Foundation
import Testing

@testable import MossForgeCore
@testable import MossForgeEngine

/// What Export writes for a merge, whether it's the one on the sliders or an earlier test run.
@Suite("Merge export")
struct MergeExportTests {
    private func url(_ n: String) -> URL { URL(fileURLWithPath: "/m/diffusion_models/\(n).safetensors") }
    private var plan: SmartMergePlan {
        SmartMergePlan(
            inputs: SmartMergeInputs(base: url("base"), sft: url("sft"), models: [url("a"), url("b")]), sftShare: [0.9, 0.12],
            sftLevel: 0.4837261, ratios: ["other": [0.7412345678901, 0.5], "late": [0.1, 0.2]], product: .model)
    }
    private let models = URL(fileURLWithPath: "/m")
    private var mix: TurboMix { TurboMix(loras: [LoRASpec(url: url("t"), strength: 0.75)], steps: 6) }

    @Test func aSavedPlanComesBackExactly() throws {
        let lora = plan.making(.lora(rank: 512))
        for p in [plan, lora] {
            #expect(try JSONDecoder().decode(SmartMergePlan.self, from: JSONEncoder().encode(p)) == p)
        }
    }

    @Test func everyTickedFileUsesTheSamePlan() {
        let out = MergeExport(name: "mine", model: .bfloat16, loraRank: 256, turbo: mix).requests(for: plan, models: models)
        #expect(out.map(\.operation) == [.smartMerge(plan), .smartMerge(plan.making(.lora(rank: 256))), .joinTurbo(mix)])
        #expect(out.map(\.output.lastPathComponent) == ["mine_bf16.safetensors", "mine-lora-r256.safetensors", "mine-turbo-6step.safetensors"])
        #expect(out.allSatisfy { $0.input == url("base") })
        #expect(out[0].output.deletingLastPathComponent().path == "/m/diffusion_models")
    }

    @Test func nothingIsWrittenWhenNotReady() {
        #expect(MergeExport(name: "mine").requests(for: plan, models: models).isEmpty)
        #expect(MergeExport(name: " ", model: .bfloat16).requests(for: plan, models: models).isEmpty)
        #expect(MergeExport(name: "mine", model: .bfloat16, turbo: TurboMix()).requests(for: plan, models: models).isEmpty)
    }

    @Test func missingSourceFilesAreNamed() {
        let e = MergeExport(name: "mine", model: .bfloat16, turbo: mix)
        #expect(e.missingFiles(for: plan) { $0 != url("b") && $0 != url("t") } == [url("b"), url("t")])
        #expect(MergeExport(name: "mine", turbo: mix).missingFiles(for: plan) { $0 == url("t") }.isEmpty)
    }
}
