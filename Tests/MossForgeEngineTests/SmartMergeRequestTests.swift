import Foundation
import Testing

@testable import MossForgeCore
@testable import MossForgeEngine

@Suite("SmartMerge — requests and output sidecars")
struct SmartMergeRequestTests {
    private func url(_ n: String) -> URL { URL(fileURLWithPath: "/m/\(n).safetensors") }
    private func plan(level: Double, product: SmartMergePlan.Product = .model) -> SmartMergePlan {
        SmartMergePlan(
            inputs: SmartMergeInputs(base: url("base"), sft: url("sft"), models: [url("a"), url("b")]), sftShare: [1, 0], sftLevel: level,
            ratios: ["other": [0.5, 0.25]], product: product)
    }
    private func request(_ p: SmartMergePlan, _ precision: WeightPrecision = .bfloat16) -> ModelToolRequest {
        ModelToolRequest(input: p.inputs.base, operation: .smartMerge(p), precision: precision, output: url("out"))
    }

    @Test func badRequestsAreRefusedBeforeLoading() throws {
        try request(plan(level: 0.4)).validate()
        #expect(throws: EngineError.self) { try request(plan(level: 1.5)).validate() }
        #expect(throws: EngineError.self) { try request(plan(level: 0.4, product: .lora(rank: 0))).validate() }
        #expect(throws: EngineError.self) { try request(plan(level: 0.4, product: .lora(rank: 64)), .int8ConvRot).validate() }
        var short = plan(level: 0.4); short.ratios = ["other": [1]]
        #expect(throws: EngineError.self) { try request(short).validate() }
        #expect(throws: EngineError.self) { try SmartMergeInputs(base: url("base"), sft: url("sft"), models: []).validate() }
        #expect(throws: EngineError.self) { try SmartMergeInputs(base: url("base"), sft: url("sft"), models: [url("base")]).validate() }
        #expect(throws: EngineError.self) { try SmartMergeInputs(base: url("base"), sft: url("base"), models: [url("a")]).validate() }
    }

    @Test func aBlendIsMarkedBothFamiliesAndTheLoRAFitsBoth() {
        func sidecar(_ p: SmartMergePlan) -> ModelSidecar {
            ModelToolRequest.outputSidecar(source: ModelSidecar(families: [.base]), operation: .smartMerge(p), precision: .bfloat16, sourceName: "base").sidecar
        }
        // A 48% merge was marked Base only, which hid every SFT LoRA (2026-12-26).
        #expect(sidecar(plan(level: 0.48)).families == [.sft, .base])
        #expect(sidecar(plan(level: 0.7)).families == [.sft, .base])
        #expect(sidecar(plan(level: 0.9)).families == [.sft])
        #expect(sidecar(plan(level: 0.2)).families == [.base])
        let lora = sidecar(plan(level: 0.2, product: .lora(rank: 128)))
        #expect(Set(lora.families) == [.base, .sft] && lora.strength == 1)
        #expect(lora.notes?.contains("a") == true)
    }

    @Test func theStubSaysItCannotAnalyse() async {
        await #expect(throws: EngineError.self) {
            _ = try await MossEngine().analyseMerge(SmartMergeInputs(base: url("base"), sft: url("sft"), models: [url("a")]))
        }
    }
}
