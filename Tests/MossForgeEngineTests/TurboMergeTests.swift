import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

@Suite struct TurboMergeTests {
    let turbo = LoRASpec(url: URL(fileURLWithPath: "/m/turbo.safetensors"), strength: 0.7)

    @Test func offKeepsTheTurboAtRuntime() {
        let p = TurboMerge.place(turbo, merging: false, working: .float16)
        #expect(p.merged == nil && p.runtime == [turbo])
    }

    @Test func onMergesItAtItsStrength() {
        let p = TurboMerge.place(turbo, merging: true, working: .float16)
        #expect(p.merged == turbo && p.runtime.isEmpty)
    }

    @Test func aModelHeldInBF16KeepsItAtRuntime() {
        // bf16 rounds much of the Turbo's delta away (13.8 dB against unmerged, fp16 23.1).
        let p = TurboMerge.place(turbo, merging: true, working: .bfloat16)
        #expect(p.merged == nil && p.runtime == [turbo])
    }

    @Test func zeroStrengthIsNeverMerged() {
        // It changes nothing, so it mustn't cost a model reload.
        let off = LoRASpec(url: turbo.url, strength: 0)
        #expect(TurboMerge.place(off, merging: true, working: .float16).merged == nil)
    }
}
