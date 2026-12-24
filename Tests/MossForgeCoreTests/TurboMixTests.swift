import Foundation
import Testing

@testable import MossForgeCore

@Suite("Turbo mix — several Turbo LoRAs with their own sampler settings")
struct TurboMixTests {
    private let mix = TurboMix(
        loras: [LoRASpec(url: URL(fileURLWithPath: "/l/a.safetensors"), strength: 0.75), LoRASpec(url: URL(fileURLWithPath: "/l/b.safetensors"), strength: 0.25)],
        steps: 6, schedule: .simple, ancestral: true)

    @Test func itRunsAtCFG1WithoutTheBuiltInTurbo() throws {
        var r = GenerationRequest(prompt: "a", variant: .turbo, seed: 7)
        r.apply(mix)
        #expect(r.variant == .sft && r.distill == nil)  // .turbo would add the standard Turbo on top
        #expect(r.loras == mix.loras && r.steps == 6 && r.cfg == 1 && r.shift == 5)
        #expect(r.schedule == .simple && r.ancestral && r.seed == 7)
        try r.validate()
    }

    @Test func zeroStrengthsAreLeftOutAndNothingLeftIsUnusable() {
        var m = mix
        m.loras[1].strength = 0
        var r = GenerationRequest(prompt: "a")
        r.apply(m)
        #expect(r.loras.count == 1 && m.isUsable)
        m.loras[0].strength = 0
        #expect(!m.isUsable && !TurboMix().isUsable)
    }

    @Test func theSummaryIsTheRecipe() throws {
        #expect(mix.summary == "a 0.75, b 0.25 · Euler a · Simple · 6 steps")
        #expect(try JSONDecoder().decode(TurboMix.self, from: JSONEncoder().encode(mix)) == mix)
    }
}
