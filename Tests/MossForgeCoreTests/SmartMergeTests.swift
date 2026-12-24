import Foundation
import Testing

@testable import MossForgeCore

@Suite("SmartMerge — ratios from weight statistics")
struct SmartMergeTests {
    typealias F = SmartMergeFixture
    private func stats(groups: [String] = ["layers.0.attn"]) -> SmartMergeStats {
        SmartMergeStats(
            models: 5, energy: F.energy, sftShare: [1, 0.35, 0, 0.04, 0.5], roundingEnergy: 31,
            groups: groups, t: Array(repeating: F.t.map { $0 / Double(groups.count) }, count: groups.count),
            g: Array(repeating: F.g.map { $0 / Double(groups.count) }, count: groups.count))
    }
    private func near(_ a: [Double], _ b: [Double], _ tol: Double) -> Bool { zip(a, b).allSatisfy { abs($0 - $1) < tol } }

    @Test func matchesThePythonSolverOnRealModels() {
        let s = stats()
        let equal = SmartMergeSolver.solve(s, preferences: [[1, 1, 1, 1, 1]], areas: [.everything])
        #expect(near(equal.ratios[0], F.equalRatios, 1e-5))
        #expect(near(equal.kept, F.equalKept, 1e-2))
        let wish = SmartMergeSolver.solve(s, preferences: [[3, 3, 1, 3, 1]], areas: [.everything])
        #expect(near(wish.ratios[0], F.wishRatios, 1e-5))
    }

    @Test func aModelWithNoPreferenceInAnAreaIsLeftOutOfItOnly() {
        let s = stats(groups: ["layers.0.attn", "layers.0.ffn", "other"])
        let areas = [MergeArea(id: "a", title: "A") { $0.hasSuffix(".attn") }, MergeArea(id: "b", title: "B") { !$0.hasSuffix(".attn") }]
        let r = SmartMergeSolver.solve(s, preferences: [[1, 0, 1, 1, 1], [1, 1, 1, 0, 1]], areas: areas)
        #expect(r.ratios[0][1] == 0 && r.ratios[1][1] > 0)
        #expect(r.ratios[1][3] == 0 && r.ratios[0][3] > 0)
        #expect(r.ratio(model: 3, group: "layers.0.attn") > 0 && r.ratio(model: 3, group: "other") == 0)
    }

    @Test func pureBlendsAreFlagged() {
        var s = stats()
        s.energy[1] = 27  // 5.2² of leftover, as in a plain Base/SFT blend, below 2.5 rounding passes
        #expect(s.isPlainBlend(1) && !s.isPlainBlend(2))
    }

    @Test func nothingPreferredGivesNothing() {
        let r = SmartMergeSolver.solve(stats(), preferences: [[0, 0, 0, 0, 0]], areas: [.everything])
        #expect(r.ratios[0] == [0, 0, 0, 0, 0])
    }

    @Test func groupsSeparateAttentionFeedForwardAndTheRest() {
        #expect(SmartMergeStats.group(of: "layers.12.proj.qkv.weight") == "layers.12.attn")
        #expect(SmartMergeStats.group(of: "layers.12.proj.o.weight") == "layers.12.attn")
        #expect(SmartMergeStats.group(of: "layers.3.proj.ffn_up_gate.weight") == "layers.3.ffn")
        #expect(SmartMergeStats.group(of: "layers.3.norm1.weight") == "layers.3.attn")
        #expect(SmartMergeStats.group(of: "text_embedder.proj.weight") == "other")
        #expect(MergeArea.block(of: "layers.41.ffn") == 41 && MergeArea.block(of: "other") == nil)
    }
}
