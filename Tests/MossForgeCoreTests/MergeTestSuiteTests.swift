import Foundation
import Testing

@testable import MossForgeCore

@Suite("Merge test images — hand-set ratios, prompts, text accuracy")
struct MergeTestSuiteTests {
    typealias F = SmartMergeFixture
    private var stats: SmartMergeStats {
        SmartMergeStats(models: 5, energy: F.energy, sftShare: [1, 0.35, 0, 0.04, 0.5], roundingEnergy: 31, groups: ["layers.0.attn"], t: [F.t], g: [F.g])
    }

    @Test func aHandSetRatioIsKeptAndTheOthersAdjust() {
        let free = SmartMergeSolver.solve(stats, preferences: [[1, 1, 1, 1, 1]], areas: [.everything])
        let held = SmartMergeSolver.solve(stats, preferences: [[1, 1, 1, 1, 1]], areas: [.everything], fixed: [1: 0.15])
        #expect(held.ratios[0][1] == 0.15)
        #expect(held.kept[1] > free.kept[1])
        #expect(held.ratios[0][3] != free.ratios[0][3])
        // Off in every area still means off, and a hand-set model works alone.
        let off = SmartMergeSolver.solve(stats, preferences: [[1, 0, 1, 1, 1]], areas: [.everything], fixed: [1: 0.15])
        #expect(off.ratios[0][1] == 0)
        let alone = SmartMergeSolver.solve(stats, preferences: [[0, 1, 0, 0, 0]], areas: [.everything], fixed: [1: 0.4])
        #expect(alone.ratios[0] == [0, 0.4, 0, 0, 0])
    }

    @Test func theSuiteIsFixedAndValid() throws {
        let suite = MergeTestPrompt.suite
        #expect(Set(suite.map(\.id)).count == suite.count && suite.filter { !$0.hard }.map(\.id) == ["cover_layout", "cover_prose", "skin", "candid"])
        for p in suite {
            #expect(!p.prompt.isEmpty)
            try GenerationRequest(prompt: p.prompt, width: p.width, height: p.height, seed: p.seed).validate()
        }
        #expect(suite[0].prompt.contains("VELOUR") && suite[0].prompt.contains("abs_centralized"))
    }

    @Test func textAccuracyReadsStackedLinesAndPunishesMissingLetters() {
        #expect(TextAccuracy.score(expected: ["THE NEW\nNATURAL"], found: ["the new", "Natural"]) == 100)
        #expect(TextAccuracy.score(expected: ["BAKERY", "OPEN"], found: ["OPEN", "BAKERY"]) == 100)
        let missing = TextAccuracy.score(expected: ["BAKERY"], found: ["AKERY"])!
        #expect(missing > 75 && missing < 90)
        #expect(TextAccuracy.score(expected: ["BAKERY"], found: []) == 0)
        #expect(TextAccuracy.score(expected: [], found: ["x"]) == nil)
    }

    @Test func madeUpWordsAreCounted() {
        let expected = ["12 Makers to Watch", "Hands That Build"]
        #expect(TextAccuracy.strayWords(expected: expected, found: ["Hands", "That", "Build", "12", "Makers", "to Watch"]).isEmpty)
        #expect(TextAccuracy.strayWords(expected: expected, found: ["Hands That Bulld", "sow of dote", "ruuiltane of", "dexmatich"])
            == ["SOW", "OF", "DOTE", "RUUILTANE", "OF", "DEXMATICH"])
        #expect(TextAccuracy.strayWords(expected: ["OPEN"], found: ["|", "OPEN"]).isEmpty)  // single marks are OCR noise
    }

    @Test func aRequestChecksItsMergePlan() {
        func u(_ n: String) -> URL { URL(fileURLWithPath: "/m/\(n).safetensors") }
        var r = GenerationRequest(prompt: "x")
        r.merge = SmartMergePlan(inputs: SmartMergeInputs(base: u("b"), sft: u("s"), models: [u("a")]), sftShare: [1], sftLevel: 2, ratios: [:], product: .model)
        #expect(throws: EngineError.self) { try r.validate() }
    }
}
