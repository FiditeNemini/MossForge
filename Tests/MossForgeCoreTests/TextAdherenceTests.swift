import Foundation
import Testing

@testable import MossForgeCore

@Suite("Text adherence — right words, right place, right colour")
struct TextAdherenceTests {
    private func line(_ s: String, _ x: Double, _ y: Double, _ w: Double = 0.2, _ h: Double = 0.04) -> ReadLine {
        let words = s.split(separator: " ").map(String.init), step = w / Double(words.count)
        return ReadLine(words: words.enumerated().map { .init(text: $1, box: .init(x: x + Double($0) * step, y: y, w: step, h: h)) })
    }

    @Test func aPriceOnTheSameLineAsItsDishIsFoundOnItsOwn() {
        let t = [TextTarget("Smoked Trout Toast", in: .init(x: 0, y: 0.3, w: 0.6, h: 0.1)), TextTarget("$18.50", in: .init(x: 0.6, y: 0.3, w: 0.4, h: 0.1))]
        let r = TextAdherence.check(t, lines: [line("Smoked Trout Toast $18.50", 0.05, 0.33, 0.9)])
        #expect(r.map(\.text) == [100, 100] && r.map(\.place) == [100, 100])
    }

    @Test func stackedLinesCountAsOneTarget() {
        let r = TextAdherence.check([TextTarget("THE NEW\nNATURAL", in: .init(x: 0, y: 0.4, w: 0.4, h: 0.2))], lines: [line("THE NEW", 0.05, 0.45), line("NATURAL", 0.05, 0.5)])
        #expect(r[0].text == 100 && r[0].place == 100 && r[0].boxes.count == 2)
    }

    @Test func aWrappedDishIsReadAroundThePriceBesideIt() {
        let t = [TextTarget("Smoked Trout Toast"), TextTarget("$18.50")]
        let r = TextAdherence.check(t, lines: [line("Smoked Trout $18.50", 0.05, 0.3, 0.9), line("Toast", 0.2, 0.36)])
        #expect(r.map(\.text) == [100, 100] && r[0].boxes.count == 2)
    }

    @Test func placementFallsAwayWithDistanceAndMissingTextScoresNothing() {
        let t = [TextTarget("OPEN", in: .init(x: 0, y: 0, w: 0.3, h: 0.1)), TextTarget("CLOSED", in: .init(x: 0, y: 0, w: 1, h: 1))]
        let near = TextAdherence.check(t, lines: [line("OPEN", 0.05, 0.15)]), far = TextAdherence.check(t, lines: [line("OPEN", 0.7, 0.9)])
        #expect(near[0].place! < 100 && near[0].place! > 50 && far[0].place == 0)
        #expect(near[1].text == 0 && near[1].place == 0 && near[1].boxes.isEmpty)
        #expect(TextAdherence.check([TextTarget("OPEN")], lines: [line("OPEN", 0, 0)])[0].place == nil)
    }

    @Test func theLettersColourIsReadNotTheBackgrounds() {
        // 20 × 10: a cream field, red letters inside, none touching the edge.
        let cream = RGB(245, 238, 220), red = RGB(214, 32, 38)
        let pixels = (0..<200).map { (i: Int) -> RGB in
            let inside = (3..<17).contains(i % 20) && (3..<7).contains(i / 20)
            return inside && i % 3 != 0 ? red : cream
        }
        let got = TextColour.letters(pixels: pixels, width: 20)!
        #expect(TextColour.score(got, wanted: red) == 100)
        #expect(TextColour.score(got, wanted: cream) == 0 && TextColour.score(got, wanted: RGB(20, 110, 70)) == 0)
        #expect(TextColour.letters(pixels: Array(repeating: cream, count: 200), width: 20) == nil)
        let nearly = TextColour.score(RGB(10, 10, 12), wanted: RGB(20, 34, 84))  // black for navy: partly right
        #expect(nearly > 20 && nearly < 90)
    }

    @Test func theHardPromptsSpellOutEveryTarget() throws {
        let hard = MergeTestPrompt.suite.filter(\.hard)
        #expect(hard.map(\.id) == ["poster", "menu", "bottles", "people"])
        for p in hard {
            try GenerationRequest(prompt: p.prompt, width: p.width, height: p.height, seed: p.seed).validate()
            for t in p.targets { #expect(p.prompt.contains(t.text) && t.box != nil && t.colour != nil && !t.style.isEmpty, "\(p.id): \(t.text)") }
        }
        #expect(hard[0].targets.count == 9)
    }
}
