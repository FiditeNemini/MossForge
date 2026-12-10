import Foundation
import Testing

@testable import MossForgeCore

/// ostris/caption_grounding_2B: numbered caption in, `first last x1 y1 x2 y2 […]` lines out (0–1000
/// boxes). The parser, the prompt and the region picking are pure logic; the model runs in MLX.
@Suite struct CaptionGroundingTests {
    static let caption = "two tiny egyptian maus stalking prey at a Thanksgiving dinner table, bokeh"

    @Test func wordsSplitOnWhitespaceAndNumberFromZero() {
        #expect(CaptionGrounding.words("  two  tiny\negyptian ") == ["two", "tiny", "egyptian"])
        #expect(CaptionGrounding.numbered(Self.caption)
            == "0:two 1:tiny 2:egyptian 3:maus 4:stalking 5:prey 6:at 7:a 8:Thanksgiving 9:dinner 10:table, 11:bokeh")
    }

    /// The user turn: the image first, then the numbered caption; no system prompt, thinking closed.
    @Test func chatPutsTheImageBeforeTheNumberedCaption() {
        let chat = CaptionGrounding.chat(imageTokens: 3, caption: "a cat")
        #expect(chat == "<|im_start|>user\n<|vision_start|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>0:a 1:cat"
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }

    /// The model card's answer for the cats caption.
    @Test func parsesTheModelCardAnswer() throws {
        let answer = "0 5 113 592 462 817 589 602 915 820\n8 10 0 352 1000 1000\n"
        let phrases = CaptionGrounding.parse(answer, caption: Self.caption)
        #expect(phrases.count == 2)
        #expect(phrases[0].first == 0 && phrases[0].last == 5)
        #expect(phrases[0].text == "two tiny egyptian maus stalking prey")
        #expect(phrases[0].boxes == [GroundingBox(x1: 113, y1: 592, x2: 462, y2: 817), GroundingBox(x1: 589, y1: 602, x2: 915, y2: 820)])
        #expect(phrases[1].text == "Thanksgiving dinner table,")
        #expect(phrases[1].boxes == [GroundingBox(x1: 0, y1: 352, x2: 1000, y2: 1000)])
    }

    /// Pixel boxes use the card's integer scaling (`x · width // 1000`): its 1216×896 example.
    @Test func boxesScaleToPixelsLikeTheModelCard() {
        let b = GroundingBox(x1: 113, y1: 592, x2: 462, y2: 817)
        let p = b.pixelRect(width: 1216, height: 896)
        #expect(p == [137, 530, 561, 732])
        #expect(GroundingBox(x1: 0, y1: 352, x2: 1000, y2: 1000).pixelRect(width: 1216, height: 896) == [0, 315, 1216, 896])
    }

    /// Malformed output never throws: bad lines, out-of-range word numbers and a trailing partial box
    /// are dropped; coordinates clamp to 0…1000 and swapped corners are ordered.
    @Test func parserIsLenient() {
        let answer = """
            garbage line
            3 1 10 10 20 20
            0 1 900 50 100 1200 5 5
            2 99 1 2 3 4
            1 1
            """
        let phrases = CaptionGrounding.parse(answer, caption: "a red cat")
        #expect(phrases.count == 1)
        #expect(phrases[0].first == 0 && phrases[0].last == 1 && phrases[0].text == "a red")
        #expect(phrases[0].boxes == [GroundingBox(x1: 100, y1: 50, x2: 900, y2: 1000)])
    }

    // MARK: Picking the region to edit

    static let cats = [
        GroundedPhrase(first: 0, last: 5, text: "two tiny egyptian maus stalking prey", boxes: [
            GroundingBox(x1: 113, y1: 592, x2: 462, y2: 817), GroundingBox(x1: 589, y1: 602, x2: 915, y2: 820),
        ]),
        GroundedPhrase(first: 8, last: 10, text: "Thanksgiving dinner table,", boxes: [GroundingBox(x1: 0, y1: 352, x2: 1000, y2: 1000)]),
    ]

    /// The phrase sharing most words with the target wins (punctuation and case ignored).
    @Test func picksThePhraseThatMatchesTheTarget() {
        #expect(CaptionGrounding.pick(Self.cats, target: "the dinner table")?.text == "Thanksgiving dinner table,")
        #expect(CaptionGrounding.pick(Self.cats, target: "maus")?.first == 0)
        #expect(CaptionGrounding.pick(Self.cats, target: "a spaceship") == nil)
        // No target: the first phrase.
        #expect(CaptionGrounding.pick(Self.cats, target: "")?.first == 0)
    }

    /// Spatial words choose among a phrase's instances; without one, every instance is kept.
    @Test func spatialHintChoosesAnInstance() {
        let boxes = Self.cats[0].boxes
        #expect(CaptionGrounding.select(boxes, hint: "the left cat") == [boxes[0]])
        #expect(CaptionGrounding.select(boxes, hint: "rightmost cat") == [boxes[1]])
        #expect(CaptionGrounding.select(boxes, hint: "the cat") == boxes)
        let stacked = [GroundingBox(x1: 0, y1: 600, x2: 100, y2: 700), GroundingBox(x1: 0, y1: 0, x2: 300, y2: 300)]
        #expect(CaptionGrounding.select(stacked, hint: "top shelf") == [stacked[1]])
        #expect(CaptionGrounding.select(stacked, hint: "the bottom one") == [stacked[0]])
        #expect(CaptionGrounding.select(stacked, hint: "the biggest") == [stacked[1]])
        #expect(CaptionGrounding.select(stacked, hint: "smaller") == [stacked[0]])
    }

    /// An edit instruction → the thing to find (the grounding model wants caption phrases, not verbs).
    @Test func targetFromInstructionStripsTheEditVerb() {
        #expect(CaptionGrounding.target(fromInstruction: "remove the left cat") == "the left cat")
        #expect(CaptionGrounding.target(fromInstruction: "Replace the red car with a bicycle") == "the red car")
        #expect(CaptionGrounding.target(fromInstruction: "change the colour of the sofa to green") == "the sofa")
        #expect(CaptionGrounding.target(fromInstruction: "make the sky purple") == "the sky")
        #expect(CaptionGrounding.target(fromInstruction: "turn the dog into a cat") == "the dog")
        #expect(CaptionGrounding.target(fromInstruction: "put a hat on the man") == "the man")
        #expect(CaptionGrounding.target(fromInstruction: "a cat on a sofa") == "a cat on a sofa")
    }

    /// A segmented mask is grown by whole cells (square neighbourhood) so the edit blends in.
    @Test func maskDilatesByCells() {
        var m = EditMask.empty(width: 4, height: 3)
        m.values[1 * 4 + 1] = 1
        #expect(m.dilated(by: 0) == m)
        #expect(m.dilated(by: 1).values == [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0])
    }

    /// Boxes → the DiT token mask (16 px cells), grown by `margin` cells.
    @Test func boxesBecomeATokenMask() {
        // 64×32 image → 4×2 tokens; the left half box covers columns 0–1.
        let m = CaptionGrounding.tokenMask(boxes: [GroundingBox(x1: 0, y1: 0, x2: 500, y2: 1000)], width: 64, height: 32, margin: 0)
        #expect(m.width == 4 && m.height == 2)
        #expect(m.values == [1, 1, 0, 0, 1, 1, 0, 0])
        let grown = CaptionGrounding.tokenMask(boxes: [GroundingBox(x1: 0, y1: 0, x2: 250, y2: 500)], width: 64, height: 32, margin: 1)
        #expect(grown.values == [1, 1, 0, 0, 1, 1, 0, 0])
    }
}
