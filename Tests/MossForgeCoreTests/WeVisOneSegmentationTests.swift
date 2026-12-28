import Foundation
import Testing

@testable import MossForgeCore

/// WeVisOne-VL-4B segments a box by teacher forcing: the chat asks for alpha mattes of a phrase and the
/// assistant reply already holds the box followed by `<OBJ>`; the decoder reads that token's hidden state.
@Suite struct WeVisOneSegmentationTests {
    @Test func promptEndsThePhraseWithAFullStop() {
        #expect(WeVisOneSegmentation.prompt("the left cat")
            == "Locate the instances that match the following description and provide the alpha mattes: the left cat.")
        #expect(WeVisOneSegmentation.prompt("  a cat? ").hasSuffix("mattes: a cat?"))
    }

    @Test func replyWritesEachBoxThenObj() {
        let boxes = [GroundingBox(x1: 65, y1: 455, x2: 488, y2: 787), GroundingBox(x1: 545, y1: 431, x2: 905, y2: 772)]
        #expect(WeVisOneSegmentation.reply(phrase: "cat", boxes: boxes)
            == "<ref>cat</ref><box><65><455><488><787><OBJ>,<545><431><905><772><OBJ></box>")
    }

    @Test func replyClampsCoordinatesToTheGrid() {
        let r = WeVisOneSegmentation.reply(phrase: "x", boxes: [GroundingBox(x1: -3, y1: 0, x2: 1004, y2: 1000)])
        #expect(r == "<ref>x</ref><box><0><0><1000><1000><OBJ></box>")
    }

    @Test func chatIsSystemUserImageThenTheTeacherForcedReply() {
        let chat = WeVisOneSegmentation.chat(imageTokens: 2, phrase: "cat", boxes: [GroundingBox(x1: 1, y1: 2, x2: 3, y2: 4)])
        let expected = """
            <|im_start|>system
            You are a helpful assistant.<|im_end|>
            <|im_start|>user
            <|vision_start|><|image_pad|><|image_pad|><|vision_end|>\
            Locate the instances that match the following description and provide the alpha mattes: cat.<|im_end|>
            <|im_start|>assistant
            <ref>cat</ref><box><1><2><3><4><OBJ></box><|im_end|>

            """
        #expect(chat == expected)
    }

    @Test func boxesAreNormalisedXYXY() {
        #expect(WeVisOneSegmentation.unitBox(GroundingBox(x1: 65, y1: 455, x2: 488, y2: 787)) == [0.065, 0.455, 0.488, 0.787])
    }
}
