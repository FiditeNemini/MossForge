import AppKit
import Foundation
import Testing

@testable import MossForgeCore
@testable import MossForgeEngine

@Suite("Test image reader — a drawn picture scored end to end")
struct TestImageReaderTests {
    /// The poster as asked for, drawn with real fonts; `swap` prints the date in the wrong ink and the title at the bottom.
    private func draw(_ p: MergeTestPrompt, swap: Bool) throws -> URL {
        let size = CGSize(width: p.width, height: p.height)
        let c = CGContext(data: nil, width: p.width, height: p.height, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        c.setFillColor(CGColor(srgbRed: 0.96, green: 0.93, blue: 0.86, alpha: 1))
        c.fill(CGRect(origin: .zero, size: size))
        for t in p.targets {
            var b = t.box!
            if swap, t.text == "MIDNIGHT" { b.y = 0.55 }
            let ink = (swap && t.text == "FRIDAY 14 NOVEMBER" ? .green : t.colour!).rgb
            let font = CTFontCreateWithName("Helvetica-Bold" as CFString, b.h * size.height * 0.7, nil)
            let line = CTLineCreateWithAttributedString(NSAttributedString(string: t.text, attributes: [
                .font: font, .foregroundColor: NSColor(srgbRed: ink.r / 255, green: ink.g / 255, blue: ink.b / 255, alpha: 1).cgColor,
                NSAttributedString.Key(kCTForegroundColorAttributeName as String): CGColor(srgbRed: ink.r / 255, green: ink.g / 255, blue: ink.b / 255, alpha: 1),
            ]))
            let width = CTLineGetTypographicBounds(line, nil, nil, nil), fit = min(1, b.w * size.width / width)
            c.textMatrix = CGAffineTransform(scaleX: fit, y: 1)
            c.textPosition = CGPoint(x: b.x * size.width, y: (1 - b.y - b.h * 0.8) * size.height)
            CTLineDraw(line, c)
        }
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("reader-\(UUID().uuidString).png")
        let d = CGImageDestinationCreateWithURL(url as CFURL, "public.png" as CFString, 1, nil)!
        CGImageDestinationAddImage(d, c.makeImage()!, nil)
        #expect(CGImageDestinationFinalize(d))
        return url
    }

    @Test func aPerfectPosterScoresHighAndMistakesShow() throws {
        let p = MergeTestPrompt.suite.first { $0.id == "poster" }!
        let good = try draw(p, swap: false), bad = try draw(p, swap: true)
        defer { for u in [good, bad] { try? FileManager.default.removeItem(at: u) } }
        let g = TestImageReader.check(p, image: good)!, b = TestImageReader.check(p, image: bad)!
        func check(_ r: TestImageReader.Result, _ t: String) -> TextCheck { r.checks.first { $0.wanted == t }! }
        for c in g.checks { #expect(c.text > 90 && c.place! > 95 && c.colour! > 70, "\(c)") }
        #expect(g.stray.isEmpty)
        #expect(check(b, "MIDNIGHT").text > 90 && check(b, "MIDNIGHT").place! < 20)
        #expect(check(b, "FRIDAY 14 NOVEMBER").colour! < 20 && check(b, "FRIDAY 14 NOVEMBER").place! > 95)
    }
}
