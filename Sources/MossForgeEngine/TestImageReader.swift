import CoreGraphics
import Foundation
import ImageIO
import MossForgeCore
@preconcurrency import Vision

/// Reads a rendered test image back: what text is there, where, and in what colour.
public enum TestImageReader {
    public struct Result: Sendable, Equatable {
        public var checks: [TextCheck]
        public var stray: [String]
        public var lines: [ReadLine]
    }

    public static func check(_ prompt: MergeTestPrompt, image url: URL) -> Result? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil), let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { return nil }
        let lines = read(image)
        var checks = TextAdherence.check(prompt.targets, lines: lines)
        for (i, t) in prompt.targets.enumerated() where t.colour != nil && !checks[i].boxes.isEmpty {
            let scores = checks[i].boxes.compactMap { box in letters(image, box).map { TextColour.score($0, wanted: t.colour!) } }
            checks[i].colour = scores.isEmpty ? 0 : scores.reduce(0, +) / Double(scores.count)
        }
        return Result(checks: checks, stray: TextAdherence.strayWords(prompt.targets, lines: lines), lines: lines)
    }

    static func read(_ image: CGImage) -> [ReadLine] {
        let request = VNRecognizeTextRequest()
        request.recognitionLevel = .accurate
        request.usesLanguageCorrection = false  // it would repair the model's spelling
        request.recognitionLanguages = ["en-US"]
        try? VNImageRequestHandler(cgImage: image).perform([request])
        return (request.results ?? []).compactMap { seen -> ReadLine? in
            guard let best = seen.topCandidates(1).first else { return nil }
            var words: [ReadLine.Word] = []
            for word in best.string.split(separator: " ") {
                let b = (try? best.boundingBox(for: word.startIndex..<word.endIndex))?.boundingBox ?? seen.boundingBox
                words.append(.init(text: String(word), box: .init(x: b.minX, y: 1 - b.maxY, w: b.width, h: b.height)))  // Vision counts from the bottom
            }
            return ReadLine(words: words)
        }
    }

    /// The letters' colour inside a box, with a little of the background around it.
    static func letters(_ image: CGImage, _ box: TextTarget.Box) -> RGB? {
        let (w, h) = (Double(image.width), Double(image.height)), pad = box.h * h * 0.12
        let crop = CGRect(x: box.x * w - pad, y: box.y * h - pad, width: box.w * w + 2 * pad, height: box.h * h + 2 * pad).integral
            .intersection(CGRect(x: 0, y: 0, width: w, height: h))
        guard !crop.isEmpty, let cut = image.cropping(to: crop) else { return nil }
        var bytes = [UInt8](repeating: 0, count: cut.width * cut.height * 4)
        let drawn = bytes.withUnsafeMutableBytes { p -> Bool in
            guard let c = CGContext(
                data: p.baseAddress, width: cut.width, height: cut.height, bitsPerComponent: 8, bytesPerRow: cut.width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return false }
            c.draw(cut, in: CGRect(x: 0, y: 0, width: cut.width, height: cut.height))
            return true
        }
        guard drawn else { return nil }
        // A few thousand evenly spaced pixels say as much about a colour as a masthead's hundred thousand.
        let step = max(1, Int((Double(cut.width * cut.height) / 6000).squareRoot()))
        let columns = Array(stride(from: 0, to: cut.width, by: step))
        let pixels = stride(from: 0, to: cut.height, by: step).flatMap { y in
            columns.map { x -> RGB in
                let i = (y * cut.width + x) * 4
                return RGB(Double(bytes[i]), Double(bytes[i + 1]), Double(bytes[i + 2]))
            }
        }
        return TextColour.letters(pixels: pixels, width: columns.count)
    }
}
