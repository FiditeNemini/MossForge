import CoreGraphics
import Foundation
import ImageIO
import Testing

@testable import MossForgeEngine

/// Photos are read the right way up, and far-too-large ones are decoded small.
@Suite struct SourceImageTests {
    /// A stored-landscape image, left half red and right half blue, with an EXIF orientation.
    private func write(width: Int, height: Int, orientation: Int?, type: String = "public.png") throws -> URL {
        let ctx = try #require(
            CGContext(
                data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue))
        ctx.setFillColor(CGColor(srgbRed: 1, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width / 2, height: height))
        ctx.setFillColor(CGColor(srgbRed: 0, green: 0, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: width / 2, y: 0, width: width - width / 2, height: height))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("src-\(UUID().uuidString).img")
        let dest = try #require(CGImageDestinationCreateWithURL(url as CFURL, type as CFString, 1, nil))
        let props = orientation.map { [kCGImagePropertyOrientation: $0] as CFDictionary }
        CGImageDestinationAddImage(dest, try #require(ctx.makeImage()), props)
        #expect(CGImageDestinationFinalize(dest))
        return url
    }

    /// (r, g, b) at a point measured from the top left, as fractions of the size.
    private func pixel(_ image: CGImage, _ fx: Double, _ fy: Double) -> [UInt8] {
        let (w, h) = (image.width, image.height)
        var px = [UInt8](repeating: 0, count: w * h * 4)
        px.withUnsafeMutableBytes { buf in
            CGContext(
                data: buf.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
                .draw(image, in: CGRect(x: 0, y: 0, width: w, height: h))
        }
        let i = (Int(fy * Double(h)) * w + Int(fx * Double(w))) * 4
        return Array(px[i..<i + 3])
    }

    private func isRed(_ p: [UInt8]) -> Bool { p[0] > 200 && p[2] < 60 }
    private func isBlue(_ p: [UInt8]) -> Bool { p[2] > 200 && p[0] < 60 }

    @Test func sidewaysPhotoIsTurnedUpright() throws {
        // 6 = turn 90° clockwise to view: the stored left edge becomes the top.
        let url = try write(width: 64, height: 32, orientation: 6, type: "public.jpeg")
        defer { try? FileManager.default.removeItem(at: url) }
        let size = try #require(SourceImage.size(of: url))
        #expect(size == (32, 64))
        let image = try #require(SourceImage.upright(url))
        #expect((image.width, image.height) == (32, 64))
        #expect(isRed(pixel(image, 0.5, 0.2)))
        #expect(isBlue(pixel(image, 0.5, 0.8)))
    }

    @Test func largePhotoIsDecodedAtAboutTwiceTheTarget() throws {
        let url = try write(width: 4000, height: 3000, orientation: nil, type: "public.jpeg")
        defer { try? FileManager.default.removeItem(at: url) }
        let image = try #require(SourceImage.upright(url, covering: (500, 500)))
        // Covering 500×500 from 4:3 needs 667×500; twice that.
        #expect(abs(image.width - 1334) <= 2 && abs(image.height - 1000) <= 2)
        #expect(isRed(pixel(image, 0.2, 0.5)) && isBlue(pixel(image, 0.8, 0.5)))
    }

    @Test func largeSidewaysPhotoCoversTheTarget() throws {
        let url = try write(width: 4000, height: 3000, orientation: 8, type: "public.jpeg")
        defer { try? FileManager.default.removeItem(at: url) }
        let image = try #require(SourceImage.upright(url, covering: (600, 900)))
        #expect(image.width < image.height)
        #expect(image.width >= 600 && image.height >= 900 && image.height < 4000)
    }

    @Test func ordinaryPhotoKeepsItsSize() throws {
        let url = try write(width: 640, height: 480, orientation: 1)
        defer { try? FileManager.default.removeItem(at: url) }
        for target in [nil, (width: 1024, height: 1024), (width: 512, height: 512)] {
            let image = try #require(SourceImage.upright(url, covering: target))
            #expect((image.width, image.height) == (640, 480))
        }
    }

    @Test func unreadableFileIsNil() {
        let missing = URL(fileURLWithPath: "/nonexistent-\(UUID().uuidString).jpg")
        #expect(SourceImage.upright(missing) == nil)
        #expect(SourceImage.size(of: missing) == nil)
    }
}
