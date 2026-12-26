import CoreGraphics
import Foundation
import ImageIO
import Testing
import UniformTypeIdentifiers

@testable import MossForgeCore
@testable import MossForgeEngine

/// A reference photo whose shape differs from the image's stretches the person (a square photo gave
/// 2:3 images ~8% longer faces, 2026-12-26), so Character Studio crops it to the shot's ratio first.
@Suite("ReferenceCrop — photo cropped to the shot's ratio")
struct ReferenceCropTests {
    @Test func squareToTwoThirdsTrimsTheSidesAroundTheFace() {
        let r = ReferenceCrop.rect(width: 900, height: 900, ratio: 2.0 / 3, face: CGPoint(x: 500, y: 300))
        #expect(r == CGRect(x: 200, y: 0, width: 600, height: 900))
    }

    @Test func portraitToSquareKeepsTheFaceInside() {
        let top = ReferenceCrop.rect(width: 600, height: 800, ratio: 1, face: CGPoint(x: 300, y: 230))
        #expect(top == CGRect(x: 0, y: 0, width: 600, height: 600))
        let low = ReferenceCrop.rect(width: 600, height: 800, ratio: 1, face: CGPoint(x: 300, y: 700))
        #expect(low == CGRect(x: 0, y: 200, width: 600, height: 600))
    }

    @Test func withoutAFaceItIsCentred() {
        #expect(ReferenceCrop.rect(width: 900, height: 900, ratio: 2.0 / 3, face: nil) == CGRect(x: 150, y: 0, width: 600, height: 900))
    }

    @Test func aMatchingRatioNeedsNoCrop() {
        #expect(ReferenceCrop.rect(width: 832, height: 1248, ratio: 832.0 / 1248, face: nil) == nil)
        #expect(ReferenceCrop.rect(width: 1000, height: 1010, ratio: 1, face: nil) == nil)
    }

    @Test func writesACroppedCopyAndLeavesThePhotoAlone() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("refcrop-\(UUID())")
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let photo = dir.appendingPathComponent("photo.png")
        try StubBackend.gradientPNG(width: 300, height: 300, seed: 1).write(to: photo)
        let before = try Data(contentsOf: photo)
        let cache = dir.appendingPathComponent("cache")
        let out = try ReferenceCrop.photo(photo, fitting: Dimensions(width: 832, height: 1248), in: cache)
        let size = try #require(SourceImage.size(of: out))
        #expect(size.width == 200 && size.height == 300)
        #expect(try Data(contentsOf: photo) == before)
        #expect(try ReferenceCrop.photo(photo, fitting: Dimensions(width: 1024, height: 1024), in: cache) == photo)
    }
}
