import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

/// Find region: edit instruction → caption phrase → grounding boxes → (segmenter mask) → Edit mask.
/// Grounding and segmentation are engine capabilities; the orchestration lives in `MossEngine` and runs
/// on the stub with no weights.
@Suite struct FindRegionTests {
    static func image(width: Int = 256, height: Int = 128) throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("find-region-\(UUID().uuidString).png")
        try CaptionCapabilityTests.png(width: width, height: height).write(to: url)
        return url
    }

    @Test func stubAdvertisesGroundingAndSegmentation() {
        let caps = StubBackend().capabilities
        #expect(caps.contains(.grounding) && caps.contains(.segmentation))
        #expect(caps.names.contains("ground") && caps.names.contains("segment"))
    }

    /// The stub grounds the whole caption with two instances (left and right thirds).
    @Test func stubGroundsTheCaption() async throws {
        let url = try Self.image()
        let r = try await MossEngine().ground(GroundingRequest(image: url, caption: "two cats"))
        #expect(r.width == 256 && r.height == 128)
        #expect(r.phrases.count == 1 && r.phrases[0].text == "two cats" && r.phrases[0].boxes.count == 2)
    }

    /// "remove the left cat": the verb is stripped, the phrase matched, the left instance chosen, and the
    /// box becomes a token mask on the image's 16 px grid.
    @Test func findRegionFromAnInstruction() async throws {
        let url = try Self.image()
        let r = try await MossEngine().findRegion(RegionRequest(image: url, instruction: "remove the left cat", segment: false, margin: 0))
        #expect(r.target == "the left cat")
        #expect(r.boxes.count == 1 && r.boxes[0].x2 <= 500)
        #expect(r.mask.width == 16 && r.mask.height == 8)
        #expect(r.mask.values[5 * 16 + 2] == 1)  // inside the left box
        #expect(r.mask.values[5 * 16 + 13] == 0)  // the right instance is kept
        #expect(r.segmented == false)
    }

    /// With segmentation the stub's mask (an ellipse inside each box) replaces the box: fewer cells change.
    @Test func segmentationRefinesTheBox() async throws {
        let url = try Self.image()
        let engine = MossEngine()
        let boxOnly = try await engine.findRegion(RegionRequest(image: url, instruction: "the left cat", segment: false, margin: 0))
        let refined = try await engine.findRegion(RegionRequest(image: url, instruction: "the left cat", segment: true, margin: 0))
        #expect(refined.segmented)
        #expect(refined.mask.coverage > 0 && refined.mask.coverage < boxOnly.mask.coverage)
    }

    /// A target the grounding can't place is an error the UI can show, not an empty mask.
    @Test func nothingFoundThrows() async throws {
        let url = try Self.image()
        // The stub grounds whatever caption it is given; an explicit caption that doesn't mention the target can't match.
        let request = RegionRequest(image: url, instruction: "remove the spaceship", caption: "two cats on a sofa", segment: false)
        await #expect(throws: EngineError.self) { try await MossEngine().findRegion(request) }
    }

    @Test func layoutFindsTheGroundingAndSegmentationModels() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("layout-\(UUID().uuidString)")
        let g = dir.appendingPathComponent(MossModelLayout.Component.groundingModel.candidates[0])
        try FileManager.default.createDirectory(at: g.deletingLastPathComponent(), withIntermediateDirectories: true)
        try Data().write(to: g)
        #expect(MossModelLayout.find(.groundingModel, in: dir) == g)
        #expect(MossModelLayout.find(.segmentationModel, in: dir) == nil)
    }
}
