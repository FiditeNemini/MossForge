import Foundation
import MossForgeCore
import MossForgeEngine

/// Edit → Mask… → Find region: type what to change ("the left cat", or an instruction like "remove the
/// left cat") and the grounding model (plus the segmenter, when the backend has one) fills the mask.
/// Kept in its own file so the Edit views only gain one row in `EditMaskSheet`.
extension AppStore {
    var canFindRegion: Bool { engine.capabilities.contains(.grounding) }

    /// The region for `text` in `source`, on a `width`×`height` token grid (the sheet's — the output canvas).
    func findRegion(in source: URL, text: String, width: Int, height: Int) async throws -> (mask: EditMask, summary: String) {
        let (engine, queue) = (engine, inferenceQueue)
        let r = try await queue.run { try await engine.findRegion(RegionRequest(image: source, instruction: text)) }
        let mask = (r.mask.width, r.mask.height) == (width, height)
            ? r.mask
            : EditMask.resampled(from: r.mask.values, width: r.mask.width, height: r.mask.height, toWidth: width, toHeight: height)
        let count = r.boxes.count == 1 ? "1 region" : "\(r.boxes.count) regions"
        return (mask, "Found “\(r.phrase.text)”: \(count)\(r.segmented ? ", outlined" : ", boxes")")
    }
}
