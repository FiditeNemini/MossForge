import Foundation
import MLX
import MossForgeCore
import MossForgeEngine

/// tencent/WeVisOne-VL-4B on MLX as Find region's segmenter: grounding boxes → one alpha matte per box.
/// No generation: the reply `<ref>phrase</ref><box>…<OBJ></box>` is teacher-forced with the boxes
/// (`WeVisOneSegmentation.chat`), one forward pass of the Qwen3-VL-4B (vision tower with DeepStack +
/// `Qwen3VLText`) gives each `<OBJ>`'s last-layer hidden state, and `WeVisOneDecoder` turns those, the boxes
/// and the pre-merge ViT features of blocks 5/11/17/23 into 1024² logits, upsampled (as probabilities) to the
/// photo. ~9 GB bf16 + 38 MB decoder, loaded on first use and kept until `release()`.
public final class MossSegmenter: @unchecked Sendable {
    public let weights: URL
    public let dtype: DType
    private var tokenizer: MossTokenizer?
    private var text: Qwen3VLText?
    private var tower: QwenVisionTower?
    private var decoder: WeVisOneDecoder?

    /// - Parameter weights: `model.safetensors`; its folder holds the tokenizer and `mask_decoder.safetensors`.
    public init(weights: URL, dtype: DType = .bfloat16) {
        self.weights = weights
        self.dtype = dtype
    }

    public var isLoaded: Bool { text != nil }

    public func release() {
        text = nil
        tower = nil
        decoder = nil
        MLX.GPU.clearCache()
    }

    public static func decoderURL(for weights: URL) -> URL {
        weights.deletingLastPathComponent().appendingPathComponent("mask_decoder.safetensors")
    }

    func load() async throws -> (MossTokenizer, Qwen3VLText, QwenVisionTower, WeVisOneDecoder) {
        let folder = weights.deletingLastPathComponent()
        let decoderFile = Self.decoderURL(for: weights)
        guard FileManager.default.fileExists(atPath: decoderFile.path) else {
            throw EngineError.backendFailure(
                "the segmenter needs \(decoderFile.lastPathComponent) next to model.safetensors — convert mask_decoder.pt once with "
                    + "`python3 -I Scripts/segment_ref.py` (it writes the safetensors copy)")
        }
        if tokenizer == nil { tokenizer = try await MossTokenizer.load(folder: folder) }
        if text == nil { text = try Qwen3VLText.load(url: weights, dtype: dtype) }
        if tower == nil {
            var config = try QwenVisionConfig.fromHeader(url: weights)
            config.deepstackIndexes = [5, 11, 17]
            tower = try QwenVisionTower.load(url: weights, config: config, dtype: dtype)
        }
        if decoder == nil { decoder = try WeVisOneDecoder.load(url: decoderFile) }
        return (tokenizer!, text!, tower!, decoder!)
    }

    /// One forward → per-box `<OBJ>` states and the decoder's inputs. `stages` gets the intermediates.
    func logits(image: RGB8, phrase: String, boxes: [GroundingBox], stages: ((String, MLXArray) -> Void)? = nil) async throws -> MLXArray {
        let (tok, text, tower, decoder) = try await load()
        guard let pad = tok.id(of: WeVisOneSegmentation.imagePad), let obj = tok.id(of: WeVisOneSegmentation.objToken) else {
            throw EngineError.backendFailure("segmenter tokenizer lacks <|image_pad|> / <OBJ>")
        }
        let (rh, rw) = QwenVisionGeometry.smartResize(
            height: image.height, width: image.width, minPixels: WeVisOneSegmentation.minPixels, maxPixels: WeVisOneSegmentation.maxPixels)
        let (patches, grid) = QwenVisionPreprocess.preprocess(image, height: rh, width: rw)
        let taps = WeVisOneSegmentation.featureBlocks
        let vision = tower.forward(patches.asType(dtype), gridTHW: [(grid.t, grid.h, grid.w)], taps: Set(taps))
        stages?("image_tokens", vision.tokens)
        for (i, d) in vision.deepstack.enumerated() { stages?("deepstack\(i)", d) }

        var ids = tok.ids(WeVisOneSegmentation.chat(imageTokens: grid.tokens, phrase: phrase, boxes: boxes))
        stages?("prompt_ids", MLXArray(ids.map(Int32.init)))
        let objRows = ids.indices.filter { ids[$0] == obj }
        guard objRows.count == boxes.count, let lastObj = objRows.last else {
            throw EngineError.backendFailure("teacher-forced reply has \(objRows.count) <OBJ> for \(boxes.count) boxes")
        }
        ids = Array(ids[...lastObj])  // causal: nothing after the last <OBJ> matters
        let hidden = text.lastHidden(ids: ids, imagePad: pad, tokens: vision.tokens, deepstack: vision.deepstack, grid: grid)
        let tSeg = hidden.take(MLXArray(objRows.map(Int32.init)), axis: 0).asType(.float32)
        stages?("t_seg", tSeg)

        let order = MLXArray(WeVisOneMath.rowMajorFromMergeBlocks(height: grid.h, width: grid.w).map(Int32.init))
        let maps = taps.map { vision.taps[$0]!.take(order, axis: 0).reshaped(1, grid.h, grid.w, -1).asType(.float32) }
        stages?("maps", stacked(maps.map { $0[0].transposed(2, 0, 1) }, axis: 0))
        let side = WeVisOneSegmentation.canvas
        let canvas = PILResample.bicubic(image.pixels, width: image.width, height: image.height, channels: 3, toWidth: side, toHeight: side)
        let rgb = (MLXArray(canvas, [1, side, side, 3]).asType(.float32) / 255)
        return decoder(image: rgb, maps: maps, tSeg: tSeg, boxes: boxes.map(WeVisOneSegmentation.unitBox), stages: stages)
    }

    /// Sigmoid, then bilinear to the photo's size (`_masks_from_logits`) → `[n, H, W]`.
    static func probabilities(_ logits: MLXArray, width: Int, height: Int) -> MLXArray {
        let p = sigmoid(logits)[.ellipsis, .newAxis]
        return WeVisOneDecoder.bilinear(p, (height, width)).squeezed(axis: 3)
    }

    public func segment(_ request: SegmentationRequest, progress: ProgressHandler? = nil) async throws -> SegmentationResult {
        guard FileManager.default.fileExists(atPath: request.image.path) else { throw EngineError.inputNotFound(request.image) }
        guard !request.boxes.isEmpty else { throw EngineError.invalidRequest("nothing to outline: no boxes") }
        progress?(GenerationProgress(step: 0, totalSteps: 0, message: "loading the segmenter"))
        let image = try RGB8.load(url: request.image)
        progress?(GenerationProgress(step: 0, totalSteps: 0, message: "outlining \(request.boxes.count) region(s)"))
        let logits = try await logits(image: image, phrase: request.phrase, boxes: request.boxes)
        let probs = Self.probabilities(logits, width: image.width, height: image.height)
        eval(probs)
        let masks = (0..<request.boxes.count).map { probs[$0].flattened().asArray(Float.self) }
        return SegmentationResult(width: image.width, height: image.height, masks: masks)
    }
}

/// `moss-mlx segment-parity <models> <fixtureDir>` — the segmenter against `Scripts/segment_ref.py`, stage by
/// stage (vision tokens + DeepStack, prompt ids, `<OBJ>` states, pre-merge maps, then each decoder stage fed the
/// reference's inputs so it isolates the decoder, then end to end). F32 gates; bf16 (shipping) is reported.
public enum SegmentParity {
    public static func run(models: URL, fixtures: URL) async throws -> (lines: [String], passed: Bool) {
        let fx = try MLX.loadArrays(url: fixtures.appendingPathComponent("segment.safetensors"))
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: fixtures.appendingPathComponent("segment.json"))) as! [String: Any]
        guard let weights = MossModelLayout.find(.segmentationModel, in: models) else {
            throw EngineError.inputNotFound(models.appendingPathComponent(MossModelLayout.Component.segmentationModel.candidates[0]))
        }
        let imageURL = URL(fileURLWithPath: meta["image"] as! String, relativeTo: models.deletingLastPathComponent())
        let phrase = meta["phrase"] as! String
        let boxes = (meta["boxes"] as! [[Int]]).map { GroundingBox(x1: $0[0], y1: $0[1], x2: $0[2], y2: $0[3]) }
        var lines: [String] = []
        var passed = true
        func gate(_ ok: Bool, _ line: String) {
            passed = passed && ok
            lines.append("\(ok ? "✓" : "✘") \(line)")
        }
        func rel(_ a: MLXArray, _ b: MLXArray) -> Float {
            let (a, b) = (a.asType(.float32), b.asType(.float32))
            return (sqrt(((a - b) * (a - b)).sum()) / (sqrt((b * b).sum()) + 1e-12)).item(Float.self)
        }
        let image = try RGB8.load(url: imageURL)

        for dtype in [DType.float32, .bfloat16] {
            let tag = dtype == .float32 ? "f32" : "bf16"
            let seg = MossSegmenter(weights: weights, dtype: dtype)
            var got: [String: MLXArray] = [:]
            let start = Date()
            let logits = try await seg.logits(image: image, phrase: phrase, boxes: boxes) { got[$0] = $1 }
            let masks = MossSegmenter.probabilities(logits, width: image.width, height: image.height)
            eval(masks)
            let secs = Date().timeIntervalSince(start)
            let strict = dtype == .float32
            func check(_ key: String, _ ref: String, _ tol: Float) {
                guard let a = got[key], let b = fx[ref] else { return lines.append("· [\(tag)] \(key): missing") }
                let e = rel(a, b)
                let line = String(format: "[%@] %@ rel-err %.3g", tag, key, e)
                if strict { gate(e < tol, line) } else { lines.append("· " + line) }
            }
            if strict {
                let ids = got["prompt_ids"]!.asArray(Int32.self), want = fx["prompt_ids"]!.asArray(Int32.self)
                gate(Array(want.prefix(ids.count)) == ids, "prompt: \(ids.count) ids (reference \(want.count), cut after the last <OBJ>)")
            }
            check("image_tokens", "image_tokens", 1e-3)
            check("deepstack0", "deepstack0", 1e-3)
            check("maps", "maps", 1e-3)
            check("t_seg", "t_seg", 2e-3)
            for s in ["memory", "queries", "pixel_feature", "coarse", "logits_s2", "logits_s1"] { check(s, "stage_" + s, 1e-2) }
            let ref = fx["masks"]!
            let iou = ((masks .> 0.5) .&& (ref .> 0.5)).sum().item(Float.self) / max(1, ((masks .> 0.5) .|| (ref .> 0.5)).sum().item(Float.self))
            let maxAbs = abs(masks - ref).max().item(Float.self)
            let line = String(format: "[%@] masks: IoU@0.5 %.4f, max|Δp| %.3g, coverage %.4f (%.1fs)", tag, iou, maxAbs,
                (masks .> 0.5).mean().item(Float.self), secs)
            if strict { gate(iou > 0.99, line) } else { lines.append("· " + line) }

            if strict {
                // Decoder alone on the reference's inputs.
                let dec = try WeVisOneDecoder.load(url: MossSegmenter.decoderURL(for: weights))
                let maps = (0..<4).map { fx["maps"]![$0].transposed(1, 2, 0)[.newAxis] }
                let rgb = fx["cnn_image"]!.transposed(1, 2, 0)[.newAxis]
                var st: [String: MLXArray] = [:]
                _ = dec(image: rgb, maps: maps, tSeg: fx["t_seg"]!, boxes: boxes.map(WeVisOneSegmentation.unitBox)) { st[$0] = $1 }
                for s in ["memory", "content", "query_position", "queries", "pixel_feature", "coarse", "logits_s2", "logits_s1"] {
                    let e = rel(st[s]!, fx["stage_" + s]!)
                    gate(e < 1e-3, String(format: "decoder on reference inputs: %@ rel-err %.3g", s, e))
                }
            }
            seg.release()
        }
        return (lines, passed)
    }
}
