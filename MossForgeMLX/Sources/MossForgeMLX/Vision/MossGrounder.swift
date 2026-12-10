import Foundation
import MLX
import MossForgeCore
import MossForgeEngine

extension QwenVisionConfig {
    /// The tower's sizes from a Qwen3.5 VLM header (`model.visual.*`), so the 2B grounding model (depth 24,
    /// hidden 1024, MLP 4096, merger → 2048) loads through the same tower as the 9B. Heads stay 16 (the
    /// family's; the header can't carry them).
    public static func fromHeader(url: URL) throws -> QwenVisionConfig {
        let plan = try MossWeightPlan.build(url: url, prefix: "model.visual.")
        let shapes = Dictionary(plan.entries.map { ($0.key, $0.shape) }, uniquingKeysWith: { a, _ in a })
        guard let pe = shapes["patch_embed.proj.weight"], let pos = shapes["pos_embed.weight"],
            let fc1 = shapes["blocks.0.mlp.linear_fc1.weight"], let out = shapes["merger.linear_fc2.weight"]
        else { throw WeightLoaderError.missingTensors(["model.visual.* (no Qwen3.5 vision tower)"]) }
        var c = QwenVisionConfig()
        c.hidden = pe[0]
        c.headDim = c.hidden / c.heads
        c.intermediate = fc1[0]
        c.outHidden = out[0]
        c.numPositions = pos[0]
        c.gridSide = Int(Double(pos[0]).squareRoot())
        var depth = 0
        while shapes["blocks.\(depth).norm1.weight"] != nil { depth += 1 }
        c.depth = depth
        return c
    }
}

/// ostris/caption_grounding_2B on MLX: a Qwen3.5-2B VLM fine-tune, so it runs on the same port as the
/// 9B encoder — `Qwen35Encoder` (geometry from the header), `QwenVisionTower` (sizes from the header),
/// the captioner's multimodal prefill + M-RoPE, and `Qwen35Generator` with the tied embedding as
/// `lm_head`. Greedy (the model's `do_sample: false`) until `<|im_end|>`; `CaptionGrounding` parses.
/// ~5 GB bf16, loaded on first use and kept until `release()`.
public final class MossGrounder: @unchecked Sendable {
    public let weights: URL
    public let dtype: DType
    private var tokenizer: MossTokenizer?
    private var generator: Qwen35Generator?
    private var tower: QwenVisionTower?

    /// - Parameter weights: `ostris_caption_grounding_2B.safetensors`; its folder holds the tokenizer.
    public init(weights: URL, dtype: DType = .bfloat16) {
        self.weights = weights
        self.dtype = dtype
    }

    public var isLoaded: Bool { generator != nil }

    public func release() {
        generator = nil
        tower = nil
        MLX.GPU.clearCache()
    }

    func load() async throws -> (MossTokenizer, Qwen35Generator, QwenVisionTower) {
        if tokenizer == nil { tokenizer = try await MossTokenizer.load(folder: weights.deletingLastPathComponent()) }
        if generator == nil {
            let encoder = try Qwen35Encoder.load(url: weights, dtype: dtype)
            generator = Qwen35Generator(encoder: encoder, lmHead: encoder.embeddingTable)  // tie_word_embeddings
        }
        if tower == nil { tower = try QwenVisionTower.load(url: weights, config: try .fromHeader(url: weights), dtype: dtype) }
        return (tokenizer!, generator!, tower!)
    }

    public func ground(_ request: GroundingRequest, progress: ProgressHandler? = nil) async throws -> GroundingResult {
        guard FileManager.default.fileExists(atPath: request.image.path) else { throw EngineError.inputNotFound(request.image) }
        progress?(GenerationProgress(step: 0, totalSteps: 0, message: "loading the grounding model"))
        let (tok, gen, tower) = try await load()
        let stops = Set(CaptionGrounding.stopTokens.compactMap { tok.id(of: $0) })
        guard let pad = tok.id(of: CaptionGrounding.imagePad), !stops.isEmpty else {
            throw EngineError.backendFailure("grounding tokenizer lacks \(CaptionGrounding.imagePad) / <|im_end|>")
        }
        progress?(GenerationProgress(step: 0, totalSteps: 0, message: "finding regions"))
        let image = try RGB8.load(url: request.image)
        let (patches, grid) = QwenVisionPreprocess.preprocess(image, maxPixels: request.maxPixels)
        let imageTokens = tower(patches.asType(dtype), gridTHW: [(grid.t, grid.h, grid.w)])
        eval(imageTokens)
        let ids = tok.ids(CaptionGrounding.chat(imageTokens: grid.tokens, caption: request.caption))
        let (embeddings, positions) = try MossCaptioner.prefill(
            ids: ids, imagePad: pad, imageTokens: imageTokens, grid: grid, encoder: gen.encoder)
        var sampling = Qwen35Generator.Sampling.greedy
        sampling.maxTokens = 2048
        let out = try gen.generate(embeddings: embeddings, positions: positions, stop: stops, sampling: sampling) { _ in
            try Task.checkCancellation()
        }
        let answer = tok.decode(out)
        return GroundingResult(
            width: image.width, height: image.height, caption: request.caption,
            phrases: CaptionGrounding.parse(answer, caption: request.caption), answer: answer)
    }
}

/// `moss-mlx grounding-parity <models> <fixtureDir>` — the grounder against
/// `Scripts/grounding_ref.py`: preprocessing, the 2B vision tower, the prompt ids, first-step logits and
/// greedy tokens (cached prefill + one-token steps vs the reference's full recompute). F32 must match;
/// bf16 (shipping) is reported, with its parsed boxes.
public enum GroundingParity {
    public static func run(models: URL, fixtures: URL) async throws -> (lines: [String], passed: Bool) {
        let fx = try MLX.loadArrays(url: fixtures.appendingPathComponent("grounding.safetensors"))
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: fixtures.appendingPathComponent("grounding.json"))) as! [String: Any]
        guard let weights = MossModelLayout.find(.groundingModel, in: models) else {
            throw EngineError.inputNotFound(models.appendingPathComponent(MossModelLayout.Component.groundingModel.candidates[0]))
        }
        let caption = meta["caption"] as! String
        let imageURL = URL(fileURLWithPath: meta["image"] as! String, relativeTo: models.deletingLastPathComponent())  // repo-relative
        var lines: [String] = []
        var passed = true
        func gate(_ ok: Bool, _ line: String) {
            passed = passed && ok
            lines.append("\(ok ? "✓" : "✘") \(line)")
        }

        let (patches, grid) = try QwenVisionPreprocess.preprocess(url: imageURL, maxPixels: meta["max_pixels"] as! Int)
        let ps = EncoderParity.stats(patches[.newAxis], fx["patches"]![.newAxis])
        gate([grid.t, grid.h, grid.w] == (meta["grid"] as! [Int]) && ps.maxAbs < 1e-5,
            String(format: "preprocess: grid %d×%d, patches max|Δ| %.2g", grid.h, grid.w, ps.maxAbs))
        let config = try QwenVisionConfig.fromHeader(url: weights)
        lines.append("  vision config: depth \(config.depth), hidden \(config.hidden), mlp \(config.intermediate), out \(config.outHidden)")

        let promptIDs = fx["prompt_ids"]!.asArray(Int32.self).map(Int.init)
        let want = fx["generated_ids"]!.asArray(Int32.self).map(Int.init)
        lines.append("  reference: \((meta["text"] as? String ?? "").debugDescription)")
        for dtype in [DType.float32, .bfloat16] {
            let tag = dtype == .float32 ? "f32" : "bf16"
            let grounder = MossGrounder(weights: weights, dtype: dtype)
            let (tok, gen, tower) = try await grounder.load()
            if dtype == .float32 {
                let ids = tok.ids(CaptionGrounding.chat(imageTokens: grid.tokens, caption: caption))
                gate(ids == promptIDs, "prompt: \(ids.count) ids (\(grid.tokens) image tokens + numbered caption)")
            }
            var last: MLXArray?
            let tokens = tower(fx["patches"]!.asType(dtype), gridTHW: [(grid.t, grid.h, grid.w)]) { last = $0 }
            eval(tokens)
            let ls = EncoderParity.stats(last!.asType(.float32)[.newAxis], fx["vision_last"]![.newAxis])
            let ts = EncoderParity.stats(tokens.asType(.float32)[.newAxis], fx["image_tokens"]![.newAxis])
            let vline = String(format: "[%@] vision: last block rel-err %.3g, image tokens rel-err %.3g", tag, ls.rel, ts.rel)
            if dtype == .float32 { gate(ts.rel < 1e-3, vline) } else { lines.append("· " + vline) }

            let pad = tok.id(of: CaptionGrounding.imagePad)!
            // The reference's image tokens, so the decode check isolates the language model.
            let (embeddings, positions) = try MossCaptioner.prefill(
                ids: promptIDs, imagePad: pad, imageTokens: fx["image_tokens"]!, grid: grid, encoder: gen.encoder)
            let first = gen.logits(gen.encoder.forward(embeddings: embeddings, positions: positions, cache: nil))
            let fs = EncoderParity.stats(first[.newAxis], fx["first_logits"]![.newAxis])
            var sampling = Qwen35Generator.Sampling.greedy
            sampling.maxTokens = want.count
            let start = Date()
            let got = try gen.generate(embeddings: embeddings, positions: positions, stop: [], sampling: sampling)
            let matched = zip(got, want).prefix { $0 == $1 }.count
            let line = String(format: "[%@] first-step logits rel-err %.3g; greedy tokens %d/%d match (%.1fs)",
                tag, fs.rel, matched, want.count, Date().timeIntervalSince(start))
            if dtype == .float32 { gate(matched == want.count && fs.rel < 1e-3, line) } else { lines.append("· " + line) }

            // End to end on the shipping path (own preprocessing + tower), parsed.
            let result = try await grounder.ground(GroundingRequest(image: imageURL, caption: caption))
            lines.append("  [\(tag)] answer \(result.answer.debugDescription)")
            for p in result.phrases {
                lines.append("    \(p.text.debugDescription): " + p.boxes.map { "\($0.pixelRect(width: result.width, height: result.height))" }.joined(separator: " "))
            }
            if dtype == .bfloat16 { lines.append("· [bf16] same answer as the reference: \(result.answer == (meta["text"] as? String))") }
            grounder.release()
        }
        return (lines, passed)
    }
}
