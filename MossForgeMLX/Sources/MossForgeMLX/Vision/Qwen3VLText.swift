// Qwen3-VL-4B text stack (attention / MLP / layer, DeepStack injection, interleaved M-RoPE cos/sin), after
// transformers' `qwen3_vl` (Apache-2.0), trimmed to the one forward WeVisOne-VL-4B's segmenter needs: image tokens spliced over `<|image_pad|>`, DeepStack added after the
// first three layers, and the **last layer's output before the final norm** (WeVisOne's `LastHiddenCapture`).
// No KV cache, no lm_head. Weights from `model.language_model.*` through `WeightLoader`. See NOTES.md.

import Foundation
import MLX
import MLXFast
import MLXNN
import MossForgeEngine

public struct Qwen3VLTextConfig: Sendable {
    public var hidden = 2560
    public var heads = 32
    public var kvHeads = 8
    public var headDim = 128
    public var intermediate = 9728
    public var layers = 36
    public var vocab = 152_680
    public var eps: Float = 1e-6
    public var theta: Float = 5_000_000
    public var mropeSection = [24, 20, 20]
    public init() {}
}

enum Qwen3VLRoPE {
    /// Interleaved 3-axis M-RoPE (`apply_interleaved_mrope`): band j uses axis H when j ≡ 1 (mod 3) and
    /// j < 3·section[1], axis W when j ≡ 2 and j < 3·section[2], else T. → cos, sin `[seq, headDim]`.
    static func cosSin(positionIDs: [[Int]], headDim: Int, theta: Float, section: [Int]) -> (MLXArray, MLXArray) {
        let half = headDim / 2
        let invFreq = MLXArray((0..<half).map { 1.0 / powf(theta, Float(2 * $0) / Float(headDim)) }, [1, half])
        var axisOf = [Int](repeating: 0, count: half)
        for (dim, offset) in [(1, 1), (2, 2)] {
            var j = offset
            while j < section[dim] * 3 && j < half {
                axisOf[j] = dim
                j += 3
            }
        }
        var ft = MLXArray.zeros([positionIDs[0].count, half])
        for axis in 0..<3 {
            let pos = MLXArray(positionIDs[axis].map(Float.init), [positionIDs[axis].count, 1])
            ft = ft + pos * invFreq * MLXArray(axisOf.map { $0 == axis ? Float(1) : 0 }, [1, half])
        }
        let emb = concatenated([ft, ft], axis: -1)
        return (cos(emb), sin(emb))
    }

    static func apply(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let half = x.dim(-1) / 2
        return x * cos + concatenated([-x[.ellipsis, half...], x[.ellipsis, ..<half]], axis: -1) * sin
    }
}

final class Qwen3VLAttention: Module {
    let heads, kvHeads, headDim: Int
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "o_proj") var oProj: Linear
    @ModuleInfo(key: "q_norm") var qNorm: RMSNorm
    @ModuleInfo(key: "k_norm") var kNorm: RMSNorm

    init(_ c: Qwen3VLTextConfig) {
        heads = c.heads; kvHeads = c.kvHeads; headDim = c.headDim
        _qProj.wrappedValue = Linear(c.hidden, heads * headDim, bias: false)
        _kProj.wrappedValue = Linear(c.hidden, kvHeads * headDim, bias: false)
        _vProj.wrappedValue = Linear(c.hidden, kvHeads * headDim, bias: false)
        _oProj.wrappedValue = Linear(heads * headDim, c.hidden, bias: false)
        _qNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.eps)
        _kNorm.wrappedValue = RMSNorm(dimensions: headDim, eps: c.eps)
    }

    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let (b, l) = (x.dim(0), x.dim(1))
        let q = Qwen3VLRoPE.apply(qNorm(qProj(x).reshaped(b, l, heads, headDim)).transposed(0, 2, 1, 3), cos: cos, sin: sin)
        let k = Qwen3VLRoPE.apply(kNorm(kProj(x).reshaped(b, l, kvHeads, headDim)).transposed(0, 2, 1, 3), cos: cos, sin: sin)
        let v = vProj(x).reshaped(b, l, kvHeads, headDim).transposed(0, 2, 1, 3)
        let o = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: 1 / Float(headDim).squareRoot(), mask: .causal)
        return oProj(o.transposed(0, 2, 1, 3).reshaped(b, l, heads * headDim))
    }
}

final class Qwen3VLMLP: Module {
    @ModuleInfo(key: "gate_proj") var gate: Linear
    @ModuleInfo(key: "up_proj") var up: Linear
    @ModuleInfo(key: "down_proj") var down: Linear
    init(_ c: Qwen3VLTextConfig) {
        _gate.wrappedValue = Linear(c.hidden, c.intermediate, bias: false)
        _up.wrappedValue = Linear(c.hidden, c.intermediate, bias: false)
        _down.wrappedValue = Linear(c.intermediate, c.hidden, bias: false)
    }
    func callAsFunction(_ x: MLXArray) -> MLXArray { down(silu(gate(x)) * up(x)) }
}

final class Qwen3VLLayer: Module {
    @ModuleInfo(key: "self_attn") var attn: Qwen3VLAttention
    @ModuleInfo var mlp: Qwen3VLMLP
    @ModuleInfo(key: "input_layernorm") var inputNorm: RMSNorm
    @ModuleInfo(key: "post_attention_layernorm") var postNorm: RMSNorm
    init(_ c: Qwen3VLTextConfig) {
        _attn.wrappedValue = Qwen3VLAttention(c)
        _mlp.wrappedValue = Qwen3VLMLP(c)
        _inputNorm.wrappedValue = RMSNorm(dimensions: c.hidden, eps: c.eps)
        _postNorm.wrappedValue = RMSNorm(dimensions: c.hidden, eps: c.eps)
    }
    func callAsFunction(_ x: MLXArray, cos: MLXArray, sin: MLXArray) -> MLXArray {
        let h = x + attn(inputNorm(x), cos: cos, sin: sin)
        return h + mlp(postNorm(h))
    }
}

/// The Qwen3-VL-4B language model (`model.language_model.*`), forward only.
public final class Qwen3VLText: Module {
    @ModuleInfo(key: "embed_tokens") var embedTokens: Embedding
    @ModuleInfo var layers: [Qwen3VLLayer]
    @ModuleInfo var norm: RMSNorm
    public let config: Qwen3VLTextConfig

    public init(config: Qwen3VLTextConfig = .init()) {
        self.config = config
        _embedTokens.wrappedValue = Embedding(embeddingCount: config.vocab, dimensions: config.hidden)
        _layers.wrappedValue = (0..<config.layers).map { _ in Qwen3VLLayer(config) }
        _norm.wrappedValue = RMSNorm(dimensions: config.hidden, eps: config.eps)
    }

    public static func load(url: URL, dtype: DType) throws -> Qwen3VLText {
        let weights = try WeightLoader.load(url: url, prefix: "model.language_model.", working: dtype).arrays
        let model = Qwen3VLText()
        try model.update(parameters: ModuleParameters.unflattened(weights), verify: .all)
        return model
    }

    /// `ids` with one image's `tokens` over its `<|image_pad|>` run (contiguous), DeepStack features added at
    /// those rows after layers 0…k−1 → the last layer's output `[seq, hidden]` before the final norm.
    public func lastHidden(ids: [Int], imagePad: Int, tokens: MLXArray, deepstack: [MLXArray], grid: QwenVisionGeometry.Grid) -> MLXArray {
        let n = tokens.dim(0)
        guard let start = ids.firstIndex(of: imagePad), ids[start..<min(ids.count, start + n)].allSatisfy({ $0 == imagePad }) else {
            preconditionFailure("image placeholder run mismatch")
        }
        let text = embedTokens(MLXArray(ids.map(Int32.init)))
        let dt = text.dtype
        var h = concatenated([text[..<start], tokens.asType(dt), text[(start + n)...]], axis: 0)[.newAxis]
        let positions = QwenMRoPEIndex.positions(ids: ids, imageTokenID: imagePad, grids: [grid]).ids
        let (c, s) = Qwen3VLRoPE.cosSin(positionIDs: positions, headDim: config.headDim, theta: config.theta, section: config.mropeSection)
        let (cos4, sin4) = (c.asType(dt)[.newAxis, .newAxis], s.asType(dt)[.newAxis, .newAxis])
        for (i, layer) in layers.enumerated() {
            h = layer(h, cos: cos4, sin: sin4)
            if i < deepstack.count {
                let x = h[0]
                h = concatenated([x[..<start], x[start..<(start + n)] + deepstack[i].asType(dt), x[(start + n)...]], axis: 0)[.newAxis]
            }
        }
        return h[0]
    }
}
