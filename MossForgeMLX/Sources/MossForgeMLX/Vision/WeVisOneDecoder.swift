import Foundation
import MLX
import MLXFast
import MLXNN
import MossForgeEngine

/// WeVisOne-VL's 9.6M-parameter mask decoder on MLX — an independent transcription (semantics from
/// github.com/Tencent/WeVisOne-VL `wevisone_vl/mask_decoder.py` + `msda.py` @ 80ecbdd, read-only; checked against
/// `Scripts/segment_ref.py`). Runs in F32 like the original. Activations are NHWC; conv weights are converted
/// from torch's OIHW at load. Torch's `grid_sample` (MSDA) is a 4-corner bilinear gather; resizes and adaptive
/// pooling are separable matmuls with `WeVisOneMath` tables; the box Fourier code and sine positions are CPU
/// tables (accurate sines).
///
/// Weights: `mask_decoder.safetensors` (the `.pt` sidecar's `state_dict`, written by `Scripts/segment_ref.py`).
public final class WeVisOneDecoder {
    let w: [String: MLXArray]
    let hidden = 192, heads = 8, levels = 4, points = 4

    public init(weights: [String: MLXArray]) {
        var out: [String: MLXArray] = [:]
        for (k, v) in weights {
            let f = v.asType(.float32)
            if k.hasSuffix("up_s4_to_s2.weight") || k.hasSuffix("up_s2_to_s1.weight") {
                out[k] = f.transposed(1, 2, 3, 0)  // ConvTranspose [in, out, kh, kw] → [out, kh, kw, in]
            } else if f.ndim == 4 {
                out[k] = f.transposed(0, 2, 3, 1)  // Conv [out, in, kh, kw] → [out, kh, kw, in]
            } else {
                out[k] = f
            }
        }
        w = out
    }

    public static func load(url: URL) throws -> WeVisOneDecoder {
        WeVisOneDecoder(weights: try MLX.loadArrays(url: url))
    }

    // MARK: ops

    func lin(_ x: MLXArray, _ p: String) -> MLXArray { matmul(x, w[p + ".weight"]!.T) + w[p + ".bias"]! }
    func ln(_ x: MLXArray, _ p: String) -> MLXArray {
        MLXFast.layerNorm(x, weight: w[p + ".weight"]!, bias: w[p + ".bias"]!, eps: 1e-5)
    }
    func gn(_ x: MLXArray, _ p: String) -> MLXArray {
        let (n, h, wd, c) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        let g = WeVisOneMath.groupNormGroups(channels: c)
        let y = x.reshaped(n, h * wd, g, c / g)
        let mean = y.mean(axes: [1, 3], keepDims: true)
        let v = ((y - mean) * (y - mean)).mean(axes: [1, 3], keepDims: true)
        return ((y - mean) * rsqrt(v + 1e-5)).reshaped(n, h, wd, c) * w[p + ".weight"]! + w[p + ".bias"]!
    }
    func conv(_ x: MLXArray, _ p: String, padding: Int = 0, stride: Int = 1, groups: Int = 1, bias: Bool = false) -> MLXArray {
        let y = conv2d(x, w[p + ".weight"]!, stride: .init(stride), padding: .init(padding), groups: groups)
        return bias ? y + w[p + ".bias"]! : y
    }
    func upConv(_ x: MLXArray, _ p: String) -> MLXArray {  // ConvTranspose2d k4 s2 p1, no bias
        convTransposed2d(x, w[p + ".weight"]!, stride: .init(2), padding: .init(1))
    }
    static func pixelShuffle(_ x: MLXArray) -> MLXArray {
        let (n, h, wd, c4) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3))
        return x.reshaped(n, h, wd, c4 / 4, 2, 2).transposed(0, 1, 4, 2, 5, 3).reshaped(n, 2 * h, 2 * wd, c4 / 4)
    }
    /// Separable resize of NHWC `x` with `[to, from]` row / column tables.
    static func resize(_ x: MLXArray, rows: [Float], cols: [Float], to size: (Int, Int)) -> MLXArray {
        let (h, wd) = (x.dim(1), x.dim(2))
        let rh = MLXArray(rows, [size.0, h]), rw = MLXArray(cols, [size.1, wd])
        let t = matmul(matmul(rh, x.transposed(0, 3, 1, 2)), rw.T)  // [n, c, H, W]
        return t.transposed(0, 2, 3, 1)
    }
    static func bilinear(_ x: MLXArray, _ size: (Int, Int)) -> MLXArray {
        if x.dim(1) == size.0 && x.dim(2) == size.1 { return x }
        return resize(x, rows: WeVisOneMath.bilinear(from: x.dim(1), to: size.0),
            cols: WeVisOneMath.bilinear(from: x.dim(2), to: size.1), to: size)
    }

    // MARK: forward

    /// - Parameters:
    ///   - image: `[1, S, S, 3]` RGB in [0, 1] (the 1024² canvas).
    ///   - maps: the 4 pre-merge ViT levels `[1, gh, gw, 1024]` (row-major).
    ///   - tSeg: `<OBJ>` hidden states `[n, 2560]`; `boxes`: xyxy in [0, 1], one per query.
    ///   - stages: receives intermediate tensors for the parity harness.
    /// - Returns: S/1 mask logits `[n, S, S]`.
    public func callAsFunction(image: MLXArray, maps: [MLXArray], tSeg: MLXArray, boxes: [[Float]],
        stages: ((String, MLXArray) -> Void)? = nil) -> MLXArray
    {
        let (gh, gw) = (maps[0].dim(1), maps[0].dim(2))
        let hw = gh * gw
        let n = boxes.count
        // SameScaleMSDAEncoder
        let proj = maps.enumerated().map { i, m in gn(conv(m.asType(.float32), "visual_encoder.input_proj.\(i).0"), "visual_encoder.input_proj.\(i).1") }
        var src = concatenated(proj.map { $0.reshaped(1, hw, hidden) }, axis: 1)
        let sine = MLXArray(WeVisOneMath.sinePositions(height: gh, width: gw, dim: hidden), [hw, hidden])
        let levelEmbed = w["visual_encoder.level_embed"]!
        let pos = concatenated((0..<levels).map { sine + levelEmbed[$0] }, axis: 0)[.newAxis]
        for li in 0..<3 {
            let p = "visual_encoder.encoder.layers.\(li)"
            let sum = src + pos
            let mixed = (0..<levels).map { lv -> MLXArray in
                let f = sum[0..., (lv * hw)..<((lv + 1) * hw)].reshaped(1, gh, gw, hidden)
                return conv(gelu(conv(f, p + ".depthwise", padding: 1, groups: hidden)), p + ".pointwise").reshaped(1, hw, hidden)
            }
            src = ln(src + concatenated(mixed, axis: 1), p + ".norm1")
            src = ln(src + lin(gelu(lin(src, p + ".linear1")), p + ".linear2"), p + ".norm2")
        }
        let memory = src
        let encoded = (0..<levels).map { memory[0..., ($0 * hw)..<(($0 + 1) * hw)].reshaped(1, gh, gw, hidden) }
        stages?("memory", memory[0])

        // MaskQueryBuilder
        let content = ln(lin(tSeg.asType(.float32), "query_builder.content_proj"), "query_builder.content_norm")
        let fourier = MLXArray(boxes.flatMap(WeVisOneMath.boxFourier), [n, 256])
        let position = ln(lin(gelu(lin(fourier, "query_builder.box_position.mlp.0")), "query_builder.box_position.mlp.2"),
            "query_builder.position_norm")
        stages?("content", content)
        stages?("query_position", position)

        // DINOMaskDecoder: self-attention, box-guided deformable cross-attention, FFN
        let refs: [[Float]] = boxes.map { b in
            let c = b.map { min(1, max(0, $0)) }
            return [(c[0] + c[2]) / 2, (c[1] + c[3]) / 2, max(c[2] - c[0], 1e-4), max(c[3] - c[1], 1e-4)]
        }
        let refArray = MLXArray(refs.flatMap { $0 }, [n, 4])
        var target = content
        for li in 0..<6 {
            let p = "transformer.layers.\(li)"
            target = ln(target + selfAttention(target, position, p + ".self_attn"), p + ".norm1")
            target = ln(target + msda(target + position, refs: refArray, memory: memory[0], gh: gh, gw: gw, p + ".cross_attn"), p + ".norm2")
            target = ln(target + lin(gelu(lin(target, p + ".linear1")), p + ".linear2"), p + ".norm3")
        }
        let queries = target
        stages?("queries", queries)

        // AdditivePixelFusion
        var fused = conv(encoded[3], "pixel_fusion.fpn.lateral.3")
        for (oi, lv) in [2, 1, 0].enumerated() {
            fused = fused + conv(encoded[lv], "pixel_fusion.fpn.lateral.\(lv)")
            fused = gelu(gn(conv(fused, "pixel_fusion.fpn.output.\(oi).0", padding: 1), "pixel_fusion.fpn.output.\(oi).1"))
        }
        func shuffleStage(_ x: MLXArray, _ p: String) -> MLXArray { gelu(Self.pixelShuffle(conv(x, p + ".conv", padding: 1, bias: true))) }
        var fpn = shuffleStage(shuffleStage(fused, "pixel_fusion.upsample.0"), "pixel_fusion.upsample.1")
        var cnn = gelu(gn(conv(image, "pixel_fusion.cnn.net.0", padding: 1, stride: 2), "pixel_fusion.cnn.net.1"))
        cnn = gelu(gn(conv(cnn, "pixel_fusion.cnn.net.3", padding: 1), "pixel_fusion.cnn.net.4"))
        let (th, tw) = (cnn.dim(1) / 2, cnn.dim(2) / 2)
        let (sh, sw) = (fpn.dim(1), fpn.dim(2))
        let (ph, pw) = (min(sh, th), min(sw, tw))
        if (ph, pw) != (sh, sw) {
            fpn = Self.resize(fpn, rows: WeVisOneMath.adaptiveAverage(from: sh, to: ph),
                cols: WeVisOneMath.adaptiveAverage(from: sw, to: pw), to: (ph, pw))
        }
        fpn = Self.bilinear(fpn, (th, tw))
        var f = conv(fpn, "pixel_fusion.fpn_proj")
        f = conv(gelu(gn(f, "pixel_fusion.smooth.0")), "pixel_fusion.smooth.2", padding: 1)
        f = Self.bilinear(f, (2 * th, 2 * tw)) + Self.pixelShuffle(conv(f, "pixel_fusion.s2_upsample.conv", padding: 1, bias: true))
        let pixel = f + conv(cnn, "pixel_fusion.cnn_proj")  // [1, S/2, S/2, 64]
        stages?("pixel_feature", pixel[0].transposed(2, 0, 1))

        // DynamicMaskPredictor
        let params = lin(gelu(lin(queries, "mask_predictor.kernel.0")), "mask_predictor.kernel.2")  // [n, 65]
        let mdim = pixel.dim(3)
        let (s2h, s2w) = (pixel.dim(1), pixel.dim(2))
        let coarse = (matmul(pixel.reshaped(s2h * s2w, mdim), params[0..., ..<mdim].T).T
            + params[0..., mdim...]).reshaped(n, s2h, s2w, 1)
        stages?("coarse", coarse.squeezed(axis: 3))

        // FullCanvasAlphaCascadeHead
        let r = "highres_refine."
        func project(_ x: MLXArray, _ p: String) -> MLXArray { gelu(gn(conv(x, p + ".0", padding: 1), p + ".1")) }
        func residual(_ x: MLXArray, _ p: String) -> MLXArray {
            var x = x
            for b in 0..<2 {
                let q = "\(p).\(b).net"
                var y = conv(gelu(gn(x, q + ".0")), q + ".2", padding: 1)
                y = conv(gelu(gn(y, q + ".3")), q + ".5", padding: 1)
                x = x + y
            }
            return x
        }
        func condition(_ x: MLXArray, _ p: String) -> MLXArray {
            let sb = lin(queries, p)
            let c = sb.dim(1) / 2
            let scale = tanh(sb[0..., ..<c]).reshaped(n, 1, 1, c), bias = sb[0..., c...].reshaped(n, 1, 1, c)
            return x * (1 + 0.1 * scale) + 0.1 * bias
        }
        func expand(_ x: MLXArray) -> MLXArray { broadcast(x, to: [n, x.dim(1), x.dim(2), x.dim(3)]) }
        let s2 = (s2h, s2w), s1 = (image.dim(1), image.dim(2)), s4 = (s2h / 2, s2w / 2)
        let sem2 = project(pixel, r + "semantic")
        let coarse4 = Self.bilinear(coarse, s4)
        var f4 = conv(concatenated([expand(Self.bilinear(sem2, s4)), expand(project(Self.bilinear(image, s4), r + "rgb_s4")),
            project(coarse4, r + "coarse_s4")], axis: 3), r + "fuse_s4")
        f4 = residual(condition(f4, r + "query_s4"), r + "blocks_s4")
        let logits4 = coarse4 + conv(f4, r + "output_s4", bias: true)
        let prev2 = Self.bilinear(logits4, s2)
        var f2 = conv(concatenated([upConv(f4, r + "up_s4_to_s2"), expand(sem2), expand(project(Self.bilinear(image, s2), r + "rgb_s2")),
            project(coarse, r + "coarse_s2"), project(sigmoid(prev2), r + "previous_s2")], axis: 3), r + "fuse_s2")
        f2 = residual(condition(f2, r + "query_s2"), r + "blocks_s2")
        let logits2 = coarse + conv(f2, r + "output_s2", bias: true)
        stages?("logits_s2", logits2.squeezed(axis: 3))
        let prev1 = Self.bilinear(logits2, s1)
        var f1 = conv(concatenated([upConv(f2, r + "up_s2_to_s1"), expand(Self.bilinear(sem2, s1)), expand(project(image, r + "rgb_s1")),
            project(sigmoid(prev1), r + "previous_s1")], axis: 3), r + "fuse_s1")
        f1 = residual(condition(f1, r + "query_s1"), r + "blocks_s1")
        let logits1 = (prev1 + conv(f1, r + "output_s1", bias: true)).squeezed(axis: 3)
        stages?("logits_s1", logits1)
        return logits1
    }

    /// `nn.MultiheadAttention(q = k = x + pos, v = x)` over the n queries.
    func selfAttention(_ x: MLXArray, _ pos: MLXArray, _ p: String) -> MLXArray {
        let n = x.dim(0), d = hidden, hd = d / heads
        let wIn = w[p + ".in_proj_weight"]!, bIn = w[p + ".in_proj_bias"]!
        func proj(_ t: MLXArray, _ i: Int) -> MLXArray {
            (matmul(t, wIn[(i * d)..<((i + 1) * d)].T) + bIn[(i * d)..<((i + 1) * d)]).reshaped(n, heads, hd).transposed(1, 0, 2)
        }
        let qk = x + pos
        let (q, k, v) = (proj(qk, 0), proj(qk, 1), proj(x, 2))
        let a = softmax(matmul(q, k.transposed(0, 2, 1)) / Float(hd).squareRoot(), axis: -1)
        return lin(matmul(a, v).transposed(1, 0, 2).reshaped(n, d), p + ".out_proj")
    }

    /// Box-guided multi-scale deformable attention: each query samples `points` locations per head and level
    /// around its box (`ref + offset / points · wh / 2`), bilinear with zero padding (`grid_sample`,
    /// align_corners False), weighted by a softmax over levels × points. All levels share the `gh × gw` grid.
    func msda(_ query: MLXArray, refs: MLXArray, memory: MLXArray, gh: Int, gw: Int, _ p: String) -> MLXArray {
        let n = query.dim(0), d = hidden, hd = d / heads, hw = gh * gw
        let value = lin(memory, p + ".value_proj").reshaped(levels * hw * heads, hd)  // row = (level, cell, head)
        let off = lin(query, p + ".sampling_offsets").reshaped(n, heads, levels, points, 2)
        let aw = softmax(lin(query, p + ".attention_weights").reshaped(n, heads, levels * points), axis: -1)
            .reshaped(n, heads, levels, points)
        let ref = refs.reshaped(n, 1, 1, 1, 4)
        let loc = ref[.ellipsis, ..<2] + off / Float(points) * ref[.ellipsis, 2...] * 0.5  // [n, H, L, P, 2]
        let px = loc[.ellipsis, 0] * Float(gw) - 0.5, py = loc[.ellipsis, 1] * Float(gh) - 0.5
        let x0 = floor(px), y0 = floor(py)
        let headIdx = MLXArray((0..<heads).map(Int32.init)).reshaped(1, heads, 1, 1)
        let levelIdx = MLXArray((0..<levels).map(Int32.init)).reshaped(1, 1, levels, 1)
        var out = MLXArray.zeros([n, heads, levels, points, hd])
        for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let xi = x0 + Float(dx), yi = y0 + Float(dy)
            let wx = dx == 1 ? px - x0 : 1 - (px - x0), wy = dy == 1 ? py - y0 : 1 - (py - y0)
            let valid = (xi .>= 0) .&& (xi .<= Float(gw - 1)) .&& (yi .>= 0) .&& (yi .<= Float(gh - 1))
            let cell = clip(yi, min: 0, max: Float(gh - 1)).asType(.int32) * Int32(gw) + clip(xi, min: 0, max: Float(gw - 1)).asType(.int32)
            let row = (levelIdx * Int32(hw) + cell) * Int32(heads) + headIdx  // [n, H, L, P]
            let sampled = value.take(row.flattened(), axis: 0).reshaped(n, heads, levels, points, hd)
            out = out + sampled * (wx * wy * valid.asType(.float32))[.ellipsis, .newAxis]
        }
        let summed = (out * aw[.ellipsis, .newAxis]).sum(axes: [2, 3])  // [n, H, hd]
        return lin(summed.reshaped(n, d), p + ".output_proj")
    }
}
