import Foundation

/// CPU-side tables for the WeVisOne mask decoder (MLX port in `MossForgeMLX/Vision/WeVisOneDecoder.swift`).
/// Semantics transcribed from github.com/Tencent/WeVisOne-VL `wevisone_vl/mask_decoder.py` /
/// `feature_bridge.py` and torch's resize kernels; nothing copied. Matrices are row-major `[to, from]`, so a
/// separable resize is `Rh · X · Rwᵀ`.
public enum WeVisOneMath {
    /// `F.interpolate(mode="bilinear", align_corners=False, antialias=False)` along one axis.
    public static func bilinear(from n: Int, to m: Int) -> [Float] {
        var out = [Float](repeating: 0, count: m * n)
        let scale = Double(n) / Double(m)
        for i in 0..<m {
            let src = max(0, (Double(i) + 0.5) * scale - 0.5)
            let i0 = min(Int(src), n - 1)
            let i1 = i0 < n - 1 ? i0 + 1 : i0
            let l1 = Float(src - Double(i0))
            out[i * n + i0] += 1 - l1
            out[i * n + i1] += l1
        }
        return out
    }

    /// `adaptive_avg_pool2d` along one axis: bin i averages `[⌊i·n/m⌋, ⌈(i+1)·n/m⌉)`.
    public static func adaptiveAverage(from n: Int, to m: Int) -> [Float] {
        var out = [Float](repeating: 0, count: m * n)
        for i in 0..<m {
            let start = (i * n) / m
            let end = ((i + 1) * n + m - 1) / m
            for j in start..<end { out[i * n + j] = 1 / Float(end - start) }
        }
        return out
    }

    /// For each row-major cell `(r, c)` of an `height × width` patch grid, the index of its token in Qwen's
    /// merge-block order `(r/m, c/m, r%m, c%m)` (`premerge_tokens_to_2d`).
    public static func rowMajorFromMergeBlocks(height: Int, width: Int, merge: Int = 2) -> [Int] {
        var out: [Int] = []
        out.reserveCapacity(height * width)
        let blocksPerRow = width / merge
        for r in 0..<height {
            for c in 0..<width {
                out.append(((r / merge) * blocksPerRow + c / merge) * merge * merge + (r % merge) * merge + c % merge)
            }
        }
        return out
    }

    /// `_group_norm`: at most `limit` groups, reduced until they divide `channels`.
    public static func groupNormGroups(channels: Int, limit: Int = 32) -> Int {
        var g = min(limit, channels)
        while channels % g != 0 { g -= 1 }
        return g
    }

    /// `BoxFourierEncoder`'s input for one xyxy box in [0, 1]: x1, y1, 0.2·log w + 0.5, 0.2·log h + 0.5, each
    /// as 32 sines then 32 cosines of `2π·v·2ᵏ` → 256 values. The phase is formed in F32 like torch; the sine
    /// is then evaluated accurately in Double (phases reach ~1e10, where a fast GPU sine is wrong).
    public static func boxFourier(_ box: [Float]) -> [Float] {
        let (x1, y1, x2, y2) = (box[0], box[1], box[2], box[3])
        let ew = 0.2 * logf(max(x2 - x1, 1e-6)) + 0.5
        let eh = 0.2 * logf(max(y2 - y1, 1e-6)) + 0.5
        let twoPi = Float(2 * Double.pi)
        var out: [Float] = []
        out.reserveCapacity(256)
        for v in [x1, y1, ew, eh] {
            let base = twoPi * v
            let phases = (0..<32).map { Double(base * Float(1 << $0)) }
            out += phases.map { Float(sin($0)) }
            out += phases.map { Float(cos($0)) }
        }
        return out
    }

    /// `PositionEmbeddingSine2D` (normalised, +½ offset, 2π scale): `[height·width, dim]` row-major, each row
    /// `[y-half | x-half]` with sin/cos interleaved over `10000^(2⌊i/2⌋/(dim/2))`.
    public static func sinePositions(height: Int, width: Int, dim: Int, temperature: Double = 10_000) -> [Float] {
        let n = dim / 2
        let dimT = (0..<n).map { Float(pow(temperature, 2 * Double($0 / 2) / Double(n))) }
        func half(_ v: Float) -> [Float] {
            (0..<n).map { i in
                let a = Double(v / dimT[i])
                return Float(i % 2 == 0 ? sin(a) : cos(a))
            }
        }
        let twoPi = Float(2 * Double.pi)
        var out: [Float] = []
        out.reserveCapacity(height * width * dim)
        for r in 0..<height {
            let y = (Float(r) + 0.5) / Float(height) * twoPi
            let hy = half(y)
            for c in 0..<width {
                out += hy
                out += half((Float(c) + 0.5) / Float(width) * twoPi)
            }
        }
        return out
    }
}
