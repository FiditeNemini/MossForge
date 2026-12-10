import Foundation
import Testing

@testable import MossForgeEngine

/// The WeVisOne mask decoder's index math, computed on the CPU and handed to MLX as small tables: torch's
/// resize / pooling weights, the merge-block un-shuffle, the box Fourier code and DETR sine positions.
@Suite struct WeVisOneMathTests {
    static func row(_ m: [Float], _ r: Int, cols: Int) -> [Float] { Array(m[(r * cols)..<((r + 1) * cols)]) }

    /// `F.interpolate(mode="bilinear", align_corners=False)`: src = (dst + ½)·in/out − ½, clamped at 0.
    @Test func bilinearDoublingMatchesTorch() {
        let m = WeVisOneMath.bilinear(from: 2, to: 4)
        #expect(Self.row(m, 0, cols: 2) == [1, 0])
        #expect(Self.row(m, 1, cols: 2) == [0.75, 0.25])
        #expect(Self.row(m, 2, cols: 2) == [0.25, 0.75])
        #expect(Self.row(m, 3, cols: 2) == [0, 1])
    }

    @Test func bilinearShrinkAndIdentity() {
        let m = WeVisOneMath.bilinear(from: 4, to: 2)  // src 0.5 and 2.5
        #expect(Self.row(m, 0, cols: 4) == [0.5, 0.5, 0, 0])
        #expect(Self.row(m, 1, cols: 4) == [0, 0, 0.5, 0.5])
        #expect(WeVisOneMath.bilinear(from: 3, to: 3) == [1, 0, 0, 0, 1, 0, 0, 0, 1])
    }

    /// `adaptive_avg_pool2d`: bin i averages [⌊i·in/out⌋, ⌈(i+1)·in/out⌉).
    @Test func adaptiveAverageOverlapsBins() {
        let m = WeVisOneMath.adaptiveAverage(from: 5, to: 3)  // [0,2) [1,4) [3,5)
        #expect(Self.row(m, 0, cols: 5) == [0.5, 0.5, 0, 0, 0])
        #expect(Self.row(m, 1, cols: 5).map { ($0 * 3).rounded() } == [0, 1, 1, 1, 0])
        #expect(Self.row(m, 2, cols: 5) == [0, 0, 0, 0.5, 0.5])
    }

    /// Qwen orders patches (block-row, block-col, row-in-block, col-in-block); row-major (r, c) reads token
    /// (r/2)·(w/2)·4 + (c/2)·4 + (r%2)·2 + c%2.
    @Test func premergeOrderUndoesTheMergeShuffle() {
        #expect(WeVisOneMath.rowMajorFromMergeBlocks(height: 2, width: 4) == [0, 1, 4, 5, 2, 3, 6, 7])
        let p = WeVisOneMath.rowMajorFromMergeBlocks(height: 4, width: 4)
        #expect(p[2 * 4 + 1] == 9 && Set(p).count == 16)
    }

    /// `_group_norm`: at most 32 groups, reduced until they divide the channels.
    @Test func groupNormGroups() {
        #expect(WeVisOneMath.groupNormGroups(channels: 192) == 32)
        #expect(WeVisOneMath.groupNormGroups(channels: 48) == 24)
        #expect(WeVisOneMath.groupNormGroups(channels: 64) == 32)
    }

    /// x1, y1, 0.2·log w + 0.5, 0.2·log h + 0.5 → sin/cos at 2π·v·2ᵏ, k < 32 (phase rounded to F32 first,
    /// like torch, then an accurate sine — the GPU's fast sine is off at phases ~1e10).
    @Test func boxFourierLayout() {
        let f = WeVisOneMath.boxFourier([0.25, 0.5, 0.75, 1.0])
        #expect(f.count == 256)
        #expect(abs(f[0] - 1) < 1e-6 && abs(f[32] - 0) < 1e-6)  // sin(π/2), cos(π/2) for x1 = 0.25, k = 0
        #expect(abs(f[64] - 0) < 1e-6 && abs(f[96] + 1) < 1e-6)  // y1 = 0.5: sin π, cos π
        let ew = Float(0.2 * log(0.5) + 0.5)
        #expect(abs(f[128] - Float(sin(Double(Float(2 * Double.pi) * ew)))) < 1e-6)
    }

    /// DETR sine positions: [y-half | x-half], each interleaving sin/cos over 10000^(2⌊i/2⌋/n).
    @Test func sinePositionsLayout() {
        let p = WeVisOneMath.sinePositions(height: 2, width: 3, dim: 8)
        #expect(p.count == 6 * 8)
        let y0 = 0.5 / 2 * 2 * Double.pi, x1 = 1.5 / 3 * 2 * Double.pi
        let cell = Self.row(p, 1, cols: 8)  // (y 0, x 1)
        #expect(abs(cell[0] - Float(sin(y0))) < 1e-6 && abs(cell[1] - Float(cos(y0))) < 1e-6)
        #expect(abs(cell[2] - Float(sin(y0 / 100))) < 1e-6)
        #expect(abs(cell[4] - Float(sin(x1))) < 1e-6 && abs(cell[7] - Float(cos(x1 / 100))) < 1e-6)
    }
}
