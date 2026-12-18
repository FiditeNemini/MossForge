import CoreGraphics
import Foundation
import ImageIO
import MossForgeCore
import Testing
import UniformTypeIdentifiers

@testable import MossForgeEngine

/// Control maps through the engine: photo → Canny map PNG at the preprocessor's working size. Canny
/// needs no weights, so `MossEngine` builds it itself on any backend (the stub included).
@Suite struct ControlMapEngineTests {
    /// A half-black, half-grey image: one vertical edge down the middle.
    static func stepPNG(width: Int, height: Int) throws -> URL {
        let ctx = CGContext(
            data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)!
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
        ctx.setFillColor(CGColor(red: 0.8, green: 0.8, blue: 0.8, alpha: 1))
        ctx.fill(CGRect(x: width / 2, y: 0, width: width - width / 2, height: height))
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("step-\(UUID().uuidString).png")
        let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil)!
        CGImageDestinationAddImage(dest, ctx.makeImage()!, nil)
        #expect(CGImageDestinationFinalize(dest))
        return url
    }

    @Test func cannyMapHasTheWorkingSizeAndOneEdge() async throws {
        let source = try Self.stepPNG(width: 64, height: 32)
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("canny-\(UUID().uuidString).png")
        let result = try await MossEngine().controlMap(
            ControlMapRequest(image: source, kind: .canny, output: output, resolution: 64))
        #expect(result.url == output)
        #expect((result.width, result.height) == (128, 64))
        let (rgb, w, h) = try ControlMapper.loadRGB(output)
        #expect((w, h) == (128, 64))
        // Each row: exactly one white pixel, at the step (column 63 or 64), nothing else.
        for y in [1, 32, 62] {
            let white = (0..<w).filter { rgb[(y * w + $0) * 3] == 255 }
            #expect(white.count == 1 && (white.first == 63 || white.first == 64), "row \(y): \(white)")
        }
    }

    /// Depth / normal need the Core ML model; without a models folder that has it, a clear error.
    @Test func depthWithoutItsModelIsRefused() async throws {
        let source = try Self.stepPNG(width: 32, height: 32)
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("depth-\(UUID().uuidString).png")
        let empty = FileManager.default.temporaryDirectory.appendingPathComponent("no-models-\(UUID().uuidString)")
        for kind in [MossControlKind.depth, .normal] {
            await #expect(throws: EngineError.self) {
                _ = try await MossEngine().controlMap(ControlMapRequest(image: source, kind: kind, output: output, models: empty))
            }
        }
    }

    /// Lineart and scribble run MLX nets: the stub backend doesn't have them.
    @Test func backendKindsNeedTheBackend() async throws {
        let source = try Self.stepPNG(width: 32, height: 32)
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("lineart-\(UUID().uuidString).png")
        await #expect(throws: EngineError.self) {
            _ = try await MossEngine().controlMap(ControlMapRequest(image: source, kind: .lineart, output: output))
        }
    }

    /// Apple Vision finds nobody in a flat step image: say so rather than return a black map.
    @Test func poseWithNobodyIsAnError() async throws {
        let source = try Self.stepPNG(width: 128, height: 128)
        let output = FileManager.default.temporaryDirectory.appendingPathComponent("pose-\(UUID().uuidString).png")
        await #expect(throws: EngineError.self) {
            _ = try await MossEngine().controlMap(ControlMapRequest(image: source, kind: .pose, output: output, resolution: 128))
        }
    }
}
