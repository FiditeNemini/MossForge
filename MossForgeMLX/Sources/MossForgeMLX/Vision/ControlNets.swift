import Foundation
import MLX
import MLXNN
import MossForgeCore
import MossForgeEngine

// Control-map nets for lineart and scribble, ported from comfyui_controlnet_aux (Apache-2.0):
// `lineart.Generator` (informative-drawings, MIT; `sk_model2.pth` = coarse) and `hed.ControlNetHED_Apache2`.
// Weights are the .pth files converted to safetensors (docs/user/editing.md); layouts NHWC here.

/// PyTorch conv weight [out, in, kh, kw] → MLX [out, kh, kw, in].
private func convW(_ w: MLXArray) -> MLXArray { w.transposed(0, 2, 3, 1) }

/// Reflection padding (PyTorch `ReflectionPad2d`) on H and W of an NHWC array.
private func reflectPad(_ x: MLXArray, _ p: Int) -> MLXArray {
    let h = x.dim(1), w = x.dim(2)
    let top = (1...p).reversed().map { x[0..., $0 ..< $0 + 1] }
    let bottom = (1...p).map { x[0..., (h - 1 - $0) ..< (h - $0)] }
    let rows = concatenated(top + [x] + bottom, axis: 1)
    let left = (1...p).reversed().map { rows[0..., 0..., $0 ..< $0 + 1] }
    let right = (1...p).map { rows[0..., 0..., (w - 1 - $0) ..< (w - $0)] }
    return concatenated(left + [rows] + right, axis: 2)
}

/// `InstanceNorm2d` without affine parameters (eps 1e-5, biased variance).
private func instanceNorm(_ x: MLXArray) -> MLXArray {
    let mean = x.mean(axes: [1, 2], keepDims: true)
    let variance = ((x - mean) * (x - mean)).mean(axes: [1, 2], keepDims: true)
    return (x - mean) * rsqrt(variance + 1e-5)
}

/// informative-drawings generator: 7×7 stem, two stride-2 downs, three residual blocks, two
/// transposed-conv ups, 7×7 head, sigmoid. Input RGB in 0…1; output line darkness in 0…1.
struct LineartNet {
    let w: [String: MLXArray]

    init(url: URL) throws { w = try MLX.loadArrays(url: url).mapValues { $0.asType(.float32) } }

    private func conv(_ x: MLXArray, _ name: String, stride: Int = 1, padding: Int = 0) -> MLXArray {
        conv2d(x, convW(w["\(name).weight"]!), stride: IntOrPair(stride), padding: IntOrPair(padding)) + w["\(name).bias"]!
    }

    private func up(_ x: MLXArray, _ name: String) -> MLXArray {
        // PyTorch ConvTranspose2d weight [in, out, kh, kw] → MLX [out, kh, kw, in].
        convTransposed2d(x, w["\(name).weight"]!.transposed(1, 2, 3, 0), stride: 2, padding: 1, outputPadding: 1) + w["\(name).bias"]!
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        var h = relu(instanceNorm(conv(reflectPad(x, 3), "model0.1")))
        h = relu(instanceNorm(conv(h, "model1.0", stride: 2, padding: 1)))
        h = relu(instanceNorm(conv(h, "model1.3", stride: 2, padding: 1)))
        for i in 0..<3 {
            var r = relu(instanceNorm(conv(reflectPad(h, 1), "model2.\(i).conv_block.1")))
            r = instanceNorm(conv(reflectPad(r, 1), "model2.\(i).conv_block.5"))
            h = h + r
        }
        h = relu(instanceNorm(up(h, "model3.0")))
        h = relu(instanceNorm(up(h, "model3.3")))
        return sigmoid(conv(reflectPad(h, 3), "model4.1"))
    }
}

/// ControlNetHED_Apache2: five VGG-style blocks (2-2-3-3-3 convs, ReLU, 2×2 max-pool between blocks),
/// each with a 1×1 side projection. Input RGB in 0…255 minus the learned `norm`.
struct HEDNet {
    let w: [String: MLXArray]

    init(url: URL) throws { w = try MLX.loadArrays(url: url).mapValues { $0.asType(.float32) } }

    func callAsFunction(_ x: MLXArray) -> [MLXArray] {
        var h = x - w["norm"]!.transposed(0, 2, 3, 1)
        var sides: [MLXArray] = []
        for (b, convs) in [2, 2, 3, 3, 3].enumerated() {
            if b > 0 {
                let (n, hh, ww, c) = (h.dim(0), h.dim(1), h.dim(2), h.dim(3))
                h = h.reshaped([n, hh / 2, 2, ww / 2, 2, c]).max(axes: [2, 4])
            }
            for i in 0..<convs {
                let name = "block\(b + 1).convs.\(i)"
                h = relu(conv2d(h, convW(w["\(name).weight"]!), padding: 1) + w["\(name).bias"]!)
            }
            let p = "block\(b + 1).projection"
            sides.append(conv2d(h, convW(w["\(p).weight"]!)) + w["\(p).bias"]!)
        }
        return sides
    }
}

/// Lineart (coarse) and scribble (HED, safe) maps as comfyui_controlnet_aux makes them: the photo at the
/// working size, edge-padded to a multiple of 64 for the net, the pad cropped off the result.
public enum ControlNets {
    public static func make(_ request: ControlMapRequest) throws -> ControlMapResult {
        let model = try ControlMapIO.modelURL(request)
        let (rgb, w, h) = try ControlMapIO.workingRGB(request)
        let (padded, pw, ph) = ControlMapMath.padEdge(rgb: rgb, width: w, height: h, multiple: 64)
        let x = MLXArray(padded.map { Float($0) }, [1, ph, pw, 3])
        let values: [Float]
        switch request.kind {
        case .lineart:
            // Lines come out dark on white; the map is white lines on black.
            let line = try LineartNet(url: model)
            let y = line(x / 255).reshaped([ph * pw])
            values = ControlMapMath.crop(y.asArray(Float.self), width: pw, toWidth: w, height: h).map { 255 - min(max($0 * 255, 0), 255).rounded(.down) }
        case .scribble:
            // Mean of the five side outputs (each resized up), sigmoid, safe step.
            let sides = try HEDNet(url: model)(x)
            var sum = [Float](repeating: 0, count: pw * ph)
            for s in sides {
                let up = ControlMapMath.resize(s.reshaped([s.dim(1) * s.dim(2)]).asArray(Float.self),
                                               width: s.dim(2), height: s.dim(1), toWidth: pw, toHeight: ph)
                for i in 0..<sum.count { sum[i] += up[i] }
            }
            let edge = sum.map { ControlMapMath.safeStep(1 / (1 + exp(-$0 / Float(sides.count)))) }
            values = ControlMapMath.crop(edge, width: pw, toWidth: w, height: h).map { min(max($0 * 255, 0), 255) }
        default:
            throw EngineError.invalidRequest("\(request.kind.displayName) maps are built by the engine, not the MLX backend")
        }
        return try ControlMapIO.writeGray(values.map { UInt8($0) }, width: w, height: h, request: request)
    }
}
