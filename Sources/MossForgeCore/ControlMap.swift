import Foundation

/// The kinds of ControlNet-style LoRA for MOSS-Image (thedeoxen's "MOSS-Image Control" collection,
/// Apache-2.0): ai-toolkit edit LoRAs (kv_cache on) that take one control map as Picture 1 and
/// follow its structure while the prompt sets everything else. Trained on SFT at strength 1.0,
/// 30 steps, CFG 4. See docs/dev/architecture.md (control maps).
public enum MossControlKind: String, CaseIterable, Sendable, Codable, Identifiable {
    case canny, depth, pose, lineart, scribble, normal

    public var id: String { rawValue }

    public var displayName: String {
        switch self {
        case .canny: "Canny"
        case .depth: "Depth"
        case .pose: "Pose"
        case .lineart: "Lineart"
        case .scribble: "Scribble"
        case .normal: "Normal"
        }
    }

    /// What the LoRA expects to see, from its model card.
    public var mapHint: String {
        switch self {
        case .canny: "Thin white edges on black (Canny 100/200)."
        case .depth: "Grayscale depth, near = white, far = black."
        case .pose: "Coloured OpenPose / DWPose skeleton on black, with hands and face."
        case .lineart: "Clean white line drawing on black."
        case .scribble: "Soft, thick white strokes on black."
        case .normal: "Camera-space normal map (the usual purple / cyan / green)."
        }
    }

    /// MossForge builds every kind from a photo (a ready-made map works too).
    public var canExtract: Bool { true }

    /// The preprocessor model an extractor needs, relative to the models folder (canny and pose need none:
    /// pose runs Apple Vision). Normal maps come from the depth model.
    public var extractorModel: String? {
        switch self {
        case .canny, .pose: nil
        case .depth, .normal: ControlExtractorModels.depth
        case .lineart: ControlExtractorModels.lineart
        case .scribble: ControlExtractorModels.hed
        }
    }

    /// Built by the compute backend (MLX nets) rather than the engine (CoreGraphics, Vision, Core ML).
    public var runsOnBackend: Bool { self == .lineart || self == .scribble }

    /// The kind a LoRA's metadata name or filename names: `moss_edit_canny_lora_v1`,
    /// `moss_image_sft_canny_control_lora`. The kind must be a whole word, alongside "control" or
    /// "moss … edit", so a "depth_of_field" style LoRA isn't taken for one.
    public init?(loraName: String) {
        let stem = (loraName as NSString).deletingPathExtension.lowercased()
        let words = Set(stem.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init))
        guard words.contains("control") || (words.contains("moss") && words.contains("edit")),
            let kind = Self.allCases.first(where: { words.contains($0.rawValue) })
        else { return nil }
        self = kind
    }
}

/// Where the extractors' models live under the models folder (downloaded by the user; see docs/user/editing.md).
public enum ControlExtractorModels {
    /// apple/coreml-depth-anything-v2-small (Apache-2.0), Core ML, fixed 518 × 392 input.
    public static let depth = "controlnet/DepthAnythingV2SmallF16.mlpackage"
    /// lllyasviel/Annotators `sk_model2.pth` (informative-drawings, coarse) as safetensors.
    public static let lineart = "controlnet/lineart_coarse.safetensors"
    /// lllyasviel/Annotators `ControlNetHED.pth` (ControlNetHED_Apache2) as safetensors.
    public static let hed = "controlnet/hed.safetensors"
}

/// OpenCV's `cv2.Canny(image, low, high)` as comfyui_controlnet_aux's `CannyEdgePreprocessor` runs it
/// on an RGB image: 3×3 Sobel per channel (replicated border), L1 magnitude from the strongest
/// channel, non-maximum suppression in four directions, then 8-connected hysteresis. Output is
/// 0 / 255 per pixel, white edges on black.
public enum CannyEdges {
    /// The detector's output size: the short side scaled to `resolution`, aspect kept.
    public static func workingSize(width: Int, height: Int, resolution: Int) -> (Int, Int) {
        let k = Double(resolution) / Double(min(width, height))
        return (Int((Double(width) * k).rounded()), Int((Double(height) * k).rounded()))
    }

    /// `rgb` is interleaved 8-bit RGB, `width × height × 3`.
    public static func detect(rgb: [UInt8], width w: Int, height h: Int, low: Double, high: Double) -> [UInt8] {
        precondition(rgb.count == w * h * 3, "rgb must be width × height × 3")
        guard w > 0, h > 0 else { return [] }
        var dx = [Int32](repeating: 0, count: w * h)
        var dy = [Int32](repeating: 0, count: w * h)
        var mag = [Int32](repeating: 0, count: w * h)

        rgb.withUnsafeBufferPointer { px in
            @inline(__always) func at(_ x: Int, _ y: Int, _ c: Int) -> Int32 {
                Int32(px[(min(max(y, 0), h - 1) * w + min(max(x, 0), w - 1)) * 3 + c])
            }
            for y in 0..<h {
                for x in 0..<w {
                    var best: Int32 = -1, bx: Int32 = 0, by: Int32 = 0
                    for c in 0..<3 {
                        let gx = (at(x + 1, y - 1, c) + 2 * at(x + 1, y, c) + at(x + 1, y + 1, c))
                            - (at(x - 1, y - 1, c) + 2 * at(x - 1, y, c) + at(x - 1, y + 1, c))
                        let gy = (at(x - 1, y + 1, c) + 2 * at(x, y + 1, c) + at(x + 1, y + 1, c))
                            - (at(x - 1, y - 1, c) + 2 * at(x, y - 1, c) + at(x + 1, y - 1, c))
                        let m = abs(gx) + abs(gy)
                        if m > best { best = m; bx = gx; by = gy }
                    }
                    let i = y * w + x
                    dx[i] = bx; dy[i] = by; mag[i] = best
                }
            }
        }

        // OpenCV compares integer magnitudes against floor(low) / floor(high), strictly greater.
        let lo = Int32(low.rounded(.down)), hi = Int32(high.rounded(.down))
        @inline(__always) func m(_ x: Int, _ y: Int) -> Int32 { x < 0 || y < 0 || x >= w || y >= h ? 0 : mag[y * w + x] }
        // 0 = not an edge, 1 = weak candidate, 2 = strong.
        var state = [UInt8](repeating: 0, count: w * h)
        var stack: [Int] = []
        let tan22: Double = 0.4142135623730951  // tan 22.5°
        let tan67: Double = 2.414213562373095  // tan 67.5°
        for y in 0..<h {
            for x in 0..<w {
                let i = y * w + x, v = mag[i]
                guard v > lo else { continue }
                let ax = Double(abs(dx[i])), ay = Double(abs(dy[i]))
                let isMax: Bool
                if ay < ax * tan22 {
                    isMax = v > m(x - 1, y) && v >= m(x + 1, y)
                } else if ay > ax * tan67 {
                    isMax = v > m(x, y - 1) && v >= m(x, y + 1)
                } else {
                    let s = (dx[i] ^ dy[i]) < 0 ? -1 : 1
                    isMax = v > m(x - s, y - 1) && v > m(x + s, y + 1)
                }
                guard isMax else { continue }
                if v > hi { state[i] = 2; stack.append(i) } else { state[i] = 1 }
            }
        }
        // Hysteresis: grow strong edges through 8-connected weak candidates.
        while let i = stack.popLast() {
            let x = i % w, y = i / w
            for ny in max(y - 1, 0)...min(y + 1, h - 1) {
                for nx in max(x - 1, 0)...min(x + 1, w - 1) where state[ny * w + nx] == 1 {
                    state[ny * w + nx] = 2
                    stack.append(ny * w + nx)
                }
            }
        }
        return state.map { $0 == 2 ? 255 : 0 }
    }
}

/// Build a control map from a photo (Generate → Control, the Edit wells' Extract menu, `mossforge control-map`).
public struct ControlMapRequest: Sendable, Equatable {
    public var image: URL
    public var kind: MossControlKind
    /// Where the map PNG goes.
    public var output: URL
    /// The map's short side in pixels (the training workflows use 1024).
    public var resolution: Int
    /// Canny thresholds (the canny LoRA's workflow: 100 / 200).
    public var cannyLow: Double
    public var cannyHigh: Double
    /// The models folder, for extractors that need a model (`MossControlKind.extractorModel`).
    public var models: URL?

    public init(
        image: URL, kind: MossControlKind, output: URL, resolution: Int = 1024, cannyLow: Double = 100, cannyHigh: Double = 200,
        models: URL? = nil
    ) {
        self.models = models
        self.image = image
        self.kind = kind
        self.output = output
        self.resolution = resolution
        self.cannyLow = cannyLow
        self.cannyHigh = cannyHigh
    }
}

public struct ControlMapResult: Sendable, Equatable {
    public var url: URL
    public var width: Int
    public var height: Int

    public init(url: URL, width: Int, height: Int) {
        self.url = url
        self.width = width
        self.height = height
    }
}

/// A depth map's surface normals as a BAE-style normal map: OpenGL camera space (x right, y up, z toward
/// the viewer) mapped (n + 1) / 2 → RGB, so a wall facing the camera is (128, 128, 255), a floor is green and a
/// right-facing side is red (checked against the normal LoRA's own example maps). `depth` is relative inverse
/// depth in 0…1, near = 1; it's lightly smoothed first so JPEG-ish noise doesn't speckle the normals.
public enum NormalFromDepth {
    /// How steep a slope reads: the height of the 0…1 depth range in pixels of the map's short side.
    public static let defaultRelief: Float = 0.35

    public static func rgb(depth: [Float], width w: Int, height h: Int, relief: Float = defaultRelief) -> [UInt8] {
        precondition(depth.count == w * h)
        let d = ControlMapMath.boxBlur(depth, width: w, height: h, radius: max(1, min(w, h) / 256))
        let scale = relief * Float(min(w, h))
        @inline(__always) func at(_ x: Int, _ y: Int) -> Float { d[min(max(y, 0), h - 1) * w + min(max(x, 0), w - 1)] }
        var out = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                // Central differences in depth units per pixel, scaled to the picture.
                let dx = (at(x + 1, y) - at(x - 1, y)) * 0.5 * scale
                let dyDown = (at(x, y + 1) - at(x, y - 1)) * 0.5 * scale
                var n = (x: -dx, y: dyDown, z: Float(1))  // y up: −∂z/∂y_up = +∂z/∂y_down
                let len = (n.x * n.x + n.y * n.y + n.z * n.z).squareRoot()
                n = (n.x / len, n.y / len, n.z / len)
                let i = (y * w + x) * 3
                out[i] = UInt8(((n.x + 1) * 0.5 * 255).rounded())
                out[i + 1] = UInt8(((n.y + 1) * 0.5 * 255).rounded())
                out[i + 2] = UInt8(((n.z + 1) * 0.5 * 255).rounded())
            }
        }
        return out
    }
}

/// Small image helpers the control-map extractors share, as comfyui_controlnet_aux does them.
public enum ControlMapMath {
    /// HED's `safe_step(x, step=2)`: floor(x · 3) / 2 — snaps soft edges to three levels.
    public static func safeStep(_ x: Float) -> Float { (x * 3).rounded(.down) / 2 }

    /// `resize_image_with_pad`: grow to a multiple of `multiple` by repeating the right / bottom edge.
    public static func padEdge(rgb: [UInt8], width w: Int, height h: Int, multiple: Int = 64) -> ([UInt8], Int, Int) {
        let pw = (w + multiple - 1) / multiple * multiple, ph = (h + multiple - 1) / multiple * multiple
        var out = [UInt8](repeating: 0, count: pw * ph * 3)
        for y in 0..<ph {
            let sy = min(y, h - 1)
            for x in 0..<pw {
                let sx = min(x, w - 1), s = (sy * w + sx) * 3, d = (y * pw + x) * 3
                out[d] = rgb[s]; out[d + 1] = rgb[s + 1]; out[d + 2] = rgb[s + 2]
            }
        }
        return (out, pw, ph)
    }

    /// The top-left `toWidth × height` of a `width`-wide single-channel map (`remove_pad`).
    public static func crop(_ values: [Float], width: Int, toWidth: Int, height: Int) -> [Float] {
        (0..<height).flatMap { y in values[(y * width)..<(y * width + toWidth)] }
    }

    /// Half-pixel-centre bilinear resize of one channel (cv2.INTER_LINEAR, upsampling and mild downsampling).
    public static func resize(_ v: [Float], width w: Int, height h: Int, toWidth tw: Int, toHeight th: Int) -> [Float] {
        if (w, h) == (tw, th) { return v }
        var out = [Float](repeating: 0, count: tw * th)
        let sx = Float(w) / Float(tw), sy = Float(h) / Float(th)
        for y in 0..<th {
            let fy = max(0, (Float(y) + 0.5) * sy - 0.5)
            let y0 = min(Int(fy), h - 1), y1 = min(y0 + 1, h - 1), ty = fy - Float(y0)
            for x in 0..<tw {
                let fx = max(0, (Float(x) + 0.5) * sx - 0.5)
                let x0 = min(Int(fx), w - 1), x1 = min(x0 + 1, w - 1), tx = fx - Float(x0)
                let top = v[y0 * w + x0] * (1 - tx) + v[y0 * w + x1] * tx
                let bottom = v[y1 * w + x0] * (1 - tx) + v[y1 * w + x1] * tx
                out[y * tw + x] = top * (1 - ty) + bottom * ty
            }
        }
        return out
    }

    /// Separable box blur, replicated border.
    public static func boxBlur(_ v: [Float], width w: Int, height h: Int, radius r: Int) -> [Float] {
        guard r > 0 else { return v }
        let n = Float(2 * r + 1)
        var tmp = [Float](repeating: 0, count: w * h), out = tmp
        for y in 0..<h {
            for x in 0..<w {
                var s: Float = 0
                for k in -r...r { s += v[y * w + min(max(x + k, 0), w - 1)] }
                tmp[y * w + x] = s / n
            }
        }
        for y in 0..<h {
            for x in 0..<w {
                var s: Float = 0
                for k in -r...r { s += tmp[min(max(y + k, 0), h - 1) * w + x] }
                out[y * w + x] = s / n
            }
        }
        return out
    }
}

/// OpenPose drawing as comfyui_controlnet_aux's DWPose `draw_pose` does it: COCO-18 body (nose, neck,
/// R shoulder/elbow/wrist, L shoulder/elbow/wrist, R hip/knee/ankle, L hip/knee/ankle, R eye, L eye, R ear,
/// L ear), 17 limbs as filled ellipses of half-width 4 dimmed to 60 %, then radius-4 joints; hands as
/// 2 px lines in rainbow hues with blue joints; face landmarks as white dots.
public enum OpenPose {
    /// controlnet_aux `limbSeq`, 0-based.
    public static let limbs: [(Int, Int)] = [
        (1, 2), (1, 5), (2, 3), (3, 4), (5, 6), (6, 7), (1, 8), (8, 9), (9, 10), (1, 11), (11, 12), (12, 13),
        (1, 0), (0, 14), (14, 16), (0, 15), (15, 17), (2, 16), (5, 17),
    ]
    /// Only the first 17 limbs are drawn (the ear–shoulder pair isn't).
    public static let drawnLimbs = 17
    public static let colors: [[UInt8]] = [
        [255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [170, 255, 0], [85, 255, 0], [0, 255, 0],
        [0, 255, 85], [0, 255, 170], [0, 255, 255], [0, 170, 255], [0, 85, 255], [0, 0, 255], [85, 0, 255],
        [170, 0, 255], [255, 0, 255], [255, 0, 170], [255, 0, 85],
    ]
    /// OpenPose hand: wrist, then thumb, index, middle, ring and little finger, four joints each.
    public static let handEdges: [(Int, Int)] = [
        (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
        (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20),
    ]

    /// Edge `i`'s colour: `hsv_to_rgb([i / 20, 1, 1]) * 255`, truncated.
    public static func handColor(_ i: Int) -> [UInt8] {
        let hue = Double(i) / Double(handEdges.count) * 6
        let sector = Int(hue) % 6, f = hue - Double(Int(hue))
        let (r, g, b): (Double, Double, Double) = switch sector {
        case 0: (1, f, 0)
        case 1: (1 - f, 1, 0)
        case 2: (0, 1, f)
        case 3: (0, 1 - f, 1)
        case 4: (f, 0, 1)
        default: (1, 0, 1 - f)
        }
        return [r, g, b].map { UInt8($0 * 255) }
    }
}
