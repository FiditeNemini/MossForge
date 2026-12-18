import CoreGraphics
import CoreML
import Foundation
import ImageIO
import MossForgeCore
import UniformTypeIdentifiers
import Vision

/// Control maps the engine builds itself on any backend: Canny (pure Swift), pose (Apple Vision,
/// drawn as OpenPose), depth (Depth Anything V2 Small through Core ML) and normal (from that depth).
/// Lineart and scribble run MLX nets on the backend (`ControlMapping`). Every map comes out at the
/// preprocessor's working size: the short side at `resolution` (the training workflows use 1024).
enum ControlMapper {
    static func make(_ request: ControlMapRequest) throws -> ControlMapResult {
        try validate(request)
        try checkModel(request)
        let (source, sw, sh) = try loadImage(request.image)
        let (w, h) = CannyEdges.workingSize(width: sw, height: sh, resolution: request.resolution)
        switch request.kind {
        case .canny:
            let rgb = try rgbPixels(source, width: w, height: h)
            let edges = CannyEdges.detect(rgb: rgb, width: w, height: h, low: request.cannyLow, high: request.cannyHigh)
            try writeGrayAsRGB(edges, width: w, height: h, to: request.output)
        case .pose:
            try writeImage(try PoseDrawer.draw(source, width: w, height: h), to: request.output)
        case .depth:
            let depth = try DepthEstimator.depth(source, model: try modelURL(request), width: w, height: h)
            try writeGrayAsRGB(depth.map { UInt8(($0 * 255).rounded()) }, width: w, height: h, to: request.output)
        case .normal:
            let depth = try DepthEstimator.depth(source, model: try modelURL(request), width: w, height: h)
            try writeRGB(NormalFromDepth.rgb(depth: depth, width: w, height: h), width: w, height: h, to: request.output)
        case .lineart, .scribble:
            throw EngineError.notImplemented(capability: "\(request.kind.displayName) maps run on the compute backend")
        }
        return ControlMapResult(url: request.output, width: w, height: h)
    }

    static func validate(_ request: ControlMapRequest) throws {
        guard request.resolution >= 64, request.resolution <= 4096 else {
            throw EngineError.invalidRequest("control map resolution must be 64…4096, got \(request.resolution)")
        }
        guard request.cannyLow >= 0, request.cannyHigh >= request.cannyLow else {
            throw EngineError.invalidRequest("Canny thresholds need 0 ≤ low ≤ high")
        }
    }

    /// The extractor's model file, with a message that says where to put it when it's missing.
    static func modelURL(_ request: ControlMapRequest) throws -> URL {
        guard let relative = request.kind.extractorModel else { throw EngineError.invalidRequest("\(request.kind.displayName) needs no model") }
        guard let models = request.models else {
            throw EngineError.invalidRequest("\(request.kind.displayName) maps need the models folder (\(relative))")
        }
        let url = models.appendingPathComponent(relative)
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw EngineError.backendFailure("\(request.kind.displayName) maps need <models>/\(relative) — see Help → Editing → Control LoRAs")
        }
        return url
    }

    static func checkModel(_ request: ControlMapRequest) throws {
        if request.kind.extractorModel != nil { _ = try modelURL(request) }
    }

    // MARK: - Pixels

    static func loadImage(_ url: URL) throws -> (CGImage, Int, Int) {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
            let image = CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldAllowFloat: false] as CFDictionary)
        else { throw EngineError.inputNotFound(url) }
        return (image, image.width, image.height)
    }

    /// The image drawn at `width × height` (high-quality resampling, sRGB, alpha over black) as RGB bytes.
    static func rgbPixels(_ image: CGImage, width: Int, height: Int) throws -> [UInt8] {
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        let drawn = rgba.withUnsafeMutableBytes { buf -> Bool in
            guard let ctx = CGContext(
                data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
            else { return false }
            ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
            ctx.fill(CGRect(x: 0, y: 0, width: width, height: height))
            ctx.interpolationQuality = .high
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { throw EngineError.backendFailure("control map: could not create a bitmap") }
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) {
            rgb[i * 3] = rgba[i * 4]; rgb[i * 3 + 1] = rgba[i * 4 + 1]; rgb[i * 3 + 2] = rgba[i * 4 + 2]
        }
        return rgb
    }

    static func loadRGB(_ url: URL) throws -> ([UInt8], Int, Int) {
        let (image, w, h) = try loadImage(url)
        return (try rgbPixels(image, width: w, height: h), w, h)
    }

    static func writeGrayAsRGB(_ gray: [UInt8], width: Int, height: Int, to url: URL) throws {
        var rgb = [UInt8](repeating: 0, count: width * height * 3)
        for i in 0..<(width * height) { rgb[i * 3] = gray[i]; rgb[i * 3 + 1] = gray[i]; rgb[i * 3 + 2] = gray[i] }
        try writeRGB(rgb, width: width, height: height, to: url)
    }

    /// Interleaved RGB bytes as an opaque PNG (what the edit pipeline and Qwen's vision tower expect).
    static func writeRGB(_ rgb: [UInt8], width: Int, height: Int, to url: URL) throws {
        var rgba = [UInt8](repeating: 255, count: width * height * 4)
        for i in 0..<(width * height) { rgba[i * 4] = rgb[i * 3]; rgba[i * 4 + 1] = rgb[i * 3 + 1]; rgba[i * 4 + 2] = rgb[i * 3 + 2] }
        let image: CGImage? = rgba.withUnsafeMutableBytes { buf in
            CGContext(
                data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)?.makeImage()
        }
        guard let image else { throw EngineError.backendFailure("control map: could not create a bitmap") }
        try writeImage(image, to: url)
    }

    static func writeImage(_ image: CGImage, to url: URL) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
            throw EngineError.backendFailure("control map: no PNG encoder")
        }
        CGImageDestinationAddImage(dest, image, nil)
        guard CGImageDestinationFinalize(dest) else { throw EngineError.backendFailure("control map: PNG write failed") }
    }
}

// MARK: - Pose (Apple Vision → OpenPose drawing)

/// Body (COCO-18 from Vision's 19 joints), hands (Vision's 21 joints are OpenPose's order) and face
/// landmarks, drawn the way DWPose's `draw_pose` does (see `OpenPose`). Vision stands in for DWPose:
/// same skeleton format, fewer face points (76 vs 68 + no iris), its own confidences.
enum PoseDrawer {
    static let minConfidence: Float = 0.1

    static let bodyJoints: [VNHumanBodyPoseObservation.JointName] = [
        .nose, .neck, .rightShoulder, .rightElbow, .rightWrist, .leftShoulder, .leftElbow, .leftWrist,
        .rightHip, .rightKnee, .rightAnkle, .leftHip, .leftKnee, .leftAnkle, .rightEye, .leftEye, .rightEar, .leftEar,
    ]
    static let handJoints: [VNHumanHandPoseObservation.JointName] = [
        .wrist, .thumbCMC, .thumbMP, .thumbIP, .thumbTip, .indexMCP, .indexPIP, .indexDIP, .indexTip,
        .middleMCP, .middlePIP, .middleDIP, .middleTip, .ringMCP, .ringPIP, .ringDIP, .ringTip,
        .littleMCP, .littlePIP, .littleDIP, .littleTip,
    ]

    static func draw(_ image: CGImage, width w: Int, height h: Int) throws -> CGImage {
        let body = VNDetectHumanBodyPoseRequest()
        let hands = VNDetectHumanHandPoseRequest()
        hands.maximumHandCount = 8
        let faces = VNDetectFaceLandmarksRequest()
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([body, hands, faces])

        // Vision's points are normalised with the origin bottom-left; the canvas is y-down.
        func px(_ p: CGPoint) -> CGPoint { CGPoint(x: p.x * CGFloat(w), y: (1 - p.y) * CGFloat(h)) }
        let people: [[CGPoint?]] = (body.results ?? []).map { obs in
            bodyJoints.map { j in
                (try? obs.recognizedPoint(j)).flatMap { $0.confidence > minConfidence ? px($0.location) : nil }
            }
        }
        let handPoints: [[CGPoint?]] = (hands.results ?? []).map { obs in
            handJoints.map { j in
                (try? obs.recognizedPoint(j)).flatMap { $0.confidence > minConfidence ? px($0.location) : nil }
            }
        }
        let facePoints: [CGPoint] = (faces.results ?? []).flatMap { face -> [CGPoint] in
            guard let all = face.landmarks?.allPoints else { return [] }
            return all.pointsInImage(imageSize: CGSize(width: 1, height: 1)).map(px)
        }
        guard people.contains(where: { $0.contains { $0 != nil } }) || !handPoints.isEmpty else {
            throw EngineError.invalidRequest("no person found in the picture (pose maps need a visible body or hands)")
        }

        guard let ctx = CGContext(
            data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw EngineError.backendFailure("pose map: could not create a bitmap") }
        ctx.translateBy(x: 0, y: CGFloat(h))
        ctx.scaleBy(x: 1, y: -1)
        ctx.setShouldAntialias(false)  // OpenCV draws without anti-aliasing
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        func color(_ c: [UInt8]) -> CGColor { CGColor(red: CGFloat(c[0]) / 255, green: CGFloat(c[1]) / 255, blue: CGFloat(c[2]) / 255, alpha: 1) }

        // Body: limbs as ellipses of half-width 4, the canvas dimmed to 60 %, then joints of radius 4.
        for person in people {
            for (i, (a, b)) in OpenPose.limbs.prefix(OpenPose.drawnLimbs).enumerated() {
                guard let p = person[a], let q = person[b] else { continue }
                let length = hypot(q.x - p.x, q.y - p.y)
                ctx.saveGState()
                ctx.translateBy(x: (p.x + q.x) / 2, y: (p.y + q.y) / 2)
                ctx.rotate(by: atan2(q.y - p.y, q.x - p.x))
                ctx.setFillColor(color(OpenPose.colors[i]))
                ctx.fillEllipse(in: CGRect(x: -length / 2, y: -4, width: length, height: 8))
                ctx.restoreGState()
            }
        }
        ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 0.4))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        for person in people {
            for (i, p) in person.enumerated() {
                guard let p else { continue }
                ctx.setFillColor(color(OpenPose.colors[i]))
                ctx.fillEllipse(in: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8))
            }
        }
        // Hands: 2 px rainbow bones, blue joints.
        ctx.setLineWidth(2)
        for hand in handPoints {
            for (e, (a, b)) in OpenPose.handEdges.enumerated() {
                guard let p = hand[a], let q = hand[b] else { continue }
                ctx.setStrokeColor(color(OpenPose.handColor(e)))
                ctx.strokeLineSegments(between: [p, q])
            }
            ctx.setFillColor(CGColor(red: 0, green: 0, blue: 1, alpha: 1))
            for p in hand.compactMap({ $0 }) { ctx.fillEllipse(in: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8)) }
        }
        // Face: white dots of radius 3.
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        for p in facePoints { ctx.fillEllipse(in: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6)) }
        guard let out = ctx.makeImage() else { throw EngineError.backendFailure("pose map: no image") }
        return out
    }
}

// MARK: - Depth (Depth Anything V2 Small, Core ML)

/// Apple's Core ML conversion of Depth Anything V2 Small (fixed 518 × 392 input; Vision stretches the
/// photo to it). The output is relative inverse depth; like controlnet_aux it's min–max normalised, so
/// near = 1 (white) and far = 0, then resized to the map's working size.
enum DepthEstimator {
    nonisolated(unsafe) private static var compiled: [URL: MLModel] = [:]
    private static let lock = NSLock()

    static func model(_ package: URL) throws -> MLModel {
        lock.lock()
        defer { lock.unlock() }
        if let m = compiled[package] { return m }
        let compiledURL = try MLModel.compileModel(at: package)
        let config = MLModelConfiguration()
        config.computeUnits = .all
        let m = try MLModel(contentsOf: compiledURL, configuration: config)
        compiled[package] = m
        return m
    }

    static func depth(_ image: CGImage, model package: URL, width w: Int, height h: Int) throws -> [Float] {
        let request = VNCoreMLRequest(model: try VNCoreMLModel(for: try model(package)))
        request.imageCropAndScaleOption = .scaleFill
        try VNImageRequestHandler(cgImage: image, options: [:]).perform([request])
        let (values, dw, dh): ([Float], Int, Int)
        if let pixels = (request.results?.first as? VNPixelBufferObservation)?.pixelBuffer {
            (values, dw, dh) = try floats(pixels)
        } else if let array = (request.results?.first as? VNCoreMLFeatureValueObservation)?.featureValue.multiArrayValue {
            let shape = array.shape.map(\.intValue)
            dh = shape[shape.count - 2]; dw = shape[shape.count - 1]
            values = (0..<(dw * dh)).map { array[$0].floatValue }
        } else {
            throw EngineError.backendFailure("depth model: unexpected output")
        }
        let lo = values.min() ?? 0, hi = values.max() ?? 1
        let normalised = values.map { hi > lo ? ($0 - lo) / (hi - lo) : 0 }
        return ControlMapMath.resize(normalised, width: dw, height: dh, toWidth: w, toHeight: h).map { min(max($0, 0), 1) }
    }

    /// One-channel 8-bit, 16-bit half or 32-bit float buffers.
    static func floats(_ buffer: CVPixelBuffer) throws -> ([Float], Int, Int) {
        CVPixelBufferLockBaseAddress(buffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
        let w = CVPixelBufferGetWidth(buffer), h = CVPixelBufferGetHeight(buffer), row = CVPixelBufferGetBytesPerRow(buffer)
        guard let base = CVPixelBufferGetBaseAddress(buffer) else { throw EngineError.backendFailure("depth model: empty output") }
        var out = [Float](repeating: 0, count: w * h)
        switch CVPixelBufferGetPixelFormatType(buffer) {
        case kCVPixelFormatType_OneComponent8:
            for y in 0..<h { let r = base.advanced(by: y * row).assumingMemoryBound(to: UInt8.self); for x in 0..<w { out[y * w + x] = Float(r[x]) } }
        case kCVPixelFormatType_OneComponent16Half, kCVPixelFormatType_DepthFloat16, kCVPixelFormatType_DisparityFloat16:
            for y in 0..<h { let r = base.advanced(by: y * row).assumingMemoryBound(to: Float16.self); for x in 0..<w { out[y * w + x] = Float(r[x]) } }
        case kCVPixelFormatType_OneComponent32Float, kCVPixelFormatType_DepthFloat32, kCVPixelFormatType_DisparityFloat32:
            for y in 0..<h { let r = base.advanced(by: y * row).assumingMemoryBound(to: Float.self); for x in 0..<w { out[y * w + x] = r[x] } }
        default:
            throw EngineError.backendFailure("depth model: unsupported output format")
        }
        return (out, w, h)
    }
}

/// Image in / map out for backends that build control maps (`ControlMapping`): the photo as RGB bytes at
/// the request's working size, and a finished map written as the request's PNG.
public enum ControlMapIO {
    public static func workingRGB(_ request: ControlMapRequest) throws -> (rgb: [UInt8], width: Int, height: Int) {
        try ControlMapper.validate(request)
        let (source, sw, sh) = try ControlMapper.loadImage(request.image)
        let (w, h) = CannyEdges.workingSize(width: sw, height: sh, resolution: request.resolution)
        return (try ControlMapper.rgbPixels(source, width: w, height: h), w, h)
    }

    public static func modelURL(_ request: ControlMapRequest) throws -> URL { try ControlMapper.modelURL(request) }

    public static func writeGray(_ gray: [UInt8], width: Int, height: Int, request: ControlMapRequest) throws -> ControlMapResult {
        try ControlMapper.writeGrayAsRGB(gray, width: width, height: height, to: request.output)
        return ControlMapResult(url: request.output, width: width, height: height)
    }
}
