import CoreGraphics
import Foundation
import ImageIO
import MossForgeCore
import UniformTypeIdentifiers
import Vision

/// Crops a reference photo to the shape of the image it is for. An edit LoRA stretches the person towards the
/// output's ratio when the two differ: measured on a café shot (2:3), a square photo gave faces 8% longer than the
/// same photo cropped to 2:3, which kept the real proportions.
public enum ReferenceCrop {
    /// The largest `ratio` (width / height) rectangle in the photo, top-left origin, centred on `face` as far as the
    /// edges allow. `nil` when the photo is already within 2% of the ratio.
    static func rect(width: Int, height: Int, ratio: Double, face: CGPoint?) -> CGRect? {
        let (w, h) = (Double(width), Double(height))
        guard w > 0, h > 0, ratio > 0, abs(w / h / ratio - 1) > 0.02 else { return nil }
        let (cw, ch) = w / h > ratio ? ((h * ratio).rounded(), h) : (w, (w / ratio).rounded())
        let centre = face.map { (Double($0.x), Double($0.y)) } ?? (w / 2, h / 2)
        let x = min(max(0, (centre.0 - cw / 2).rounded()), w - cw)
        let y = min(max(0, (centre.1 - ch / 2).rounded()), h - ch)
        return CGRect(x: x, y: y, width: cw, height: ch)
    }

    /// The photo itself when its shape already fits `size`, else a cropped copy in `folder` (reused next time).
    public static func photo(_ url: URL, fitting size: Dimensions, in folder: URL) throws -> URL {
        guard let image = SourceImage.upright(url) else { throw EngineError.inputNotFound(url) }
        let ratio = Double(size.width) / Double(size.height)
        guard rect(width: image.width, height: image.height, ratio: ratio, face: nil) != nil else { return url }
        // A changed photo gets a new name: path, date and byte count identify it.
        let a = try FileManager.default.attributesOfItem(atPath: url.path)
        let key = "\(url.path)|\((a[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0)|\(a[.size] as? Int ?? 0)"
        let hash = key.utf8.reduce(UInt64(14_695_981_039_346_656_037)) { ($0 ^ UInt64($1)) &* 1_099_511_628_211 }
        let out = folder.appendingPathComponent("\(url.deletingPathExtension().lastPathComponent)-\(String(hash, radix: 16))-\(size.width)x\(size.height).png")
        if FileManager.default.fileExists(atPath: out.path) { return out }
        guard let r = rect(width: image.width, height: image.height, ratio: ratio, face: face(in: image)), let cropped = image.cropping(to: r)
        else { return url }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let data = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(data, UTType.png.identifier as CFString, 1, nil) else {
            throw EngineError.backendFailure("no PNG encoder")
        }
        CGImageDestinationAddImage(dest, cropped, nil)
        guard CGImageDestinationFinalize(dest) else { throw EngineError.backendFailure("could not crop \(url.lastPathComponent)") }
        try (data as Data).write(to: out, options: .atomic)
        return out
    }

    /// The largest face's centre in pixels, top-left origin.
    static func face(in image: CGImage) -> CGPoint? {
        let request = VNDetectFaceRectanglesRequest()
        try? VNImageRequestHandler(cgImage: image).perform([request])
        func area(_ r: CGRect) -> CGFloat { r.width * r.height }
        guard let box = request.results?.map(\.boundingBox).max(by: { area($0) < area($1) }) else { return nil }
        let x: CGFloat = box.midX * CGFloat(image.width)
        let y: CGFloat = (1 - box.midY) * CGFloat(image.height)
        return CGPoint(x: x, y: y)
    }
}
