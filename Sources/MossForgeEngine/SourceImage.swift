import CoreGraphics
import Foundation
import ImageIO

/// Reading a photo from disk the way it's meant to be seen, without decoding more of it than needed.
public enum SourceImage {
    /// The decoded image turned the way its EXIF orientation says (cameras store portrait shots sideways). With
    /// `covering`, a photo far larger than needed is decoded at about twice that size: a huge original costs a
    /// few MB instead of 160.
    public static func upright(_ url: URL, covering target: (width: Int, height: Int)? = nil) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil), let size = size(of: url) else { return nil }
        let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any]
        let turned = (props?[kCGImagePropertyOrientation] as? Int ?? 1) != 1
        let long = max(size.width, size.height)
        var wanted = long
        if let t = target {
            let cover = max(Double(t.width) / Double(size.width), Double(t.height) / Double(size.height))
            wanted = min(long, Int((Double(long) * cover * 2).rounded(.up)))
        }
        // Untouched path for ordinary files: the same decoder, bit for bit.
        guard turned || wanted < long else { return CGImageSourceCreateImageAtIndex(src, 0, nil) }
        return CGImageSourceCreateThumbnailAtIndex(src, 0, [
            kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: wanted,
        ] as CFDictionary)
    }

    /// Image size in pixels, as viewed (EXIF orientation applied), without decoding it.
    public static func size(of url: URL) -> (width: Int, height: Int)? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil),
            let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
            let w = props[kCGImagePropertyPixelWidth] as? Int, let h = props[kCGImagePropertyPixelHeight] as? Int
        else { return nil }
        let o = props[kCGImagePropertyOrientation] as? Int ?? 1
        return o >= 5 ? (h, w) : (w, h)
    }
}
