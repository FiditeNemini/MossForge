import SwiftUI

/// An image for close inspection: `zoom` 0 fits it to the space, 1 is one image pixel per screen pixel.
struct InspectableImage: View {
    let url: URL
    let zoom: Double

    var body: some View {
        Group {
            if let image = NSImage(contentsOf: url) {
                if zoom == 0 {
                    Image(nsImage: image).resizable().interpolation(.high).aspectRatio(contentMode: .fit)
                        .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    // Point size = pixel size × zoom ÷ the screen scale.
                    let px = Self.pixels(of: image)
                    let screen = NSScreen.main?.backingScaleFactor ?? 2
                    ScrollView([.horizontal, .vertical]) {
                        Image(nsImage: image).resizable().interpolation(.none)
                            .frame(width: px.width * zoom / screen, height: px.height * zoom / screen)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            } else {
                Text("Couldn't read \(url.lastPathComponent)").foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .background(Color.black.opacity(0.25))
        .clipShape(RoundedRectangle(cornerRadius: 6))
    }

    static func pixels(of image: NSImage) -> CGSize {
        image.representations.first.map { CGSize(width: $0.pixelsWide, height: $0.pixelsHigh) } ?? image.size
    }
}

/// Fit · 100% · 200% · 400%.
struct ZoomPicker: View {
    @Binding var zoom: Double
    var body: some View {
        Picker("Zoom", selection: $zoom) {
            Text("Fit").tag(0.0)
            Text("100%").tag(1.0)
            Text("200%").tag(2.0)
            Text("400%").tag(4.0)
        }
        .pickerStyle(.segmented).labelsHidden().fixedSize()
    }
}
