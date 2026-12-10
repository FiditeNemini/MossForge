import SwiftUI

/// The app's one multi-line text control, so every prose field behaves the same (macOS HIG: in a
/// multi-line text view Return inserts a new line; it never submits).
///
/// - `.resizable`: a field that stands on its own (a prompt, a description, notes, a system
///   prompt). A grip under it drags its height, remembered under `key`; double-click resets.
/// - `.growing`: a field repeated in a list (seed rows, test prompts). It grows with its text
///   between `lines`, then scrolls, so the list stays compact.
///
/// Single-value inputs (names, trigger words, numbers, URLs, file names) stay one-line `TextField`s.
struct ProseEditor: View {
    enum Sizing {
        case resizable(key: String, default: CGFloat, range: ClosedRange<CGFloat>)
        case growing(lines: ClosedRange<Int>)
    }

    @Binding var text: String
    var placeholder: String = ""
    var font: Font = .body
    var sizing: Sizing

    var body: some View {
        switch sizing {
        case let .resizable(key, height, range):
            framed(editor).resizableHeight(key, default: height, range: range)
        case let .growing(lines):
            framed(
                ZStack(alignment: .topLeading) {
                    // Invisible copy of the text sets the height; the editor fills it.
                    Text(mirror(minLines: lines.lowerBound))
                        .font(font)
                        .lineLimit(lines.upperBound)
                        .padding(.horizontal, Self.inset.width)
                        .padding(.vertical, Self.inset.height)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .hidden()
                        .accessibilityHidden(true)
                    // Sized to its text, so a scroll bar would only eat width (it still scrolls past the last line).
                    editor.scrollIndicators(.never)
                })
        }
    }

    /// Text inset of the macOS `TextEditor` (line-fragment padding, top inset), matched by the
    /// placeholder and the sizing copy.
    private static let inset = CGSize(width: 5, height: 1)

    private var editor: some View {
        TextEditor(text: $text)
            .font(font)
            .scrollContentBackground(.hidden)
            .overlay(alignment: .topLeading) {
                if text.isEmpty, !placeholder.isEmpty {
                    Text(placeholder).font(font).foregroundStyle(.tertiary)
                        .padding(.horizontal, Self.inset.width).padding(.vertical, Self.inset.height)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .accessibilityLabel(placeholder)
    }

    private func framed(_ content: some View) -> some View {
        content
            .padding(.vertical, 3)
            .padding(.horizontal, 2)
            .background(RoundedRectangle(cornerRadius: 5).fill(.background.opacity(0.6)))
            .overlay(RoundedRectangle(cornerRadius: 5).strokeBorder(.separator))
    }

    /// The text padded to at least `minLines` lines; a trailing new line still counts as a line.
    private func mirror(minLines: Int) -> String {
        var m = text.isEmpty ? " " : text
        if m.hasSuffix("\n") { m += " " }
        let lines = m.split(separator: "\n", omittingEmptySubsequences: false).count
        if lines < minLines { m += String(repeating: "\n ", count: minLines - lines) }
        return m
    }
}

extension ProseEditor {
    /// A resizable editor whose default height fits `lines` lines of body text.
    static func height(lines: Int) -> CGFloat { CGFloat(lines) * 17 + 10 }
}
