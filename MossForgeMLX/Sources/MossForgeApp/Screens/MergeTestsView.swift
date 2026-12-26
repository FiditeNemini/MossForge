import MossForgeCore
import MossForgeEngine
import SwiftUI
import Tweakbench

/// Merge → Test Images: the fixed prompts rendered by the merge and by its source models, one row per run.
struct MergeTestsView: View {
    @Environment(AppStore.self) private var store
    @State private var enlarged: Enlarged?
    @State private var exporting: UUID?

    struct Enlarged: Identifiable {
        var run: UUID
        var prompt: String
        var id: String { "\(run)\(prompt)" }
    }

    var body: some View {
        @Bindable var tests = store.merge.tests
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Test Images").font(.headline)
                Spacer()
                Picker("Quality", selection: $tests.quality) {
                    ForEach(MergeTests.Quality.allCases) { Text($0.title).tag($0) }
                }
                .labelsHidden().fixedSize()
                .tweakable("merge.tests.quality")
                Menu("Compare With") {
                    if let sft = store.mergeAnchor(.sft) { Button("Stock SFT") { store.testMergeSource(sft.url) } }
                    if let base = store.mergeAnchor(.base) { Button("Stock Base") { store.testMergeSource(base.url) } }
                    if !store.merge.sources.isEmpty { Divider() }
                    ForEach(store.merge.sources) { s in Button(s.name) { store.testMergeSource(s.url) } }
                }
                .fixedSize().disabled(store.merge.isRunning || !tests.canRender)
                .tweakable("merge.tests.compare")
                Button("Render Merge") { store.testMerge() }
                    .buttonStyle(.borderedProminent)
                    .disabled(store.merge.isRunning || !store.mergeIsAnalysed || !tests.canRender)
                    .tweakable("merge.tests.render")
            }
            if tests.quality == .mix { TurboMixEditor(mix: $tests.mix).tweakable("merge.tests.mix") }
            VStack(alignment: .leading, spacing: 6) {
                ForEach([false, true], id: \.self) { hard in
                    HStack(spacing: 12) {
                        Text(hard ? "Hard" : "Standard").foregroundStyle(.secondary).frame(width: 64, alignment: .leading)
                        ForEach(MergeTestPrompt.suite.filter { $0.hard == hard }) { p in
                            Toggle(p.title, isOn: Binding(
                                get: { tests.prompts.contains(p.id) }, set: { on in if on { tests.prompts.insert(p.id) } else { tests.prompts.remove(p.id) } }))
                        }
                    }
                }
            }
            .toggleStyle(.checkbox).font(.callout)
            .tweakable("merge.tests.prompts")
            if tests.runs.isEmpty {
                Text("Same prompts and seeds every time, so differences come from the models. Nothing is exported to make them.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            ForEach(tests.runs) { run in row(run).tweakable("merge.tests.run") }
        }
        .sheet(item: $enlarged) { MergeTestViewer(run: $0.run, prompt: $0.prompt) }
    }

    /// The standard four always hold their places; a hard one shows once it's rendered.
    private func shownPrompts(_ run: MergeTestRun) -> [MergeTestPrompt] {
        let standard = MergeTestPrompt.suite.contains { !$0.hard && run.has($0.id) }
        return MergeTestPrompt.suite.filter { run.has($0.id) || (standard && !$0.hard) }
    }

    /// Exports the merge these pictures came from, whatever the sliders say now.
    private func exportButton(_ run: MergeTestRun) -> some View {
        Button("Export…") { exporting = run.id }
            .controlSize(.small)
            .disabled(store.merge.isRunning || run.plan == nil)
            .help(run.plan == nil
                ? "Made by an older version, which didn't keep the exact ratios. Render it again to export it."
                : "Export \(run.title) with the settings it was rendered with")
            .accessibilityLabel("Export \(run.title)")
            .tweakable("merge.tests.export")
            .popover(isPresented: Binding(get: { exporting == run.id }, set: { if !$0 { exporting = nil } }), arrowEdge: .bottom) {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Export \(run.title)").font(.headline)
                    Text(run.detail).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                    MergeExportForm(run: run) { exporting = nil }
                }
                .padding(16).frame(width: 400)
                .tweakable("merge.tests.exportForm")
            }
    }

    private func row(_ run: MergeTestRun) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(run.title).font(.callout.bold()).lineLimit(1).truncationMode(.middle)
                Text(run.qualityTitle).font(.caption).foregroundStyle(.secondary)
                Spacer()
                if run.strayCount > 0 {
                    Text("\(run.strayCount) stray word\(run.strayCount == 1 ? "" : "s")").font(.callout).foregroundStyle(.orange)
                        .help("Text in the pictures that the prompts didn't ask for")
                }
                if let place = run.averagePlace {
                    Text(String(format: "Place %.0f%%", place)).font(.callout).monospacedDigit().help("Is the text where the hard prompts asked for it?")
                }
                if let colour = run.averageColour {
                    Text(String(format: "Color %.0f%%", colour)).font(.callout).monospacedDigit().help("Is the text the color the hard prompts asked for?")
                }
                if let text = run.averageText { Text(String(format: "Text %.0f%%", text)).font(.callout).monospacedDigit() }
                if run.isMerge { exportButton(run) }
                Button { store.merge.tests.trash(run) } label: { Image(systemName: "trash") }
                    .buttonStyle(.plain).foregroundStyle(.secondary).disabled(store.merge.isRunning)
                    .help("Move these test images to the Trash").accessibilityLabel("Move \(run.title) to the Trash")
            }
            Text(run.detail).font(.caption).foregroundStyle(.secondary).lineLimit(run.mix == nil ? 2 : 4).help(run.detail)
            LazyVGrid(columns: Array(repeating: GridItem(.flexible(), spacing: 8, alignment: .top), count: 4), alignment: .leading, spacing: 8) {
                ForEach(shownPrompts(run)) { p in
                    if run.has(p.id) {
                        Button { enlarged = Enlarged(run: run.id, prompt: p.id) } label: { MergeThumb(url: run.image(p.id)) }
                            .buttonStyle(.plain)
                            .accessibilityLabel("\(p.title), \(run.title)")
                            .help(run.text[p.id].map { String(format: "%@ · text %.0f%%", p.title, $0) } ?? p.title)
                    } else {
                        RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.4)).aspectRatio(896 / 1152, contentMode: .fit).frame(maxWidth: 180)
                    }
                }
            }
        }
        .padding(10)
        .background(.quaternary.opacity(0.25), in: RoundedRectangle(cornerRadius: 8))
    }
}

/// What a hard prompt asked for, line by line, with how each came out. The font is for the reader to judge.
private struct RequestList: View {
    let prompt: String
    let checks: [TextCheck]

    var body: some View {
        let targets = MergeTestPrompt.suite.first { $0.id == prompt }?.targets ?? []
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                Text("Asked For").font(.headline)
                ForEach(Array(zip(targets, checks).enumerated()), id: \.offset) { _, pair in
                    let (t, c) = pair
                    VStack(alignment: .leading, spacing: 2) {
                        Text(t.text).font(.callout.bold())
                        Text([t.colour?.rawValue, t.style].compactMap { $0 }.joined(separator: ", ")).font(.caption).foregroundStyle(.secondary)
                        if c.text == 0 {
                            Text("Not found").font(.caption).foregroundStyle(.orange)
                        } else {
                            Text([("Text", c.text), ("Place", c.place), ("Color", c.colour)].compactMap { n, v in v.map { String(format: "%@ %.0f", n, $0) } }
                                .joined(separator: "  ")).font(.caption).monospacedDigit()
                                .foregroundStyle(min(c.text, c.place ?? 100, c.colour ?? 100) < 70 ? .orange : .primary)
                        }
                    }
                }
                Text("Font style isn't scored. Compare it by eye.").font(.caption).foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .frame(width: 230)
    }
}

/// Decoded once per file, at thumbnail size: moving a slider redraws the page many times a second.
private struct MergeThumb: View {
    let url: URL
    @State private var image: CGImage?
    var body: some View {
        Group {
            if let image { Image(decorative: image, scale: 1).resizable() } else { Rectangle().fill(.quaternary) }
        }
        .aspectRatio(896 / 1152, contentMode: .fit).frame(maxWidth: 180)
        .clipShape(RoundedRectangle(cornerRadius: 6)).contentShape(Rectangle())
        .task(id: url) {
            let url = url
            image = await Task.detached {
                CGImageSourceCreateWithURL(url as CFURL, nil).flatMap {
                    CGImageSourceCreateThumbnailAtIndex($0, 0, [
                        kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceThumbnailMaxPixelSize: 480,
                    ] as CFDictionary)
                }
            }.value
        }
    }
}

/// One test image at full size. ← → step through the same picture from every run, keeping the zoom, so two models
/// can be flicked between; ↑ ↓ change the picture.
private struct MergeTestViewer: View {
    @Environment(\.theme) private var theme
    @Environment(AppStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    @State var run: UUID
    @State var prompt: String
    @State private var zoom = 0.0
    @State private var windowHeight = NSApp.mainWindow?.frame.height ?? 860

    private var runs: [MergeTestRun] { store.merge.tests.runs.filter { $0.has(prompt) } }

    var body: some View {
        let shown = runs.first { $0.id == run }
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(shown?.title ?? "").font(.headline).lineLimit(1).truncationMode(.middle)
                Text(MergeTestPrompt.suite.first { $0.id == prompt }?.title ?? "").foregroundStyle(.secondary)
                if let text = shown?.text[prompt] { Text(String(format: "Text %.0f%%", text)).monospacedDigit() }
                if let stray = shown?.stray?[prompt], !stray.isEmpty {
                    Text("Stray: " + stray.joined(separator: " ")).foregroundStyle(.orange).lineLimit(1)
                }
                Spacer()
                ZoomPicker(zoom: $zoom)
                if let shown {
                    Button { NSWorkspace.shared.activateFileViewerSelecting([shown.image(prompt)]) } label: { Image(systemName: "folder") }
                        .help("Show in Finder").accessibilityLabel("Show in Finder")
                }
                Button("Done") { dismiss() }.keyboardShortcut(.cancelAction)
            }
            if let shown {
                HStack(alignment: .top, spacing: 12) {
                    InspectableImage(url: shown.image(prompt), zoom: zoom)
                    if let checks = shown.checks?[prompt] { RequestList(prompt: prompt, checks: checks).tweakable("merge.tests.viewer.request") }
                }
            }
            ScrollView(.horizontal) {
                HStack(spacing: 8) {
                    ForEach(runs) { r in
                        Button { run = r.id } label: {
                            VStack(spacing: 3) {
                                MergeThumb(url: r.image(prompt)).frame(width: 72)
                                    .overlay(RoundedRectangle(cornerRadius: 6).strokeBorder(r.id == run ? theme.accent : .clear, lineWidth: 2))
                                Text(r.title).font(.caption2).lineLimit(1).truncationMode(.middle).frame(width: 84)
                            }
                        }
                        .buttonStyle(.plain).accessibilityLabel(r.title)
                    }
                }
            }
            HStack {
                Button("Previous Model") { step(-1) }.keyboardShortcut(.leftArrow, modifiers: [])
                Button("Next Model") { step(1) }.keyboardShortcut(.rightArrow, modifiers: [])
                Spacer()
                Button("Previous Picture") { picture(-1) }.keyboardShortcut(.upArrow, modifiers: [])
                Button("Next Picture") { picture(1) }.keyboardShortcut(.downArrow, modifiers: [])
            }
        }
        .padding(16)
        // A sheet can't be moved, so one taller than its window would lose its buttons.
        .frame(minWidth: 760, idealWidth: 1100, minHeight: 480, idealHeight: min(980, max(480, windowHeight - 90)))
        .tweakable("merge.tests.viewer")
    }

    private func step(_ by: Int) {
        guard let i = runs.firstIndex(where: { $0.id == run }), !runs.isEmpty else { return }
        run = runs[(i + by + runs.count) % runs.count].id
    }
    private func picture(_ by: Int) {
        guard let current = store.merge.tests.runs.first(where: { $0.id == run }) else { return }
        let all = MergeTestPrompt.suite.map(\.id).filter(current.has)
        guard let i = all.firstIndex(of: prompt) else { return }
        prompt = all[(i + by + all.count) % all.count]
    }
}
