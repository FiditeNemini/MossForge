import MossForgeCore
import MossForgeEngine
import SwiftUI
import Tweakbench

/// Merge: add models, say how much of each you want, and the ratios are worked out from the weights.
/// Models and settings on the left; what each model is and what the merge keeps of it on the right.
struct MergeView: View {
    @Environment(AppStore.self) private var store

    var body: some View {
        PersistentHSplit(key: "merge", sized: .leading, defaultWidth: 440, range: 380...720, otherMin: 420) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    modelsSection.tweakable("merge.models")
                    sftSection.tweakable("merge.sft")
                    exportSection.tweakable("merge.export")
                }
                .padding(16)
            }
            .tweakable("merge.form")
        } trailing: {
            resultPane.frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
                .tweakable("merge.result")
        }
        .onAppear { if !store.mergeIsAnalysed { store.mergeSourcesChanged() } }
        .onChange(of: store.library.dits) { _, _ in if !store.mergeIsAnalysed { store.mergeSourcesChanged() } }
        .dropDestination(for: URL.self) { urls, _ in
            guard !store.merge.isRunning else { return false }
            store.addMergeSources(urls)
            return true
        }
    }

    // MARK: form

    private var addable: [ModelItem] {
        let used = Set(store.merge.sources.map(\.url) + [store.mergeAnchor(.base), store.mergeAnchor(.sft)].compactMap { $0?.url.standardizedFileURL })
        return store.library.dits.filter { d in
            !used.contains(d.url.standardizedFileURL) && ["bf16", "fp16", "fp32"].contains { d.summary.hasSuffix($0) }
        }
    }

    private var modelsSection: some View {
        @Bindable var merge = store.merge
        return GroupBox {
            VStack(alignment: .leading, spacing: 10) {
                if merge.sources.isEmpty {
                    Text("Add full models (bf16, fp16 or fp32), or drop files here. Quantized models can't be merged this way.")
                        .font(.caption).foregroundStyle(.secondary)
                }
                ForEach($merge.sources) { $source in
                    row($source).tweakable("merge.models.row")
                    Divider()
                }
                HStack {
                    Menu("Add Model") {
                        ForEach(addable) { d in Button(d.name) { store.addMergeSources([d.url]) } }
                        if !addable.isEmpty { Divider() }
                        Button("Choose Files…") { store.pickMergeSources() }
                    }
                    .fixedSize()
                    .disabled(merge.sources.count >= SmartMergeInputs.maxModels)
                    .tweakable("merge.models.add")
                    Spacer()
                    if merge.isRunning {
                        Button("Stop") { store.cancelMerge() }
                    } else {
                        Button(store.mergeIsAnalysed ? "Analyzed" : "Analyze") { store.analyseMerge() }
                            .buttonStyle(.borderedProminent)
                            .disabled(store.mergeInputs == nil || store.mergeIsAnalysed)
                            .tweakable("merge.models.analyze")
                    }
                }
                if store.mergeAnchor(.base) == nil || store.mergeAnchor(.sft) == nil {
                    Label("Merging needs the official Base and SFT models in bf16. Get them from Models → Get Models.", systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                }
            }
        } label: { Label("Models", systemImage: "square.stack.3d.up") }
    }

    private func row(_ source: Binding<MergeDraft.Source>) -> some View {
        let s = source.wrappedValue
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(s.name).lineLimit(1).truncationMode(.middle).help(s.url.path)
                Spacer()
                Button { store.removeMergeSource(s.id) } label: { Image(systemName: "xmark.circle.fill") }
                    .buttonStyle(.plain).foregroundStyle(.secondary).disabled(store.merge.isRunning)
                    .accessibilityLabel("Remove \(s.name)")
            }
            HStack {
                if let ratio = s.manualRatio {
                    Text("Ratio").font(.callout).frame(width: 56, alignment: .leading)
                    Slider(value: Binding(get: { ratio }, set: { source.wrappedValue.manualRatio = ($0 * 100).rounded() / 100 }), in: 0...1)
                        .accessibilityLabel("Ratio of \(s.name)")
                    TextField("Ratio", value: Binding(get: { ratio }, set: { source.wrappedValue.manualRatio = min(1, max(0, $0)) }),
                        format: .number.precision(.fractionLength(2)))
                        .labelsHidden().multilineTextAlignment(.trailing).frame(width: 48)
                } else {
                    Text("Strength").font(.callout).frame(width: 56, alignment: .leading)
                    Slider(value: source.preference, in: 0...5).accessibilityLabel("Strength of \(s.name)")
                    Text(s.preference == 0 ? "Off" : String(format: "%.1f×", s.preference)).monospacedDigit().frame(width: 48, alignment: .trailing)
                }
            }
            if !store.merge.isBlend(s) {
                Toggle("Set ratio by hand", isOn: Binding(
                    get: { s.manualRatio != nil },
                    set: { source.wrappedValue.manualRatio = $0 ? store.merge.currentRatio(s) : nil }))
                    .toggleStyle(.checkbox).font(.callout)
                    .help("Use exactly this much of the model. The other ratios are worked out around it.")
                    .tweakable("merge.models.byHand")
            }
            if MergeDraft.areas.count > 1 {
                HStack {
                    ForEach(MergeDraft.areas) { area in
                        Toggle(area.title, isOn: Binding(
                            get: { source.wrappedValue.areas.contains(area.id) },
                            set: { on in if on { source.wrappedValue.areas.insert(area.id) } else { source.wrappedValue.areas.remove(area.id) } }))
                    }
                }
                .toggleStyle(.checkbox).font(.callout)
                .tweakable("merge.models.areas")
            }
        }
    }

    private var sftSection: some View {
        let merge = store.merge
        return GroupBox {
            VStack(alignment: .leading, spacing: 6) {
                Toggle("Match the models", isOn: Binding(
                    get: { merge.sftLevel == nil }, set: { merge.sftLevel = $0 ? nil : merge.automaticLevel }))
                    .tweakable("merge.sft.auto")
                HStack {
                    Text("Base")
                    Slider(value: Binding(get: { merge.level }, set: { merge.sftLevel = $0 }), in: 0...1)
                        .accessibilityLabel("SFT level")
                    Text("SFT")
                    Text(String(format: "%.0f%%", 100 * merge.level)).monospacedDigit().frame(width: 42, alignment: .trailing)
                }
                .tweakable("merge.sft.level")
                Text("Where the merge sits between the two official models. The LoRA leaves this out, so it works on either.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        } label: { Label("Base or SFT", systemImage: "slider.horizontal.3") }
    }

    private var exportSection: some View {
        GroupBox { MergeExportForm() } label: { Label("Export", systemImage: "square.and.arrow.down") }
    }

    // MARK: result

    private var resultPane: some View {
        let merge = store.merge
        return VStack(spacing: 0) {
            // Above the scrolling part: Export and Render are far down the page, their outcome must stay in view.
            if merge.progress != nil || !merge.status.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    if let p = merge.progress {
                        ProgressView(value: p.fraction) { Text(p.message).font(.callout) }.tweakable("merge.result.progress")
                    }
                    if !merge.status.isEmpty {
                        Text(merge.status).font(.callout).foregroundStyle(merge.failed ? .red : .secondary).textSelection(.enabled)
                            .tweakable("merge.result.status")
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding([.horizontal, .top], 20)
            }
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    if let stats = merge.stats, let solution = merge.solution {
                        ForEach(Array(merge.sources.enumerated()), id: \.element.id) { i, source in
                            card(i, source, stats, solution).tweakable("merge.result.card")
                        }
                        Text("Kept is estimated from the weights, not from pictures: use it to compare settings, then judge the images.")
                            .font(.caption).foregroundStyle(.secondary)
                        Divider()
                        MergeTestsView().tweakable("merge.tests")
                    } else if !merge.isRunning {
                        ContentUnavailableView(
                            "No analysis yet", systemImage: "arrow.triangle.merge",
                            description: Text("Add models and click Analyze. It reads every weight once (about 20 seconds a model); after that, strengths update instantly."))
                            .frame(maxWidth: .infinity)
                            .containerRelativeFrame(.vertical) { height, _ in max(200, height - 40) }
                    }
                }
                .padding(20)
            }
        }
    }

    private func card(_ i: Int, _ source: MergeDraft.Source, _ stats: SmartMergeStats, _ solution: SmartMergeSolution) -> some View {
        let blend = stats.isPlainBlend(i), kept = solution.kept[i]
        return GroupBox {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Text(source.name).font(.headline).lineLimit(1).truncationMode(.middle)
                    Spacer()
                    Text(String(format: "%.0f%% SFT", 100 * max(0, stats.sftShare[i]))).foregroundStyle(.secondary)
                }
                if blend {
                    Text("Only a blend of Base and SFT, with nothing learned of its own. It counts towards the Base or SFT level.")
                        .foregroundStyle(.secondary)
                } else {
                    HStack(spacing: 16) {
                        ForEach(Array(MergeDraft.areas.enumerated()), id: \.element.id) { a, area in
                            LabeledContent(MergeDraft.areas.count > 1 ? area.title : "Ratio") {
                                Text(String(format: "%.2f", solution.ratios[a][i])).monospacedDigit()
                            }
                        }
                        Spacer()
                        LabeledContent("Kept") {
                            Text(kept < 0 ? "Drowned out" : String(format: "%.0f%%", kept)).monospacedDigit()
                                .foregroundStyle(kept < 20 ? .orange : .primary)
                        }
                    }
                    if stats.energy[i] > 9 * median(stats.energy) {
                        Label("Changes far more than the others, so even a small ratio is loud." + (store.merge.sources[i].manualRatio == nil ? " To use more of it, set its ratio by hand." : ""), systemImage: "speaker.wave.3")
                            .font(.caption).foregroundStyle(.secondary)
                    }
                }
            }
            .padding(4)
        }
    }

    private func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
}

/// Name, files and the Export button: for the merge as it's set now, or for one earlier test run.
struct MergeExportForm: View {
    @Environment(AppStore.self) private var store
    var run: MergeTestRun?
    var onExport: () -> Void = {}

    var body: some View {
        @Bindable var merge = store.merge
        let mix = run == nil ? merge.tests.mix : run?.mix
        // The page's own form reports problems on Export; right after an export its name is always taken.
        let problem = run == nil ? nil : store.mergeExportProblem(run)
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Name")
                TextField("my-merge", text: $merge.name)
            }
            .tweakable("merge.export.name")
            HStack {
                Toggle("Full model", isOn: $merge.writesModel)
                Spacer()
                Picker("Precision", selection: $merge.precision) {
                    ForEach(MossExport.precisions, id: \.self) { Text(MossExport.displayName($0)).tag($0) }
                }
                .labelsHidden().fixedSize().disabled(!merge.writesModel)
            }
            .tweakable("merge.export.model")
            HStack {
                Toggle("LoRA for Base and SFT", isOn: $merge.writesLoRA)
                Spacer()
                Picker("Rank", selection: $merge.rank) { ForEach([64, 128, 256, 512], id: \.self) { Text("Rank \($0)").tag($0) } }
                    .labelsHidden().fixedSize().disabled(!merge.writesLoRA)
            }
            .tweakable("merge.export.lora")
            if merge.writesLoRA {
                caption("A LoRA is an approximation: it holds LoRA-based models well and loses part of full finetunes. The report shows how much was kept.")
            }
            Toggle("Turbo LoRA from the Turbo mix", isOn: mix == nil ? .constant(false) : $merge.writesTurbo)
                .disabled(mix == nil)
                .tweakable("merge.export.turbo")
            if let mix {
                if merge.writesTurbo {
                    caption(mix.isUsable ? "One file at strength 1: \(mix.summary)." : "Set it up first: Test Images, then choose Turbo mix.")
                }
            } else {
                caption("These test images weren't made with a Turbo mix.")
            }
            if let problem {
                Text(problem).font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                    .tweakable("merge.export.problem")
            }
            HStack {
                Spacer()
                Button("Export") {
                    store.exportMerge(run)
                    onExport()
                }
                .buttonStyle(.borderedProminent)
                .disabled(merge.isRunning || store.mergeOutputs(run).isEmpty || problem != nil)
                .tweakable("merge.export.run")
            }
        }
    }

    private func caption(_ text: String) -> some View {
        Text(text).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
    }
}
