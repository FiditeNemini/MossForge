import AppKit
import MossForgeCore
import MossForgeEngine
import SwiftUI
import Tweakbench
import UniformTypeIdentifiers

/// Models: the user's diffusion models (DiTs) and LoRAs, grouped by folder (collapsible, dragged into any
/// order — `ModelListLayout`) with a wildcard search (`ModelSearch`), and an inspector for the selected file —
/// its properties (family, Turbo recipe, default strength, notes; saved in a `.mfmeta.json` sidecar)
/// and file actions (rename, move to a subfolder, reveal, trash). Import brings in a DiT, a LoRA, an
/// all-in-one checkpoint (its DiT is extracted) or a diffusers `transformer/` folder (shards merged).
/// The VAE and text encoder are shared components and live in Settings.
struct ModelsView: View {
    @Environment(\.theme) private var theme
    @Environment(AppStore.self) private var store
    @State private var selected: String?
    @State private var status = ""
    @State private var searchText = ""
    /// Folders closed while a search is on (a search opens everything); forgotten when the text changes.
    @State private var closedInSearch = ModelListLayout()
    /// The folder being dragged, and the one it's over.
    @State private var dragged: FolderRef?
    @State private var dropTarget: FolderRef?
    @FocusState private var searchFocused: Bool
    /// `ModelListLayout`, remembered between launches.
    @AppStorage("models.listLayout") private var layoutData = Data()

    private var layout: ModelListLayout { ModelListLayout(data: layoutData) }
    private var search: ModelSearch { ModelSearch(searchText) }

    private var items: [ModelItem] { store.library.dits + store.library.loras }
    private var selectedItem: ModelItem? { items.first { $0.id == selected } }

    var body: some View {
        @Bindable var store = store
        // The inspector can be dragged wider for long paths and notes; its width is remembered.
        PersistentHSplit(key: "models", sized: .trailing, defaultWidth: 360, range: 300...760, otherMin: 380) {
            list.tweakable("models.list")
        } trailing: {
            Group {
                if let item = selectedItem {
                    ModelInspector(item: item, status: $status, onChange: { selected = $0 }).id(item.id)
                } else {
                    VStack(spacing: 6) {
                        Image(systemName: "shippingbox").font(.largeTitle).foregroundStyle(.secondary)
                        Text("Select a model or LoRA").foregroundStyle(.secondary)
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                }
            }
            .frame(maxHeight: .infinity).tweakable("models.inspector")
        }
        .sheet(item: $store.modelImportSource) { url in ImportSheet(source: url) { selected = $0 } }
        .sheet(isPresented: $store.showModelSetup) { ModelSetupSheet() }
        .onAppear { store.refreshLibrary() }
        // An imported, moved or renamed file is selected by code: open the folder it's in.
        .onChange(of: selected) { _, new in if let new { edit { $0.reveal(new) } } }
        .onChange(of: searchText) { closedInSearch = ModelListLayout() }
    }

    private func edit(_ change: (inout ModelListLayout) -> Void) {
        var new = layout
        change(&new)
        if new != layout { layoutData = new.data }
    }

    private func toggle(_ folder: String, _ kind: ModelItem.Kind) {
        if search.isEmpty { edit { $0.toggle(folder, kind: kind) } } else { closedInSearch.toggle(folder, kind: kind) }
    }

    private var list: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Your diffusion models and LoRAs. The VAE and text encoder are set in Settings.")
                    .font(.caption).foregroundStyle(.secondary)
                Spacer()
            }
            .padding(EdgeInsets(top: 10, leading: 14, bottom: 10, trailing: 14)).tweakable("models.list.header")
            if !status.isEmpty {
                Text(status).font(.caption).foregroundStyle(.secondary).padding(.horizontal, 14).padding(.bottom, 6)
            }
            searchField
                .padding(EdgeInsets(top: 0, leading: 14, bottom: 8, trailing: 14)).tweakable("models.list.search")
            List(selection: $selected) {
                section("Diffusion models", store.library.dits, .dit)
                section("LoRAs", store.library.loras, .lora)
            }
            .listStyle(.inset)
            .scrollContentBackground(.hidden)
            .overlay {
                if !search.isEmpty, !items.contains(where: search.matches) {
                    ContentUnavailableView.search(text: searchText)
                } else if search.isEmpty, items.isEmpty, !store.isScanningLibrary {
                    ContentUnavailableView {
                        Label("No models yet", systemImage: "shippingbox")
                    } description: {
                        Text("Download the Essentials to start generating, or choose a models folder you already have in Settings.")
                    } actions: {
                        Button("Get Models…") { store.showModelSetup = true }.buttonStyle(.borderedProminent)
                    }
                    .tweakable("models.list.empty")
                }
            }
        }
    }

    private var searchField: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField("Search names, folders and notes (* and ? are wildcards)", text: $searchText)
                .textFieldStyle(.plain)
                .focused($searchFocused)
                .onKeyPress(.escape) {
                    guard !searchText.isEmpty else { return .ignored }
                    searchText = ""
                    return .handled
                }
                .accessibilityLabel("Search models and LoRAs")
            if !searchText.isEmpty {
                Button { searchText = "" } label: { Image(systemName: "xmark.circle.fill") }
                    .buttonStyle(.plain).foregroundStyle(.secondary)
                    .help("Clear the search (Esc)").accessibilityLabel("Clear Search")
            }
        }
        .padding(.horizontal, 8).padding(.vertical, 5)
        .background(RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.5)))
        .help("Every word must match. * stands for any text, ? for one character: turbo*sft (⌘F)")
        .background {
            Button("Search Models") { searchFocused = true }.keyboardShortcut("f", modifiers: .command).opacity(0)
                .accessibilityHidden(true)
        }
    }

    @ViewBuilder private func section(_ title: String, _ all: [ModelItem], _ kind: ModelItem.Kind) -> some View {
        let matching = all.filter(search.matches).count
        let rows = layout.rows(all, kind: kind, search: search, closedInSearch: closedInSearch.collapsed)
        let closed = (search.isEmpty ? layout : closedInSearch).isCollapsed(ModelListLayout.wholeKind, kind: kind)
        // A search hides a section with no results.
        if search.isEmpty || matching > 0 {
            Section {
                ForEach(Array(rows.enumerated()), id: \.element.id) { i, r in
                    let folder = Self.folder(of: r)
                    Group {
                        switch r {
                        case .folder(let f):
                            folderRow(f, all, kind).tweakable("models.list.folder")
                        case .item(let item):
                            row(item).tweakable(kind == .dit ? "models.list.dit" : "models.list.lora")
                                .padding(.leading, item.folder.isEmpty ? 0 : 20)
                                .contentShape(Rectangle())
                        }
                    }
                    .tag(r.id)
                    .overlay(alignment: .top) {
                        if case .folder = r, landing(on: folder, all, kind) == false { insertionLine }
                    }
                    .overlay(alignment: .bottom) {
                        let isLast = i + 1 == rows.count || Self.folder(of: rows[i + 1]) != folder
                        if isLast, landing(on: folder, all, kind) == true { insertionLine }
                    }
                    .onDrop(of: [.plainText], delegate: FolderDrop(
                        target: FolderRef(name: folder, kind: kind), dragged: $dragged, over: $dropTarget,
                        accepts: { layout.landsAfter($0, onto: folder, items: all, kind: kind) != nil },
                        move: { name in withAnimation { edit { $0.move(name, onto: folder, items: all, kind: kind) } } }))
                }
            } header: {
                Button { toggle(ModelListLayout.wholeKind, kind) } label: {
                    HStack(spacing: 6) {
                        chevron(closed)
                        Text("\(title) · \(search.isEmpty ? "\(all.count)" : "\(matching) of \(all.count)")")
                        Spacer()
                    }
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityValue(closed ? "Collapsed" : "Expanded")
                .contextMenu { foldAll(all, kind) }
                .tweakable("models.list.section")
            }
        }
    }

    private static func folder(of row: ModelListRow) -> String {
        switch row {
        case .folder(let f): f.name
        case .item(let item): item.folder
        }
    }

    /// While a folder is dragged over `folder`: whether it would land after it (`nil`: not over it).
    private func landing(on folder: String, _ all: [ModelItem], _ kind: ModelItem.Kind) -> Bool? {
        guard let dragged, dragged.kind == kind, dropTarget == FolderRef(name: folder, kind: kind) else { return nil }
        return layout.landsAfter(dragged.name, onto: folder, items: all, kind: kind)
    }

    private var insertionLine: some View { Capsule().fill(theme.accent).frame(height: 3).allowsHitTesting(false) }

    private func chevron(_ closed: Bool) -> some View {
        Image(systemName: "chevron.right").font(.caption.weight(.semibold)).foregroundStyle(.secondary)
            .rotationEffect(.degrees(closed ? 0 : 90)).frame(width: 12)
    }

    /// A folder's header: click to collapse or expand, drag to reorder (the order is the list's, not the disk's).
    private func folderRow(_ f: ModelListRow.Folder, _ all: [ModelItem], _ kind: ModelItem.Kind) -> some View {
        let order = layout.folders(all, kind: kind)
        return HStack(spacing: 6) {
            chevron(f.isCollapsed)
            Image(systemName: "folder").foregroundStyle(.secondary).frame(width: 16)
            Text(f.name).fontWeight(.medium).lineLimit(1).truncationMode(.middle)
            Spacer()
            Text(f.matching == f.total ? "\(f.total)" : "\(f.matching) of \(f.total)")
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .padding(.vertical, 3)
        .contentShape(Rectangle())
        // `onDrag` + drop delegates rather than the list's own `onMove`, which never started next to a tap.
        .onTapGesture { toggle(f.name, kind) }
        .onDrag {
            dragged = FolderRef(name: f.name, kind: kind)
            return NSItemProvider(object: f.name as NSString)
        }
        .selectionDisabled()
        .help("Click to show or hide its files; drag to reorder")
        .accessibilityElement(children: .combine)
        .accessibilityAddTraits(.isButton)
        .accessibilityValue(f.isCollapsed ? "Collapsed" : "Expanded")
        .accessibilityAction { toggle(f.name, kind) }
        .contextMenu {
            Button("Move Up") { edit { $0.step(f.name, by: -1, items: all, kind: kind) } }.disabled(order.first == f.name)
            Button("Move Down") { edit { $0.step(f.name, by: 1, items: all, kind: kind) } }.disabled(order.last == f.name)
            Divider()
            foldAll(all, kind)
        }
    }

    @ViewBuilder private func foldAll(_ all: [ModelItem], _ kind: ModelItem.Kind) -> some View {
        let keys = Set(layout.folders(all, kind: kind).map { ModelListLayout.key($0, kind) })
        Button("Collapse All Folders") {
            if search.isEmpty { edit { $0.collapsed.formUnion(keys) } } else { closedInSearch.collapsed.formUnion(keys) }
        }
        .disabled(keys.isEmpty)
        Button("Expand All Folders") {
            if search.isEmpty { edit { $0.collapsed.subtract(keys) } } else { closedInSearch.collapsed.subtract(keys) }
        }
        .disabled(keys.isEmpty)
    }

    private func row(_ item: ModelItem) -> some View {
        HStack(spacing: 8) {
            Image(systemName: item.kind == .dit ? "cube" : item.isDistill ? "hare" : "slider.horizontal.3")
                .foregroundStyle(.secondary).frame(width: 16)
            Text(item.name).lineLimit(1).truncationMode(.middle)
            ForEach(item.sidecar.families) { Badge(text: $0.displayName) }
            if let d = item.sidecar.distill { Badge(text: "Turbo \(d.steps)", tint: .orange) }
            if let precision = item.summary.split(separator: "·").last, item.kind == .dit {
                Badge(text: precision.trimmingCharacters(in: .whitespaces), tint: .secondary)
            }
            Spacer()
            Text(ByteCountFormatter.string(fromByteCount: item.sizeBytes, countStyle: .file))
                .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
        }
        .padding(.vertical, 2)
    }

}

extension AppStore {
    /// Toolbar → Import…: pick a file or folder, then the Import sheet on the Models screen takes over.
    func pickModelImport() {
        let panel = NSOpenPanel()
        panel.message = "Choose a .safetensors DiT, checkpoint or LoRA — or a diffusers transformer/ folder"
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url { modelImportSource = url }
    }
}

/// A folder in the Models list.
private struct FolderRef: Equatable {
    var name: String
    var kind: ModelItem.Kind
}

/// Drops a dragged folder header on another folder (its header or files) of the same kind.
private struct FolderDrop: DropDelegate {
    let target: FolderRef
    @Binding var dragged: FolderRef?
    @Binding var over: FolderRef?
    let accepts: (String) -> Bool
    let move: (String) -> Void

    func validateDrop(info: DropInfo) -> Bool { dragged.map { $0.kind == target.kind && accepts($0.name) } ?? false }
    func dropEntered(info: DropInfo) { over = target }
    func dropExited(info: DropInfo) { if over == target { over = nil } }
    func dropUpdated(info: DropInfo) -> DropProposal? { DropProposal(operation: .move) }
    func performDrop(info: DropInfo) -> Bool {
        defer { dragged = nil; over = nil }
        guard let dragged, validateDrop(info: info) else { return false }
        move(dragged.name)
        return true
    }
}

/// A small capsule label.
struct Badge: View {
    @Environment(\.theme) private var theme
    let text: String
    /// `nil` = the theme's accent.
    var tint: Color?
    var body: some View {
        let tint = tint ?? theme.accent
        Text(text).font(.caption2.weight(.medium))
            .padding(.horizontal, 6).padding(.vertical, 1)
            .background(Capsule().fill(tint.opacity(0.18)))
            .foregroundStyle(tint)
    }
}

// MARK: - Inspector

private struct ModelInspector: View {
    @Environment(AppStore.self) private var store
    let item: ModelItem
    @Binding var status: String
    /// Called with the item's new id after a rename / move.
    let onChange: (String?) -> Void

    @State private var sidecar: ModelSidecar
    @State private var name: String
    @State private var newFolder = ""
    @State private var askingFolder = false
    @State private var confirmTrash = false
    @State private var tool: ModelToolSheet.Mode?
    /// Set while the inspector itself reloads `sidecar` (reset), so that change isn't saved back.
    @State private var reloading = false

    init(item: ModelItem, status: Binding<String>, onChange: @escaping (String?) -> Void) {
        self.item = item
        _status = status
        self.onChange = onChange
        _sidecar = State(initialValue: item.sidecar)
        _name = State(initialValue: item.name)
    }

    private var models: URL { store.settings.modelsDirectory }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                header.tweakable("models.inspector.header")
                GroupBox("Properties") { properties.frame(maxWidth: .infinity, alignment: .leading) }
                    .tweakable("models.inspector.properties")
                if item.kind == .lora, sidecar.distill != nil {
                    GroupBox("Turbo recipe") { recipe.frame(maxWidth: .infinity, alignment: .leading) }
                        .tweakable("models.inspector.recipe")
                }
                if item.kind == .dit {
                    GroupBox("Tools") {
                        VStack(alignment: .leading, spacing: 6) {
                            FlowLayout(spacing: 6) {
                                Button("Convert…") { tool = .convert }
                                Button("Fuse LoRAs…") { tool = .fuse }
                                Button("Merge…") { tool = .merge }
                                Button("Extract LoRA…") { tool = .extract }
                                    .help("Save what this finetune changed as a LoRA on the official model, so the big file can go.")
                                    .tweakable("models.inspector.tools.extract")
                            }
                            .controlSize(.small)
                            .disabled(store.isRunningTool)
                            if let p = store.toolProgress {
                                ProgressView(value: p.fraction) { Text(p.message).font(.caption) }
                            }
                            if let d = sidecar.distill {
                                Text("Turbo built in: \(d.steps) steps, \(d.route.displayName), CFG 1.").font(.caption).foregroundStyle(.secondary)
                            }
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .tweakable("models.inspector.tools")
                }
                GroupBox("File") { fileActions.frame(maxWidth: .infinity, alignment: .leading) }
                    .tweakable("models.inspector.file")
            }
            .padding(14)
        }
        .onChange(of: sidecar) { _, new in
            if reloading { reloading = false } else { save(new) }
        }
        .confirmationDialog("Move “\(item.name)” to the Trash?", isPresented: $confirmTrash) {
            Button("Move to Trash", role: .destructive) { trash() }
            Button("Cancel", role: .cancel) {}
        } message: {
            let extras = store.library.supportingFiles(of: item).map(\.lastPathComponent)
            Text(extras.isEmpty ? "Its settings go too. Recoverable from the Trash." : "Its settings and \(extras.joined(separator: ", ")) go too. Recoverable from the Trash.")
        }
        .sheet(item: $tool) { mode in ModelToolSheet(dit: item, mode: mode) { onChange($0) } }
        .alert("New folder", isPresented: $askingFolder) {
            TextField("folder name", text: $newFolder)
            Button("Move") { move(to: (item.folder.isEmpty ? "" : item.folder + "/") + newFolder) }
            Button("Cancel", role: .cancel) {}
        } message: {
            Text("Created inside \(item.kind == .dit ? "diffusion_models" : "lora")/\(item.folder.isEmpty ? "" : item.folder + "/")")
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(item.name).font(.headline).textSelection(.enabled)
            Text(item.relativePath).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
            HStack {
                Text(item.summary)
                Spacer()
                Text(ByteCountFormatter.string(fromByteCount: item.sizeBytes, countStyle: .file))
            }
            .font(.caption).foregroundStyle(.secondary)
        }
    }

    @ViewBuilder private var properties: some View {
        VStack(alignment: .leading, spacing: 8) {
            if item.kind == .dit {
                Picker("Family", selection: Binding(
                    get: { sidecar.families }, set: { sidecar.families = $0 })
                ) {
                    ForEach([[MossFamily.sft], [.base], [.sft, .base]], id: \.self) {
                        Text(ModelSidecar(families: $0).familyLabel).tag($0)
                    }
                }
                .pickerStyle(.segmented)
                .tweakable("models.inspector.family")
                Text("Which MOSS-Image family this DiT is (finetunes keep their parent's; a merge between the two is Base + SFT). Generate uses it to offer matching Turbo LoRAs and LoRAs.")
                    .font(.caption2).foregroundStyle(.secondary)
            } else {
                HStack {
                    Text("Works with")
                    ForEach(MossFamily.allCases) { f in
                        Toggle(f.displayName, isOn: Binding(
                            get: { sidecar.supports(f) },
                            set: { on in sidecar.families = on ? sidecar.families + [f] : sidecar.families.filter { $0 != f } }))
                    }
                }
                .tweakable("models.inspector.worksWith")
                Toggle("Turbo — a few-step distillation LoRA", isOn: Binding(
                    get: { sidecar.distill != nil },
                    set: { sidecar.distill = $0 ? (sidecar.distill ?? DistillInfo(steps: 8, route: .flow)) : nil }))
                    .tweakable("models.inspector.turbo")
                if sidecar.distill == nil {
                    HStack {
                        Text("Default strength")
                        TextField("1.0", value: Binding(get: { sidecar.strength ?? 1 }, set: { sidecar.strength = $0 }), format: .number)
                            .frame(width: 60)
                    }
                    .tweakable("models.inspector.strength")
                    strengthRangeFields
                }
            }
            TextField("Source (URL)", text: Binding(get: { sidecar.source ?? "" }, set: { sidecar.source = $0.isEmpty ? nil : $0 }))
                .tweakable("models.inspector.source")
            ProseEditor(
                text: Binding(get: { sidecar.notes ?? "" }, set: { sidecar.notes = $0.isEmpty ? nil : $0 }),
                placeholder: "Notes",
                sizing: .resizable(key: "models.notes", default: ProseEditor.height(lines: 3), range: 30...400))
                .tweakable("models.inspector.notes")
            HStack {
                Text(item.hasSavedSidecar ? "Saved beside the file (.mfmeta.json)." : "Guessed from the file name — edits are saved beside it.")
                    .font(.caption2).foregroundStyle(.secondary)
                Spacer()
                if item.hasSavedSidecar {
                    Button("Reset to Auto") { resetSidecar() }.controlSize(.small)
                }
            }
        }
    }

    @ViewBuilder private var recipe: some View {
        let siblings = siblingFiles
        VStack(alignment: .leading, spacing: 8) {
            Stepper("Steps: \(sidecar.distill?.steps ?? 8)", value: Binding(
                get: { sidecar.distill?.steps ?? 8 }, set: { sidecar.distill?.steps = $0 }), in: 1...16)
                .tweakable("models.inspector.recipe.steps")
            Picker("Sampler", selection: Binding(get: { sidecar.distill?.route ?? .flow }, set: { sidecar.distill?.route = $0 })) {
                ForEach(DistillRoute.allCases) { Text($0.displayName).tag($0) }
            }
            .tweakable("models.inspector.recipe.sampler")
            if sidecar.distill?.route == .dataSpace {
                adapterPicker("Data space", siblings, \.dataSpace)
                adapterPicker("Time embedding", siblings, \.timeEmbedding)
                if store.library.supportingFiles(of: item).count < 2 && item.hasSavedSidecar {
                    Label("Pick both adapter files (they sit beside the LoRA).", systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.orange)
                }
            } else {
                Picker("Scheduler", selection: Binding(
                    get: { sidecar.distill?.schedule ?? .official }, set: { sidecar.distill?.schedule = $0 == .official ? nil : $0 })
                ) {
                    ForEach(MossScheduleKind.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .tweakable("models.inspector.recipe.scheduler")
                Stepper("Shift: \(sidecar.distill?.shift ?? 5, specifier: "%.0f")", value: Binding(
                    get: { sidecar.distill?.shift ?? 5 }, set: { sidecar.distill?.shift = $0 }), in: 1...20)
                    .tweakable("models.inspector.recipe.shift")
                Text("Runs on the stock flow-Euler sampler at CFG 1. Two-step Turbos need Simple and shift 10.")
                    .font(.caption2).foregroundStyle(.secondary)
            }
        }
    }

    private func adapterPicker(_ title: String, _ files: [String], _ key: WritableKeyPath<DistillInfo, String?>) -> some View {
        Picker(title, selection: Binding(
            get: { sidecar.distill?[keyPath: key] ?? "" },
            set: { sidecar.distill?[keyPath: key] = $0.isEmpty ? nil : $0 })
        ) {
            Text("None").tag("")
            ForEach(files, id: \.self) { Text($0).tag($0) }
        }
    }

    /// Non-LoRA `.safetensors` beside the item (adapter candidates).
    private var siblingFiles: [String] {
        let dir = item.url.deletingLastPathComponent()
        let files = (try? FileManager.default.contentsOfDirectory(atPath: dir.path)) ?? []
        let loras = Set(store.library.loras.map(\.url.lastPathComponent))
        return files.filter { $0.hasSuffix(".safetensors") && !loras.contains($0) }.sorted()
    }

    @ViewBuilder private var fileActions: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                TextField("Name", text: $name).onSubmit(rename)
                Button("Rename", action: rename).disabled(name == item.name || name.isEmpty)
            }
            .tweakable("models.inspector.file.name")
            HStack {
                Text("Folder")
                Menu(item.folder.isEmpty ? "(top level)" : item.folder) {
                    ForEach(ModelLibrary.subfolders(item.kind, models: models), id: \.self) { f in
                        Button(f.isEmpty ? "(top level)" : f) { move(to: f) }.disabled(f == item.folder)
                    }
                    Divider()
                    Button("New Folder…") { newFolder = ""; askingFolder = true }
                }
                .fixedSize()
            }
            .tweakable("models.inspector.file.folder")
            if item.kind == .lora, !store.library.supportingFiles(of: item).isEmpty {
                Text("Moves with: " + store.library.supportingFiles(of: item).map(\.lastPathComponent).joined(separator: ", "))
                    .font(.caption2).foregroundStyle(.secondary)
            }
            HStack {
                Button { NSWorkspace.shared.activateFileViewerSelecting([item.url]) } label: { Label("Reveal", systemImage: "folder") }
                Spacer()
                Button(role: .destructive) { confirmTrash = true } label: { Label("Move to Trash…", systemImage: "trash") }
            }
            .tweakable("models.inspector.file.actions")
        }
    }

    /// Generate's strength slider span for this LoRA (±2 unless set; a trained slider's header fills it).
    private var strengthRangeFields: some View {
        let range = sidecar.sliderRange
        let bound = { (keyPath: WritableKeyPath<SliderRange, Double>) in
            Binding<Double>(
                get: { range[keyPath: keyPath] },
                set: { v in
                    var r = sidecar.strengthRange ?? range
                    r[keyPath: keyPath] = v
                    sidecar.strengthRange = r
                })
        }
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Slider range")
                TextField("-2", value: bound(\.min), format: .number)
                    .frame(width: 60).tweakable("models.inspector.strengthRange.min")
                Text("to")
                TextField("2", value: bound(\.max), format: .number)
                    .frame(width: 60).tweakable("models.inspector.strengthRange.max")
            }
            Text(sidecar.strengthRange.map { $0.isValid ? "Generate's strength slider spans this range." : "The range must include 0 — Generate uses −2 to 2 until it does." }
                 ?? "Generate's strength slider spans −2 to 2. Widen it for LoRAs made for bigger weights (e.g. −10 to 10).")
                .font(.caption2).foregroundStyle(.secondary)
        }
        .tweakable("models.inspector.strengthRange")
    }

    // MARK: actions

    private func save(_ s: ModelSidecar) {
        do {
            try s.write(for: item.url)
            store.refreshLibrary()
        } catch { status = error.localizedDescription }
    }

    private func resetSidecar() {
        try? FileManager.default.removeItem(at: ModelSidecar.url(for: item.url))
        let auto = ModelSidecar.detected(for: item.url, isLoRA: item.kind == .lora)
        if auto != sidecar {
            reloading = true
            sidecar = auto
        }
        store.refreshLibrary()
        status = "\(item.name): back to the defaults guessed from its name."
    }

    private func rename() {
        do {
            let url = try ModelLibrary.rename(item.url, to: name, models: models)
            done("Renamed to \(url.lastPathComponent).", url)
        } catch { status = error.localizedDescription }
    }

    private func move(to folder: String) {
        do {
            let url = try ModelLibrary.move(item.url, toSubfolder: folder, models: models)
            done("Moved \(item.name) to \(folder.isEmpty ? "the top level" : folder).", url)
        } catch { status = error.localizedDescription }
    }

    private func trash() {
        do {
            try ModelLibrary.trash(item.url, models: models)
            done("Moved \(item.name) to the Trash.", nil)
        } catch { status = error.localizedDescription }
    }

    private func done(_ message: String, _ url: URL?) {
        status = message
        let root = item.kind == .dit ? ModelLibrary.ditFolder : ModelLibrary.loraFolder
        onChange(url.map { root + "/" + ModelLibrary.relativePath($0, in: models.appendingPathComponent(root)) })
        store.refreshLibrary()
    }
}

// MARK: - Import

private struct ImportSheet: View {
    @Environment(AppStore.self) private var store
    @Environment(\.dismiss) private var dismiss
    let source: URL
    let onImported: (String) -> Void

    @State private var detected: Detected = .scanning
    @State private var kind: ModelItem.Kind = .lora
    @State private var folder = ""
    @State private var name = ""
    @State private var move = true
    @State private var progress: Double?
    @State private var error = ""

    enum Detected: Equatable {
        case scanning, dit, lora, checkpoint(vae: Bool, te: Bool), diffusers, unknown(String)
    }

    private var models: URL { store.settings.modelsDirectory }
    /// Extraction and shard merging write a new file and leave the source alone.
    private var writesNewFile: Bool {
        switch detected {
        case .checkpoint, .diffusers: true
        default: false
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Import").font(.title2.bold())
            Text(source.path).font(.caption).foregroundStyle(.secondary).lineLimit(2).truncationMode(.middle)
            Text(description).font(.callout)
            if case .unknown = detected {} else if detected != .scanning {
                Picker("Import as", selection: $kind) {
                    Text("Diffusion model (DiT)").tag(ModelItem.Kind.dit)
                    Text("LoRA").tag(ModelItem.Kind.lora)
                }
                .pickerStyle(.segmented)
                .disabled(writesNewFile)
                HStack {
                    Text("Folder")
                    TextField(kind == .dit ? "diffusion_models/…" : "lora/… e.g. akhaliq", text: $folder)
                    Menu("") {
                        ForEach(ModelLibrary.subfolders(kind, models: models), id: \.self) { f in
                            Button(f.isEmpty ? "(top level)" : f) { folder = f }
                        }
                    }
                    .fixedSize()
                }
                HStack {
                    Text("Name")
                    TextField("file name", text: $name)
                    Text(".safetensors").foregroundStyle(.secondary)
                }
                if writesNewFile {
                    Text("A new file is written; the source stays where it is.").font(.caption).foregroundStyle(.secondary)
                } else {
                    Picker("", selection: $move) {
                        Text("Move").tag(true)
                        Text("Copy").tag(false)
                    }
                    .pickerStyle(.segmented).labelsHidden().frame(width: 160)
                }
            }
            if let progress { ProgressView(value: progress) }
            if !error.isEmpty { Text(error).font(.caption).foregroundStyle(.red) }
            HStack {
                Spacer()
                Button("Cancel") { dismiss() }.keyboardShortcut(.cancelAction).disabled(progress != nil)
                Button("Import") { run() }
                    .buttonStyle(.borderedProminent).keyboardShortcut(.defaultAction)
                    .disabled(progress != nil || name.isEmpty || detected == .scanning || { if case .unknown = detected { return true }; return false }())
            }
        }
        .padding(20)
        .frame(width: 480)
        .task { await detect() }
    }

    private var description: String {
        switch detected {
        case .scanning: "Reading the header…"
        case .dit: "A MOSS-Image diffusion model."
        case .lora: "A LoRA."
        case .checkpoint(let vae, let te):
            "An all-in-one checkpoint" + (vae || te ? " (with \([vae ? "VAE" : nil, te ? "text encoder" : nil].compactMap { $0 }.joined(separator: " + ")) baked in)" : "")
                + ". Its DiT will be extracted into diffusion_models."
        case .diffusers: "A diffusers transformer folder. Its shards will be merged into one file."
        case .unknown(let why): why
        }
    }

    private func detect() async {
        let url = source
        let result: (Detected, String) = await Task.detached {
            var isDir: ObjCBool = false
            FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir)
            if isDir.boolValue || url.lastPathComponent.hasSuffix(".index.json") {
                let stem = url.lastPathComponent == "transformer" ? url.deletingLastPathComponent().lastPathComponent : url.deletingPathExtension().lastPathComponent
                return (.diffusers, stem)
            }
            let stem = url.deletingPathExtension().lastPathComponent
            switch (try? MossInspector.inspect(url)) ?? .unknown {
            case .dit: return (.dit, stem)
            case .lora: return (.lora, stem)
            default:
                if let names = try? SafetensorsHeader.readEntries(from: url).entries.keys.map({ $0 }),
                    let plan = CheckpointExtract.plan(tensorNames: names)
                {
                    return (.checkpoint(vae: plan.hasVAE, te: plan.hasTextEncoder), stem)
                }
                return (.unknown("Not a MOSS-Image DiT, checkpoint or LoRA. (VAE and text encoder files are set in Settings.)"), stem)
            }
        }.value
        detected = result.0
        name = result.1
        kind = result.0 == .lora ? .lora : .dit
    }

    private func run() {
        let (src, kind, folder, name, move, models) = (source, kind, folder, name, move, models)
        progress = 0
        error = ""
        Task {
            do {
                let url = try await Task.detached {
                    try ModelLibrary.importFile(src, as: kind, subfolder: folder, models: models, move: move, name: name) { f in
                        Task { @MainActor in progress = f }
                    }
                }.value
                let root = kind == .dit ? ModelLibrary.ditFolder : ModelLibrary.loraFolder
                store.refreshLibrary()
                onImported(root + "/" + ModelLibrary.relativePath(url, in: models.appendingPathComponent(root)))
                dismiss()
            } catch {
                self.error = error.localizedDescription
                progress = nil
            }
        }
    }
}
