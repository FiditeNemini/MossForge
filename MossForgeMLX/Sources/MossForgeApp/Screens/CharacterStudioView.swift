import AppKit
import MossForgeCore
import MossForgeEngine
import SwiftUI
import Tweakbench

// No reference-photo
// well (text-only for now), MOSS pixel budgets instead of long side + steps (Generate's model and Turbo
// set the sampling), gallery URLs, and `ImageItemMenu` on the rows.

/// Character Studio: build a character-LoRA dataset in one go. Each seed-prompt row (one per framing,
/// close-up to full body) is enhanced into several prompts — each asking for a different camera angle —
/// and each prompt renders with its own seed. Results land in a gallery collection whose prompts are
/// the training captions, ready to cull and export as png + txt pairs with the trigger word.
struct CharacterStudioView: View {
    @Environment(AppStore.self) private var store
    @State private var upscaling: URL?
    @State private var gettingModels = false

    var body: some View {
        @Bindable var store = store
        return PersistentHSplit(key: "character", sized: .leading, defaultWidth: 440, range: 360...620, otherMin: 420) {
            form.tweakable("character.form")
        } trailing: {
            results.frame(maxWidth: .infinity, maxHeight: .infinity).tweakable("character.results")
        }
        .sheet(item: $upscaling) { UpscaleSheet(url: $0) }
        .sheet(isPresented: $gettingModels) { ModelSetupSheet() }
        .sheet(item: $store.characterExport) { DatasetExportSheet(job: $0) }
        // An edit LoRA added in Finder shows up on opening the page or coming back to the app.
        .onAppear { store.refreshLibrary() }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in store.refreshLibrary() }
    }

    // MARK: Form

    private var form: some View {
        @Bindable var store = store
        return ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                GroupBox {
                    VStack(alignment: .leading, spacing: 8) {
                        HStack(spacing: 8) {
                            field("Name (gallery collection)") { TextField("e.g. Mara", text: $store.character.name).tweakable("character.name") }
                            field("Trigger word") { TextField("e.g. mra woman", text: $store.character.trigger).tweakable("character.trigger") }
                        }
                        field("Description") {
                            ProseEditor(
                                text: $store.character.description,
                                placeholder: "a woman in her thirties with short red hair, freckles and green eyes",
                                sizing: .resizable(key: "character.description", default: ProseEditor.height(lines: 3), range: 30...400)
                            ).tweakable("character.description")
                        }
                        HStack(alignment: .top) {
                            Text("Written into every prompt word for word, and left out of the training captions so the trigger word "
                                + "learns the look. Describe what never changes: eye and hair colour, skin, build, age.")
                                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 6)
                            if store.characterDescribing { ProgressView().controlSize(.small) }
                            Button { store.describeCharacterFromPhoto() } label: { Label("Describe from Photo", systemImage: "eye") }
                                .controlSize(.small)
                                .disabled(store.character.references.isEmpty || store.characterDescribing || store.characterRunning
                                    || !store.engine.capabilities.contains(.captioning))
                                .help(store.character.references.isEmpty
                                    ? "Add a face or body photo first"
                                    : "Qwen3.5 reads the face photo (the body photo if that is the only one) and writes the lasting traits — not clothes, setting or hairstyle")
                                .tweakable("character.describe")
                        }
                        referencePhotos.tweakable("character.reference")
                    }
                    .textFieldStyle(.roundedBorder)
                } label: { Label("Character", systemImage: "person.crop.square") }
                .tweakable("character.identity")

                GroupBox {
                    VStack(alignment: .leading, spacing: 8) {
                        Text("One row per framing. Each row is enhanced into "
                            + (store.character.variations == 1 ? "one prompt" : "\(store.character.variations) prompts, each from a different camera angle")
                            + ", then rendered with its own seed. Vary outfits "
                            + "and settings across rows so the LoRA learns the person, not the clothes.")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        ForEach($store.character.seeds) { $seed in
                            HStack(alignment: .top, spacing: 6) {
                                Picker("", selection: $seed.shot) {
                                    ForEach(CharacterShot.allCases) { Text($0.title).tag($0) }
                                }
                                .labelsHidden().frame(width: 130).tweakable("character.seed.shot")
                                ProseEditor(text: $seed.prompt, placeholder: "scenario", sizing: .growing(lines: 1...4))
                                    .tweakable("character.seed.prompt")
                                Button { store.character.seeds.removeAll { $0.id == seed.id } } label: {
                                    Image(systemName: "minus.circle")
                                }
                                .buttonStyle(.borderless).foregroundStyle(.secondary)
                                .disabled(store.character.seeds.count <= 1)
                            }
                            .tweakable("character.seed.row")
                        }
                        HStack {
                            Button { store.character.seeds.append(CharacterSeed(shot: .fullBody, prompt: "")) } label: {
                                Label("Add Row", systemImage: "plus")
                            }
                            Spacer()
                            Button("Reset to Defaults") { store.character.seeds = CharacterDatasetPlan.defaultSeeds }
                                .buttonStyle(.link).font(.caption)
                        }
                        .tweakable("character.seeds.buttons")
                    }
                } label: { Label("Seed prompts", systemImage: "list.bullet.rectangle") }
                .tweakable("character.seeds")

                GroupBox {
                    VStack(alignment: .leading, spacing: 8) {
                        Stepper(value: $store.character.variations, in: CharacterDatasetPlan.variationRange) {
                            Text("Variations per row: \(store.character.variations)")
                        }
                        .tweakable("character.output.variations")
                        Picker("Size", selection: $store.character.pixels) {
                            ForEach(CharacterStudioDraft.pixelChoices, id: \.self) { Text(String(format: "%.1f MP", Double($0) / 1_048_576)).tag($0) }
                        }
                        .pickerStyle(.segmented)
                        .tweakable("character.output.size")
                        Text("Close shots are 1:1, body and action shots 2:3. Full-body faces are small: 1.5–2 MP keeps "
                            + "them sharper (slower).")
                            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        VStack(alignment: .leading, spacing: 2) {
                            Text("From Generate").font(.caption.weight(.semibold))
                            Text(store.characterRecipe).font(.caption).foregroundStyle(.secondary)
                                .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                        }
                        .help("The model, Turbo, steps and LoRAs set on the Generate page. Change them there.")
                        .tweakable("character.output.recipe")
                    }
                } label: { Label("Output", systemImage: "photo.stack") }
                .tweakable("character.output")

                summary.tweakable("character.summary")
            }
            .padding(16)
        }
    }

    private var summary: some View {
        let n = store.character.plannedCount
        let keep = CharacterDatasetPlan.recommendedKeep
        return VStack(alignment: .leading, spacing: 2) {
            Text("\(n) image\(n == 1 ? "" : "s") planned").font(.headline)
            Text("Character LoRAs train best on about \(keep.lowerBound)–\(keep.upperBound) varied images "
                + "(15 at the least). Generate a few more than that and keep the ones that look most alike.")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if n < keep.lowerBound {
                Text("Fewer than \(keep.lowerBound) — add rows or variations for a full pool.")
                    .font(.caption).foregroundStyle(.orange)
            }
        }
    }

    /// The screen's action bar, bottom right like Generate and Train: status / progress on the left,
    /// Write Prompts, then Cancel or the main Build button (⌘↩).
    private var actions: some View {
        HStack(spacing: 8) {
            if store.characterRunning {
                ProgressView(value: store.characterProgress).frame(maxWidth: 220)
            }
            Text(store.characterStatus).font(.callout).foregroundStyle(.secondary).textSelection(.enabled).lineLimit(2)
            Spacer()
            if store.characterRunning {
                Button("Cancel", role: .cancel, action: store.cancelCharacter)
                    .keyboardShortcut(".", modifiers: [.command])
            } else {
                Button { store.writeCharacterPrompts() } label: { Label("Write Prompts", systemImage: "wand.and.stars") }
                    .help("Enhance every seed prompt into its variations, so you can read and edit them first.")
                Button { store.generateCharacterDataset() } label: { Label(generateLabel, systemImage: "sparkles").frame(minWidth: 110) }
                    .buttonStyle(.borderedProminent)
                    .keyboardShortcut(.return, modifiers: [.command])
            }
        }
        .disabled(!store.hasModels || store.character.plannedCount == 0 || (!store.characterRunning && store.isGenerating))
    }

    private var generateLabel: String {
        let remaining = store.characterRows.filter { ![.done, .removed].contains($0.state) }.count
        if store.characterRows.isEmpty { return "Build \(store.character.plannedCount) Images" }
        return remaining == 0 ? "All Done" : "Generate \(remaining) Images"
    }

    // MARK: Results

    private var results: some View {
        @Bindable var store = store
        let rows = store.characterRows
        return VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("Dataset").font(.headline)
                if !rows.isEmpty {
                    Text("\(rows.filter { $0.state == .done }.count) / \(rows.filter { $0.state != .removed }.count)")
                        .font(.caption).padding(.horizontal, 7).padding(.vertical, 2)
                        .background(.quaternary, in: Capsule())
                }
                Spacer()
                if !rows.isEmpty, !store.characterRunning {
                    Button("Clear Plan") { store.characterRows = [] }.buttonStyle(.link).font(.caption)
                }
            }
            .padding(14).tweakable("character.results.header")
            Divider()
            if rows.isEmpty {
                ContentUnavailableView(
                    "No dataset yet", systemImage: "person.2.crop.square.stack",
                    description: Text(store.hasModels
                        ? "Write Prompts to preview them, or Build to write and render in one go."
                        : "Models are missing. Use Get Models on the Models page first."))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        ForEach($store.characterRows) { $row in rowView($row).tweakable("character.results.row") }
                    }
                    .padding(14)
                }
            }
            Divider()
            actions.padding(16).tweakable("character.actions")
        }
    }

    private func rowView(_ row: Binding<CharacterRow>) -> some View {
        let r = row.wrappedValue
        let image = r.imageURL.flatMap { FileManager.default.fileExists(atPath: $0.path) ? NSImage(contentsOf: $0) : nil }
        let editable = !store.characterRunning && ![.done, .removed].contains(r.state)
        return HStack(alignment: .top, spacing: 10) {
            ZStack {
                RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.5))
                if let image {
                    Image(nsImage: image).resizable().interpolation(.medium).aspectRatio(contentMode: .fit)
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else {
                    switch r.state {
                    case .enhancing, .generating: ProgressView().controlSize(.small)
                    case .failed: Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange)
                    case .removed, .done: Label("Deleted", systemImage: "trash").font(.caption2).foregroundStyle(.tertiary)
                    default: Image(systemName: "photo").foregroundStyle(.tertiary)
                    }
                }
            }
            .frame(width: 96, height: 96).tweakable("character.results.thumbnail")
            .contextMenu {
                if let url = r.imageURL, image != nil {
                    ImageItemMenu(url: url, onUpscale: { upscaling = $0 }, onDelete: store.deleteCharacterImage)
                }
            }
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 6) {
                    Text(r.job.shot.title).font(.caption.bold())
                    Text(CharacterDatasetPlan.angles[r.job.variation]).font(.caption).foregroundStyle(.secondary)
                    Spacer()
                    if ![.done, .removed].contains(r.state), let reference = store.character.references.choice(for: r.job.shot) {
                        Text(reference.slot.title).font(.caption2).foregroundStyle(.tertiary)
                            .help("The reference photo this image will use")
                            .tweakable("character.results.reference")
                    }
                    Text("seed \(String(r.job.seed))").font(.caption2.monospacedDigit()).foregroundStyle(.tertiary)
                }
                if editable {
                    ProseEditor(text: row.prompt, placeholder: "prompt (written by the enhancer)", font: .caption, sizing: .growing(lines: 2...6))
                        .tweakable("character.results.prompt")
                        .onChange(of: row.wrappedValue.prompt) { _, new in
                            if row.wrappedValue.state == .pending, !new.isEmpty { row.wrappedValue.state = .ready }
                        }
                } else {
                    Text(r.prompt.isEmpty ? "…" : r.prompt).font(.caption).foregroundStyle(.secondary)
                        .lineLimit(5).textSelection(.enabled)
                }
            }
        }
        .opacity(image == nil && [.done, .removed].contains(r.state) ? 0.45 : 1)
    }

    // MARK: Helpers

    private func field<Content: View>(_ title: String, @ViewBuilder _ content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            Text(title).font(.caption).foregroundStyle(.secondary)
            content()
        }
    }
}

extension CharacterStudioView {
    /// A photo of the character, restaged in every row by an edit LoRA — far less drift than the
    /// description alone. Drop it here or choose one.
    private var referencePhotos: some View {
        let photos = store.character.references
        return VStack(alignment: .leading, spacing: 6) {
            Text("Reference photos (optional)").font(.caption.weight(.semibold))
            HStack(alignment: .top, spacing: 14) {
                photoWell(.face, "Close-up, head & shoulders and waist-up shots").tweakable("character.reference.face")
                photoWell(.body, "Knee-up, full-body and action shots").tweakable("character.reference.body")
            }
            .fixedSize(horizontal: false, vertical: true)  // both wells as tall as the taller one: Remove lines up
            if photos.isEmpty {
                Text("Without one, the description alone keeps the character consistent — expect some drift and keep the images that look most alike.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            } else if let lora = store.characterEditLoRA {
                Text((photos.face != nil && photos.body != nil
                    ? "Each image restages the photo that suits its shot"
                    : "With one photo, every image restages it")
                    + " through \(lora.deletingPathExtension().lastPathComponent); captions stay the row prompts.")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if let note = store.characterEditLoRANote {
                    Text(note).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                        .tweakable("character.reference.familyNote")
                }
                HStack(spacing: 6) {
                    Text("Strength").font(.caption).foregroundStyle(.secondary)
                    Slider(value: Binding(get: { store.character.referenceStrength ?? 1 }, set: { store.character.referenceStrength = $0 }),
                           in: 0.4...1, step: 0.05)
                        .frame(width: 140)
                        .help("Auto uses 1.0, and 0.9 for action shots. Lower it if the photo's background or clothes show up; below about 0.9 the likeness fades.")
                        .tweakable("character.reference.strength")
                    if let strength = store.character.referenceStrength {
                        Text(String(format: "%.2f", strength)).font(.caption).monospacedDigit()
                        Button("Auto") { store.character.referenceStrength = nil }
                            .buttonStyle(.borderless).font(.caption)
                            .help("Use the measured strength for each shot.")
                            .tweakable("character.reference.strength.auto")
                    } else {
                        Text("Auto").font(.caption).foregroundStyle(.secondary)
                    }
                }
            } else {
                Label("Reference photos need an edit LoRA. Get Models has one.", systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                Button("Get Models…") { gettingModels = true }.controlSize(.small)
                    .tweakable("character.reference.getModels")
            }
        }
    }

    /// One reference photo: a drop / click well, what it is for, and Remove when it is set.
    private func photoWell(_ slot: CharacterReferenceSlot, _ shots: String) -> some View {
        HStack(alignment: .top, spacing: 8) {
            ZStack {
                RoundedRectangle(cornerRadius: 6).fill(.quaternary.opacity(0.5))
                if let url = store.character.references[slot], let image = NSImage(contentsOf: url) {
                    Image(nsImage: image).resizable().aspectRatio(contentMode: .fill)
                        .frame(width: 80, height: 80, alignment: .top)  // a tall body photo keeps the head
                        .clipShape(RoundedRectangle(cornerRadius: 6))
                } else {
                    RoundedRectangle(cornerRadius: 6).strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [4])).foregroundStyle(.secondary)
                    VStack(spacing: 2) {
                        Image(systemName: slot == .face ? "person.crop.square" : "figure.stand")
                        Text("Drop or\nclick").font(.caption2).multilineTextAlignment(.center)
                    }.foregroundStyle(.secondary)
                }
            }
            .frame(width: 80, height: 80)
            .contentShape(Rectangle())
            .onTapGesture { chooseReference(slot) }
            .dropDestination(for: URL.self) { urls, _ in
                guard let url = urls.first else { return false }
                store.character.references[slot] = url
                return true
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(slot.title)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { chooseReference(slot) }
            VStack(alignment: .leading, spacing: 4) {
                Text(slot.title).font(.caption.weight(.medium))
                Text(shots).font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 0)
                if store.character.references[slot] != nil {
                    Button("Remove") { store.character.references[slot] = nil }.controlSize(.small).fixedSize()
                        .tweakable("character.reference.\(slot.rawValue).remove")
                }
            }
            .frame(minHeight: 80, maxHeight: .infinity, alignment: .top)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    private func chooseReference(_ slot: CharacterReferenceSlot) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.image]
        if panel.runModal() == .OK, let url = panel.url { store.character.references[slot] = url }
    }
}

extension AppStore {
    /// Toolbar → Open Gallery: the character's collection, if it exists yet.
    func openCharacterGallery() {
        galleryCollection = allCollections.contains(character.collectionName) ? character.collectionName : nil
        selection = .gallery
    }

    /// Toolbar → Export Dataset…: the Character Studio screen shows the export sheet.
    func exportCharacterDataset() {
        characterExport = DatasetExportJob(
            title: "Export “\(character.collectionName)” dataset", images: characterDatasetImages,
            captions: true, trigger: character.trigger)
    }
}
