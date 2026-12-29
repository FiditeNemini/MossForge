import Foundation
import MossForgeCore
import MossForgeEngine

// Character Studio: text-only for now, MOSS pixel budgets,
// gallery file URLs + JSON sidecars, and requests built from Generate's draft (`makeRequest(for:prompt:)`).

/// The Character Studio form: who the character is, the seed-prompt rows, and how big a pool to make.
struct CharacterStudioDraft: Codable, Equatable {
    /// Also the gallery collection the images land in (and the dataset export name).
    var name = ""
    var trigger = ""
    var description = ""
    var seeds = CharacterDatasetPlan.defaultSeeds
    var variations = CharacterDatasetPlan.defaultVariations
    /// Pixel budget per image (each row's ratio is the shot's).
    var pixels = 1_048_576
    /// Photos of the character, both optional: each row restages the one that suits its framing
    /// (`CharacterReferencePhotos`) through an edit LoRA, as picture 1.
    var facePhoto: URL?
    var bodyPhoto: URL?
    /// That LoRA's strength for every shot; nil = Auto, each shot's measured `defaultReferenceStrength`.
    var referenceStrength: Double?
    func referenceStrength(for shot: CharacterShot) -> Double { referenceStrength ?? shot.defaultReferenceStrength }

    /// Which defaults the form was saved with (nil = before Auto strength): `loadCharacter` upgrades old ones once,
    /// so a 0.7 chosen later stays.
    var defaultsVersion: Int? = 2

    /// The face photo keeps the single photo's old key, so drafts saved before the body photo load into it.
    private enum CodingKeys: String, CodingKey {
        case name, trigger, description, seeds, variations, pixels
        case facePhoto = "referencePhoto"
        case bodyPhoto, referenceStrength, defaultsVersion
    }

    var references: CharacterReferencePhotos {
        get { CharacterReferencePhotos(face: facePhoto, body: bodyPhoto) }
        set { (facePhoto, bodyPhoto) = (newValue.face, newValue.body) }
    }

    static let pixelChoices = [1_048_576, 1_572_864, 2_097_152]

    /// Who the prompts name: the description, else the person in the photo.
    var subject: String { CharacterDatasetPlan.subject(description: description, photos: references) }

    var collectionName: String {
        let n = name.trimmingCharacters(in: .whitespacesAndNewlines)
        return n.isEmpty ? "Character" : n
    }

    var plannedCount: Int {
        seeds.filter { !$0.prompt.trimmingCharacters(in: .whitespaces).isEmpty }.count
            * min(max(variations, CharacterDatasetPlan.variationRange.lowerBound), CharacterDatasetPlan.variationRange.upperBound)
    }
}

/// One planned image in the current run.
struct CharacterRow: Identifiable, Equatable {
    enum State: Equatable {
        /// `removed`: rendered, then deleted while culling — never re-rendered.
        case pending, enhancing, ready, generating, done, removed, failed(String)
    }
    let id = UUID()
    var job: CharacterJob
    var prompt = ""
    var state: State = .pending
    var imageURL: URL?
}

extension AppStore {
    /// Write (or rewrite) the prompts: one enhancer pass per planned image.
    func writeCharacterPrompts() { runCharacter(render: false, replan: true) }

    /// Render every row that has no image yet, writing any missing prompts first.
    func generateCharacterDataset() { runCharacter(render: true, replan: characterRows.isEmpty) }

    /// Delete a dataset image while culling: the PNG (and sidecar) go to the Trash and its row is
    /// marked removed, so Generate doesn't render it again.
    func deleteCharacterImage(_ url: URL) {
        trashImage(url)
        for i in characterRows.indices where characterRows[i].imageURL == url { characterRows[i].state = .removed }
    }

    /// The images left in this character's collection — what Export Dataset writes.
    var characterDatasetImages: [URL] {
        let name = character.collectionName
        return gallery.filter { collectionsByImage[$0]?.contains(name) == true }
    }

    /// Describe from Photo: the VLM reads the face photo (else the body photo) for lasting traits (eye and hair
    /// colour, skin, build — not clothes, setting or hairstyle) and writes the Description.
    func describeCharacterFromPhoto() {
        guard let photo = character.references.describing, !characterDescribing, engine.capabilities.contains(.captioning) else { return }
        let (engine, queue, prompts) = (engine, inferenceQueue, settings.prompts.describingCharacter)
        characterDescribing = true
        characterStatus = "Reading the \(photo.slot.title.lowercased())…"
        Task {
            do {
                let c = try await queue.run {
                    try await engine.caption(CaptionRequest(image: photo.url, detail: .short, prompts: prompts)) { p in
                        Task { @MainActor in self.characterStatus = p.message }
                    }
                }
                var text = c.short.trimmingCharacters(in: .whitespacesAndNewlines)
                if text.hasSuffix(".") { text.removeLast() }
                character.description = text
                characterStatus = "Description written from the \(photo.slot.title.lowercased()) — check it, then Write Prompts."
            } catch {
                characterStatus = "Couldn't describe the photo: \(error)"
                note(.error, "character", "describe: \(error)")
            }
            characterDescribing = false
        }
    }

    func cancelCharacter() {
        guard characterRunning else { return }
        characterStatus = "Cancelling…"
        characterTask?.cancel()
    }

    private func planCharacterRows() {
        let jobs = CharacterDatasetPlan.jobs(
            character: character.subject, seeds: character.seeds, variations: character.variations,
            baseSeed: UInt64.random(in: 1...UInt64(UInt32.max)))
        characterRows = jobs.map { CharacterRow(job: $0) }
    }

    private func runCharacter(render: Bool, replan: Bool) {
        guard !characterRunning, !isGenerating else { return }
        if replan { planCharacterRows() }
        guard !characterRows.isEmpty else {
            characterStatus = "Add at least one seed prompt."
            return
        }
        characterRunning = true
        characterProgress = 0
        let started = Date()
        characterTask = Task {
            do {
                try await enhanceCharacterRows()
                if render { try await renderCharacterRows() }
                let made = characterRows.filter { $0.state == .done }.count
                characterStatus = render
                    ? "Done — \(made) images in “\(character.collectionName)” (\(Self.seconds(since: started))). "
                        + "Cull to the best \(CharacterDatasetPlan.recommendedKeep.lowerBound)–"
                        + "\(CharacterDatasetPlan.recommendedKeep.upperBound), then Export Dataset."
                    : "Prompts ready — edit any you like, then Generate."
                note(.info, "character", "\(render ? "\(made) images" : "prompts") in \(Self.seconds(since: started))")
            } catch {
                for i in characterRows.indices where [.enhancing, .generating].contains(characterRows[i].state) {
                    characterRows[i].state = characterRows[i].prompt.isEmpty ? .pending : .ready
                }
                if error is CancellationError || (error as? EngineError).map({ if case .cancelled = $0 { true } else { false } }) == true {
                    characterStatus = "Cancelled."
                } else {
                    characterStatus = "Error: \(error)"
                    note(.error, "character", "\(error)")
                }
            }
            characterProgress = 0
            characterRunning = false
            characterTask = nil
            refreshGallery()
        }
    }

    /// Enhance every row still missing a prompt. The enhancer is greedy, so each variation's input
    /// names a different camera angle — that, not sampling noise, makes them distinct.
    private func enhanceCharacterRows() async throws {
        let todo = characterRows.indices.filter { characterRows[$0].prompt.isEmpty }
        let (engine, queue) = (engine, inferenceQueue)
        for (n, i) in todo.enumerated() {
            try Task.checkCancellation()
            characterStatus = "Writing prompt \(n + 1) of \(todo.count)…"
            characterRows[i].state = .enhancing
            let job = characterRows[i].job
            let request = PromptEnhanceRequest(
                prompt: job.enhanceInput, canvas: job.shot.dimensions(pixels: character.pixels), prompts: settings.prompts, character: true)
            let enhanced = try await queue.run {
                if Task.isCancelled { throw EngineError.cancelled }
                return try await engine.enhancePrompt(request, progress: nil)
            }
            characterRows[i].prompt = CharacterDatasetPlan.finalPrompt(
                enhanced: enhanced, shot: job.shot, angle: CharacterDatasetPlan.angles[job.variation], description: character.subject)
            characterRows[i].state = .ready
            characterProgress = Double(n + 1) / Double(todo.count)
        }
    }

    private func renderCharacterRows() async throws {
        let todo = characterRows.indices.filter { ![.done, .removed].contains(characterRows[$0].state) }
        let (engine, queue, output, name) = (engine, inferenceQueue, settings.outputDirectory, character.collectionName)
        for (n, i) in todo.enumerated() {
            try Task.checkCancellation()
            characterStatus = "Generating \(n + 1) of \(todo.count)…"
            characterRows[i].state = .generating
            let reference = character.references.choice(for: characterRows[i].job.shot)
            if reference == nil {
                characterRows[i].prompt = CharacterDatasetPlan.promptWithoutPhoto(characterRows[i].prompt, description: character.description)
            }
            let row = characterRows[i]
            let request = try makeRequest(
                for: try characterDraft(for: row, reference: reference), prompt: reference == nil ? row.prompt : CharacterDatasetPlan.referencePrompt(row.prompt))
            let total = Double(todo.count)
            let result = try await queue.run {
                if Task.isCancelled { throw EngineError.cancelled }
                return try await engine.generate(request) { p in
                    Task { @MainActor in self.characterProgress = (Double(n) + p.fraction) / total }
                }
            }
            let url = try Self.save(result, request: request, in: output)
            var meta = GallerySidecar.read(for: url)
            meta = GallerySidecar.setting(GallerySidecar.collections(in: meta).union([name]), in: meta)
            var info: [String: Any] = [
                "name": name, "trigger": character.trigger, "shot": row.job.shot.rawValue,
                "caption": CharacterDatasetPlan.trainingCaption(prompt: row.prompt, description: character.description),
            ]
            if let reference {
                info["reference"] = reference.slot.rawValue
                info["reference_photo"] = reference.url.lastPathComponent
                // The caption a dataset export uses stays the row's prompt; the edit instruction is kept beside it.
                meta["edit_prompt"] = request.prompt
                meta["prompt"] = row.prompt
            }
            meta["character"] = info
            try? GallerySidecar.write(meta, for: url)
            characterRows[i].imageURL = url
            characterRows[i].state = .done
            refreshGallery()
        }
    }

    /// Generate's draft (model, Turbo, sampling, LoRAs) re-aimed at one dataset image: its prompt,
    /// the shot's size and the row's fixed seed. No layout or masks; the photo chosen for the shot, if any, is
    /// the only reference, cropped to the shot's ratio (`ReferenceCrop`: another shape stretches the person), with an
    /// edit LoRA that restages (Moss-Image-Edit layout preferred).
    private func characterDraft(for row: CharacterRow, reference: CharacterReferenceChoice?) throws -> GenerateDraft {
        var d = draft
        d.prompt = row.prompt
        d.useLayout = false
        let size = row.job.shot.dimensions(pixels: character.pixels)
        d.references = try reference.map { [try ReferenceCrop.photo($0.url, fitting: size, in: Self.characterReferenceCrops)] } ?? []
        d.editMask = nil
        d.editLayout = nil
        if reference != nil, let lora = characterEditLoRA {
            d.loras.removeAll { editInfo($0.url).isEdit }
            d.loras.append(.init(url: lora, strength: character.referenceStrength(for: row.job.shot)))
        }
        d.exactSize = size
        // Steps set by hand on Generate stay; the Turbo's own count is raised for body shots.
        if d.steps == nil, let recipe = turbo(for: d)?.sidecar.distill?.steps ?? builtInTurbo?.steps { d.steps = row.job.shot.turboSteps(recipe: recipe) }
        d.seed = row.job.seed
        d.lockSeed = true
        return d
    }
}

extension AppStore {
    /// The Turbo's own step count, or `nil` without one.
    private var turboRecipeSteps: Int? { (builtInTurbo ?? activeTurbo?.sidecar.distill)?.steps }

    /// What Generate's settings give every dataset image: "moss_image_sft_bf16 · akhaliq-4step-sft · 4 steps · LoRAs: ink 0.8".
    /// Edit LoRAs set there are left out: with a photo, Character Studio uses its own.
    var characterRecipe: String {
        guard let model = selectedDiT else { return "No model yet." }
        var steps = usesHybrid ? "15 passes" : "\(draft.steps ?? turboRecipeSteps ?? family.variant.defaults.steps) steps"
        if draft.steps == nil, let r = turboRecipeSteps, r < CharacterShot.bodyTurboSteps { steps += " (\(CharacterShot.bodyTurboSteps) for body shots)" }
        let hasPhoto = character.facePhoto != nil || character.bodyPhoto != nil
        let loras = draft.loras.filter { $0.strength != 0 && !(hasPhoto && editInfo($0.url).isEdit) }
            .map { "\($0.url.deletingPathExtension().lastPathComponent) \(String(format: "%g", $0.strength))" }
        return ([model.name, activeTurbo?.name, steps, removesStripes(draft) ? "Remove stripes" : nil].compactMap { $0 }
            + [loras.isEmpty ? "no LoRAs" : "LoRAs: \(loras.joined(separator: ", "))"]).joined(separator: " · ")
    }

    /// Copies of the reference photos cropped to each shot's ratio; the photos themselves are never changed.
    nonisolated static let characterReferenceCrops = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
        .appendingPathComponent("MossForge/Character References", isDirectory: true)

    /// The edit LoRA Character Studio's reference photos run through: one that restages
    /// (Moss-Image-Edit layout), else any edit LoRA but a control one (it reads picture 1 as a map).
    var characterEditLoRA: URL? {
        let candidates = editLoRAs.filter { editInfo($0).control == nil }
        return candidates.first { editInfo($0).layout == .mossImageEdit } ?? candidates.first
    }

    /// Shown when that LoRA was made for the other family than Generate's model.
    var characterEditLoRANote: String? {
        guard let lora = characterEditLoRA else { return nil }
        let made = loraSidecar(lora)
        guard !made.supports(anyOf: families) else { return nil }
        return "This LoRA is marked \(made.familyLabel) and Generate's model is marked \(familyLabel). "
            + "It still runs, but the likeness may be weaker."
    }
}

extension AppStore {
    private static let characterKey = "mossforge.character.v1"

    static func loadCharacter() -> CharacterStudioDraft {
        guard let data = UserDefaults.standard.data(forKey: characterKey),
            var decoded = try? JSONDecoder().decode(CharacterStudioDraft.self, from: data)
        else { return CharacterStudioDraft() }
        if decoded.defaultsVersion == nil {
            decoded.seeds = CharacterDatasetPlan.upgradingOldDefaults(decoded.seeds)
            decoded.referenceStrength = CharacterDatasetPlan.upgradingOldDefault(strength: decoded.referenceStrength)
            decoded.defaultsVersion = 2
        }
        return decoded
    }

    static func persistCharacter(_ value: CharacterStudioDraft) {
        guard let data = try? JSONEncoder().encode(value) else { return }
        UserDefaults.standard.set(data, forKey: characterKey)
    }
}
