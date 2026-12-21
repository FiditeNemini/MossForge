import Foundation
import MossForgeCore
import MossForgeEngine
import MLX
import MossForgeMLX

/// `moss-mlx character-bench`: renders many Character Studio cells on one loaded model, through the app's own
/// prompt path (plan → enhancer → `finalPrompt` → `referencePrompt` → SFT + Turbo + the edit LoRA), so reference
/// strengths, photo crops and wording can be compared at fixed seeds. Finished cells are skipped on a rerun, and
/// written prompts are kept in `prompts.json`, so every cell of a comparison shares its prompt.
enum CharacterBench {
    struct Cell: Decodable {
        var name: String
        var reference: String?
        var shot: CharacterShot
        var scene: String
        /// Index into `CharacterDatasetPlan.angles`.
        var angle: Int
        var description: String?
        /// `nil` = the app's default.
        var strength: Double?
        var steps: Int?
        var seed: UInt64
        /// Pixel budget (default 1 MP).
        var pixels: Int?
        /// Replaces the edit instruction; `{prompt}` is the row's prompt.
        var template: String?
        /// Replaces the written prompt.
        var prompt: String?
        /// Edit LoRA (path under the models folder; default chinoll).
        var lora: String?
        /// `false` = the full model (`steps`, `cfg` 3) instead of the Turbo.
        var turbo: Bool?
        var cfg: Double?
    }

    static let turbo = "lora/akhaliq/akhaliq-4step-sft.safetensors"
    static let editLoRA = "lora/chinoll/chinoll-edit-sft.safetensors"

    /// Stops the run (exit 3, finished cells kept) before the Mac gets short of memory.
    static let ceiling = 60 << 30

    static func checkCeiling(_ at: String) {
        let used = max(TrainingLog.processFootprint(), Memory.activeMemory + Memory.cacheMemory)
        guard used > ceiling else { return }
        print("stopped at \(at): \(used >> 30) GB is over the \(ceiling >> 30) GB ceiling — rerun to continue")
        exit(3)
    }

    /// `MOSSFORGE_BENCH_MEMORY=1`: a memory line after every stage of every image.
    static let verbose = ProcessInfo.processInfo.environment["MOSSFORGE_BENCH_MEMORY"] == "1"

    static func memory() -> String {
        let gb = { (b: Int) in String(format: "%.1f", Double(b) / 1_073_741_824) }
        return "active \(gb(Memory.activeMemory)) cache \(gb(Memory.cacheMemory)) peak \(gb(Memory.peakMemory)) "
            + "footprint \(gb(TrainingLog.processFootprint())) GB"
    }

    static func run(plan: URL, out: URL, models: URL) async throws {
        let cells = try JSONDecoder().decode([Cell].self, from: Data(contentsOf: plan))
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let engine = MossEngine(backend: MossBackend(models: models))
        let promptsFile = out.deletingLastPathComponent().appendingPathComponent("prompts.json")
        var prompts = (try? JSONDecoder().decode([String: String].self, from: Data(contentsOf: promptsFile))) ?? [:]

        func file(_ c: Cell) -> URL { out.appendingPathComponent("\(c.name).png") }
        let todo = cells.filter { !FileManager.default.fileExists(atPath: file($0).path) }
        var written: [String] = []
        for c in todo {  // all prompts first: the encoder and the DiT then swap at most once
            let photos = CharacterReferencePhotos(face: c.reference.map { URL(fileURLWithPath: $0) })
            let who = CharacterDatasetPlan.subject(description: c.description ?? "", photos: photos)
            let angle = CharacterDatasetPlan.angles[c.angle]
            let input = [c.shot.framing + " of \(who)", c.scene, angle].joined(separator: ", ")
            if let p = c.prompt { written.append(p); continue }
            if prompts[input] == nil {
                let text = try await engine.enhancePrompt(PromptEnhanceRequest(
                    prompt: input, canvas: c.shot.dimensions(pixels: 1_048_576), character: true)) { _ in checkCeiling("prompt") }
                prompts[input] = CharacterDatasetPlan.finalPrompt(enhanced: text, shot: c.shot, angle: angle, description: who)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(prompts).write(to: promptsFile)
            }
            written.append(prompts[input]!)
        }
        for (c, prompt) in zip(todo, written) {
            let size = c.shot.dimensions(pixels: c.pixels ?? 1_048_576)
            var r = GenerationRequest(prompt: prompt, width: size.width, height: size.height, seed: c.seed)
            let lora = models.appendingPathComponent(turbo)
            let sidecar = ModelSidecar.load(for: lora, isLoRA: true)
            guard let info = sidecar.distill, let spec = DistillSpec(lora: lora, info: info, strength: sidecar.strength ?? 1) else {
                throw EngineError.invalidRequest("\(turbo) is missing")
            }
            if c.turbo ?? true { r.apply(spec) } else { r.negativePrompt = MossNegativePrompt.recommended }
            if let cfg = c.cfg { r.cfg = cfg }
            if let steps = c.steps { r.steps = steps }
            if let reference = c.reference {
                r.prompt = c.template?.replacingOccurrences(of: "{prompt}", with: prompt) ?? CharacterDatasetPlan.referencePrompt(prompt)
                r.references = [URL(fileURLWithPath: reference)]
                r.loras = [LoRASpec(url: models.appendingPathComponent(c.lora ?? editLoRA), strength: c.strength ?? c.shot.defaultReferenceStrength)]
            }
            let start = Date()
            Memory.peakMemory = 0
            let result = try await engine.generate(r) { p in
                if verbose { print("   \(p.message): \(memory())") }
                checkCeiling(c.name)
            }
            try result.imagePNG.write(to: file(c))
            print(String(format: "%@ %dx%d %.1fs | ", c.name, size.width, size.height, Date().timeIntervalSince(start)) + memory())
            fflush(stdout)
            checkCeiling(c.name)
        }
    }
}
