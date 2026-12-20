import Foundation

/// Train → Preset files: a training recipe as a small JSON file (`"format": "mossforge.training-preset"`),
/// kept in `<models>/presets/training/`. Presets carry settings only — never captions, prompts or paths — so
/// they can be shared, and tested settings can be imported without a new build. Fields a file leaves out
/// keep the Train page's current value where that makes sense (checkpointing, test images).
public struct TrainingPreset: Sendable, Equatable, Codable, Identifiable {
    public static let format = "mossforge.training-preset"
    public static let version = 1

    public var id: String { name }
    public var name: String
    public var summary: String
    /// Training resolution (side of the square pixel budget; multiple of 16).
    public var resolution: Int
    public var rank: Int
    public var learningRate: Double
    public var targets: LoRATargetSet
    public var factorization: LoRAFactorization
    public var lokrFactor: Int
    /// A fixed step count; wins over `stepsPerImage`.
    public var steps: Int?
    /// Steps per dataset image, clamped to `stepRange` and rounded to 50.
    public var stepsPerImage: Int?
    public var stepRange: ClosedRange<Int>
    /// About this many checkpoints (each gets the test images); 0 = only at the end.
    public var checkpoints: Int
    public var gradientCheckpointing: Bool?
    public var captionDropout: Double?
    public var testSteps: Int?
    public var testResolution: Int?

    public init(
        name: String, summary: String = "", resolution: Int, rank: Int, learningRate: Double,
        targets: LoRATargetSet = .attention, factorization: LoRAFactorization = .lora, lokrFactor: Int = -1,
        steps: Int? = nil, stepsPerImage: Int? = nil, stepRange: ClosedRange<Int> = 50...20000, checkpoints: Int = 4,
        gradientCheckpointing: Bool? = nil, captionDropout: Double? = nil, testSteps: Int? = nil, testResolution: Int? = nil
    ) {
        self.name = name
        self.summary = summary
        self.resolution = resolution
        self.rank = rank
        self.learningRate = learningRate
        self.targets = targets
        self.factorization = factorization
        self.lokrFactor = lokrFactor
        self.steps = steps
        self.stepsPerImage = stepsPerImage
        self.stepRange = stepRange
        self.checkpoints = checkpoints
        self.gradientCheckpointing = gradientCheckpointing
        self.captionDropout = captionDropout
        self.testSteps = testSteps
        self.testResolution = testResolution
    }

    /// Measured 2026-12-20/21 on a 12-image character set (M2 Ultra): 4e-4 learned by step 300 in ~9 min but its
    /// loss crept up; 3e-4 has the likeness by step 100 and stays clean to 300.
    public static let fastCharacter = TrainingPreset(
        name: "Fast character (512²)",
        summary: "512², LR 3e-4, ~25 steps per image",
        resolution: 512, rank: 32, learningRate: 3e-4, targets: .attentionAndFFN, stepsPerImage: 25, stepRange: 250...600,
        checkpoints: 4, gradientCheckpointing: false, captionDropout: 0, testSteps: 20, testResolution: 512)

    /// 2026-12-21, 20-image object set: attention-only rank 16 learns it by step 100 and generalises; past ~200
    /// steps the object starts to tint the whole picture.
    public static let fastConcept = TrainingPreset(
        name: "Fast concept (512²)",
        summary: "512², attention only, rank 16, LR 4e-4, ~10 steps per image",
        resolution: 512, rank: 16, learningRate: 4e-4, targets: .attention, stepsPerImage: 10, stepRange: 150...400,
        checkpoints: 4, gradientCheckpointing: false, captionDropout: 0, testSteps: 20, testResolution: 512)

    /// 2026-12-21, 20-image photographic style set: rank 32 at 3e-4 carries the look to unseen subjects by step 100
    /// and holds to 300; 4e-4 overcooks by 300.
    public static let fastStyle = TrainingPreset(
        name: "Fast style (512²)",
        summary: "512², LR 3e-4, ~15 steps per image",
        resolution: 512, rank: 32, learningRate: 3e-4, targets: .attentionAndFFN, stepsPerImage: 15, stepRange: 250...600,
        checkpoints: 4, gradientCheckpointing: false, captionDropout: 0, testSteps: 20, testResolution: 512)

    /// The LoRA type a built-in stands for; Custom for any other preset.
    public var profile: LoRATrainingProfile {
        switch self {
        case .fastCharacter: .character
        case .fastConcept: .concept
        case .fastStyle: .style
        default: .custom
        }
    }

    /// Save memory (gradient checkpointing) for this preset on a Mac with `physicalMemory` bytes: under 64 GB
    /// always on; otherwise the preset's choice (`nil` = leave the current setting).
    public func savesMemory(physicalMemory: UInt64) -> Bool? {
        physicalMemory < MossMemoryTier.recommendedBytes ? true : gradientCheckpointing
    }

    /// Shipped with MossForge (the first is the Train page's default); tested recipes are added here over time.
    public static let builtIns: [TrainingPreset] = [fastCharacter, fastConcept, fastStyle]

    public enum Failure: Error, Equatable, LocalizedError {
        case notAPreset
        case newerVersion(Int)
        case invalid(String)

        public var errorDescription: String? {
            switch self {
            case .notAPreset: "This isn't a MossForge training preset."
            case .newerVersion(let v): "This preset needs a newer MossForge (preset version \(v))."
            case .invalid(let why): "This preset can't be used: \(why)."
            }
        }
    }

    public func validate() throws {
        func fail(_ why: String) -> Failure { .invalid(why) }
        guard !name.trimmingCharacters(in: .whitespaces).isEmpty else { throw fail("it has no name") }
        guard resolution >= 256, resolution <= 2048, resolution % 16 == 0 else { throw fail("resolution must be 256…2048, a multiple of 16") }
        guard (1...256).contains(rank) else { throw fail("rank must be 1…256") }
        guard learningRate > 0, learningRate < 1 else { throw fail("learning rate must be between 0 and 1") }
        guard steps != nil || stepsPerImage != nil else { throw fail("it needs steps or stepsPerImage") }
        if let steps { guard steps > 0 else { throw fail("steps must be positive") } }
        if let stepsPerImage { guard stepsPerImage > 0 else { throw fail("stepsPerImage must be positive") } }
        guard stepRange.lowerBound > 0 else { throw fail("the step range must be positive") }
        guard checkpoints >= 0 else { throw fail("checkpoints can't be negative") }
        if let captionDropout { guard (0...0.5).contains(captionDropout) else { throw fail("caption dropout must be 0…0.5") } }
        if let testSteps { guard (1...100).contains(testSteps) else { throw fail("test image steps must be 1…100") } }
        if let testResolution { guard testResolution >= 256, testResolution % 16 == 0 else { throw fail("test resolution must be 256 or more, a multiple of 16") } }
    }

    /// Steps for a dataset of `imageCount` images (0 = not picked yet: the middle of the range).
    public func steps(imageCount: Int) -> Int {
        if let steps { return steps }
        let raw = imageCount > 0 ? imageCount * (stepsPerImage ?? 0) : (stepRange.lowerBound + stepRange.upperBound) / 2
        return max(50, Self.round50(Double(min(max(raw, stepRange.lowerBound), stepRange.upperBound))))
    }

    /// The checkpoint interval for a run of `steps`: about `checkpoints` saves (0 = end only).
    public func saveEvery(steps: Int) -> Int {
        checkpoints > 0 ? max(50, Self.round50(Double(steps) / Double(checkpoints))) : 0
    }

    static func round50(_ v: Double) -> Int { Int((v / 50).rounded()) * 50 }

    /// `"Fast character (768²)"` → `fast-character-768.json`.
    public static func fileName(for name: String) -> String {
        let slug = name.lowercased().unicodeScalars
            .map { CharacterSet.alphanumerics.contains($0) && $0.isASCII ? String($0) : "-" }.joined()
            .split(separator: "-").joined(separator: "-")
        return (slug.isEmpty ? "preset" : slug) + ".json"
    }

    // MARK: file format

    enum CodingKeys: String, CodingKey {
        case format, version, name, summary, resolution, rank, learningRate, targets, factorization, lokrFactor
        case steps, stepsPerImage, minSteps, maxSteps, checkpoints, gradientCheckpointing, captionDropout
        case testSteps, testResolution
    }

    public init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        guard (try? c.decode(String.self, forKey: .format)) == Self.format else { throw Failure.notAPreset }
        let version = (try? c.decode(Int.self, forKey: .version)) ?? 1
        guard version <= Self.version else { throw Failure.newerVersion(version) }
        do {
            name = try c.decode(String.self, forKey: .name)
            resolution = try c.decode(Int.self, forKey: .resolution)
            rank = try c.decode(Int.self, forKey: .rank)
            learningRate = try c.decode(Double.self, forKey: .learningRate)
        } catch { throw Failure.invalid("it needs name, resolution, rank and learningRate") }
        summary = (try? c.decodeIfPresent(String.self, forKey: .summary)) ?? ""
        targets = (try? c.decodeIfPresent(LoRATargetSet.self, forKey: .targets)) ?? .attention
        factorization = (try? c.decodeIfPresent(LoRAFactorization.self, forKey: .factorization)) ?? .lora
        lokrFactor = (try? c.decodeIfPresent(Int.self, forKey: .lokrFactor)) ?? -1
        steps = try? c.decodeIfPresent(Int.self, forKey: .steps)
        stepsPerImage = try? c.decodeIfPresent(Int.self, forKey: .stepsPerImage)
        let lo = (try? c.decodeIfPresent(Int.self, forKey: .minSteps)) ?? 50
        let hi = (try? c.decodeIfPresent(Int.self, forKey: .maxSteps)) ?? 20000
        guard lo <= hi else { throw Failure.invalid("minSteps is above maxSteps") }
        stepRange = lo...hi
        checkpoints = (try? c.decodeIfPresent(Int.self, forKey: .checkpoints)) ?? 4
        gradientCheckpointing = try? c.decodeIfPresent(Bool.self, forKey: .gradientCheckpointing)
        captionDropout = try? c.decodeIfPresent(Double.self, forKey: .captionDropout)
        testSteps = try? c.decodeIfPresent(Int.self, forKey: .testSteps)
        testResolution = try? c.decodeIfPresent(Int.self, forKey: .testResolution)
    }

    public func encode(to encoder: any Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(Self.format, forKey: .format)
        try c.encode(Self.version, forKey: .version)
        try c.encode(name, forKey: .name)
        try c.encode(summary, forKey: .summary)
        try c.encode(resolution, forKey: .resolution)
        try c.encode(rank, forKey: .rank)
        try c.encode(learningRate, forKey: .learningRate)
        try c.encode(targets, forKey: .targets)
        try c.encode(factorization, forKey: .factorization)
        if factorization == .lokr { try c.encode(lokrFactor, forKey: .lokrFactor) }
        try c.encodeIfPresent(steps, forKey: .steps)
        try c.encodeIfPresent(stepsPerImage, forKey: .stepsPerImage)
        try c.encode(stepRange.lowerBound, forKey: .minSteps)
        try c.encode(stepRange.upperBound, forKey: .maxSteps)
        try c.encode(checkpoints, forKey: .checkpoints)
        try c.encodeIfPresent(gradientCheckpointing, forKey: .gradientCheckpointing)
        try c.encodeIfPresent(captionDropout, forKey: .captionDropout)
        try c.encodeIfPresent(testSteps, forKey: .testSteps)
        try c.encodeIfPresent(testResolution, forKey: .testResolution)
    }

    public static func decode(_ data: Data) throws -> TrainingPreset {
        let p: TrainingPreset
        do { p = try JSONDecoder().decode(TrainingPreset.self, from: data) } catch let f as Failure { throw f } catch { throw Failure.notAPreset }
        try p.validate()
        return p
    }

    public func encoded() throws -> Data {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return try e.encode(self)
    }
}

/// The presets folder (`<models>/presets/training/`): every valid `*.json` in it is a preset.
public struct TrainingPresetLibrary: Sendable {
    public let folder: URL

    public init(folder: URL) { self.folder = folder }

    /// `<models>/presets/training`.
    public init(models: URL) { folder = models.appendingPathComponent("presets/training") }

    /// Valid presets sorted by name, and the files that weren't (by file name).
    public func load() -> (presets: [TrainingPreset], skipped: [String]) {
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)) ?? []
        var presets: [TrainingPreset] = []
        var skipped: [String] = []
        for f in files where f.pathExtension.lowercased() == "json" {
            if let data = try? Data(contentsOf: f), let p = try? TrainingPreset.decode(data) { presets.append(p) } else { skipped.append(f.lastPathComponent) }
        }
        return (presets.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }, skipped.sorted())
    }

    /// Writes `preset` as `<slug>.json` (a preset with the same name is replaced).
    @discardableResult
    public func save(_ preset: TrainingPreset) throws -> URL {
        try preset.validate()
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent(TrainingPreset.fileName(for: preset.name))
        try preset.encoded().write(to: url, options: .atomic)
        return url
    }

    /// Checks a preset file from elsewhere and saves it into the folder.
    @discardableResult
    public func importFile(_ url: URL) throws -> TrainingPreset {
        let preset = try TrainingPreset.decode(try Data(contentsOf: url))
        try save(preset)
        return preset
    }
}
