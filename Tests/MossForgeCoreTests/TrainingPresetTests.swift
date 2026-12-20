import Foundation
import Testing

@testable import MossForgeCore

/// Train → Preset files: training settings as small JSON files in `<models>/presets/training/`, so tested
/// settings can be shared and imported without a new build.
@Suite struct TrainingPresetTests {
    func tempDir() -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("presets-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    let fast = TrainingPreset(
        name: "Fast character", summary: "768², higher LR", resolution: 768, rank: 32, learningRate: 2e-4,
        targets: .attentionAndFFN, stepsPerImage: 35, stepRange: 300...800, checkpoints: 4, gradientCheckpointing: false)

    @Test func theFastCharacterPresetIsBuiltInAndValid() throws {
        #expect(TrainingPreset.builtIns.first == .fastCharacter)
        try TrainingPreset.fastCharacter.validate()
        #expect(TrainingPreset.fastCharacter.resolution == 512)
        #expect(TrainingPreset.fastCharacter.learningRate == 3e-4)
        #expect(TrainingPreset.fastCharacter.steps(imageCount: 12) == 300)
        #expect(TrainingPreset.fastCharacter.saveEvery(steps: 300) == 100)
        // Built-ins round-trip like files, so one can be exported and shared.
        #expect(try TrainingPreset.decode(TrainingPreset.fastCharacter.encoded()) == .fastCharacter)
    }

    @Test("2026-12-21 sweep: fast concept (attention r16, 4e-4) and fast style (r32, 3e-4) ship beside character")
    func conceptAndStylePresetsAreBuiltIn() throws {
        #expect(TrainingPreset.builtIns == [.fastCharacter, .fastConcept, .fastStyle])
        for p in TrainingPreset.builtIns { try p.validate(); #expect(p.resolution == 512) }
        let c = TrainingPreset.fastConcept, s = TrainingPreset.fastStyle
        #expect(c.targets == .attention && c.rank == 16 && c.learningRate == 4e-4)
        #expect(c.steps(imageCount: 20) == 200)
        #expect(s.targets == .attentionAndFFN && s.rank == 32 && s.learningRate == 3e-4)
        #expect(s.steps(imageCount: 20) == 300)
        #expect(Set(TrainingPreset.builtIns.map(\.name)).count == 3)
    }

    @Test("a built-in sets its LoRA type; anything else is Custom")
    func presetProfile() {
        #expect(TrainingPreset.fastCharacter.profile == .character)
        #expect(TrainingPreset.fastConcept.profile == .concept)
        #expect(TrainingPreset.fastStyle.profile == .style)
        #expect(fast.profile == .custom)
    }

    @Test func aMinimalFileDecodesAndUnknownKeysAreIgnored() throws {
        let json = """
            {"format": "mossforge.training-preset", "version": 1, "name": "Quick", "resolution": 512,
             "rank": 8, "learningRate": 0.0004, "steps": 400, "futureKey": true}
            """
        let p = try TrainingPreset.decode(Data(json.utf8))
        #expect(p.name == "Quick")
        #expect(p.resolution == 512)
        #expect(p.targets == .attention)
        #expect(p.factorization == .lora)
        #expect(p.gradientCheckpointing == nil)
        #expect(p.steps(imageCount: 12) == 400)
    }

    @Test func roundTripsThroughJSON() throws {
        let data = try fast.encoded()
        let text = String(decoding: data, as: UTF8.self)
        #expect(text.contains("\"format\" : \"mossforge.training-preset\""))
        #expect(try TrainingPreset.decode(data) == fast)
    }

    @Test func rejectsOtherFilesAndBadValues() {
        #expect(throws: TrainingPreset.Failure.self) { try TrainingPreset.decode(Data(#"{"name":"x"}"#.utf8)) }
        #expect(throws: TrainingPreset.Failure.self) {
            try TrainingPreset.decode(Data(#"{"format":"mossforge.training-preset","version":2,"name":"x","resolution":512,"rank":8,"learningRate":0.0001,"steps":100}"#.utf8))
        }
        var bad = fast
        bad.rank = 0
        #expect(throws: TrainingPreset.Failure.self) { try bad.validate() }
        bad = fast
        bad.resolution = 700  // not a multiple of 16
        #expect(throws: TrainingPreset.Failure.self) { try bad.validate() }
        bad = fast
        bad.learningRate = 1.5
        #expect(throws: TrainingPreset.Failure.self) { try bad.validate() }
        bad = fast
        bad.name = "  "
        #expect(throws: TrainingPreset.Failure.self) { try bad.validate() }
        bad = fast
        (bad.steps, bad.stepsPerImage) = (nil, nil)
        #expect(throws: TrainingPreset.Failure.self) { try bad.validate() }
    }

    @Test func stepsScaleWithTheDatasetWithinTheRange() {
        #expect(fast.steps(imageCount: 12) == 400)  // 12 × 35 = 420 → 400
        #expect(fast.steps(imageCount: 3) == 300)  // clamped up
        #expect(fast.steps(imageCount: 40) == 800)  // clamped down
        #expect(fast.steps(imageCount: 0) == 550)  // no dataset yet: the middle of the range
    }

    @Test func checkpointsBecomeASaveInterval() {
        #expect(fast.saveEvery(steps: 400) == 100)
        #expect(fast.saveEvery(steps: 420) == 100)
        var none = fast
        none.checkpoints = 0
        #expect(none.saveEvery(steps: 400) == 0)
    }

    @Test func fileNamesAreReadableSlugs() {
        #expect(TrainingPreset.fileName(for: "Fast character (768²)") == "fast-character-768.json")
        #expect(TrainingPreset.fileName(for: "///") == "preset.json")
    }

    @Test func folderSavesLoadsAndSkipsBrokenFiles() throws {
        let folder = tempDir()
        let library = TrainingPresetLibrary(folder: folder)
        #expect(library.load().presets.isEmpty)
        let url = try library.save(fast)
        #expect(url.lastPathComponent == "fast-character.json")
        try Data("not json".utf8).write(to: folder.appendingPathComponent("broken.json"))
        var quick = fast
        quick.name = "A quick one"
        _ = try library.save(quick)
        let loaded = library.load()
        #expect(loaded.presets.map(\.name) == ["A quick one", "Fast character"])
        #expect(loaded.skipped == ["broken.json"])
    }

    @Test func importCopiesAValidFileAndRefusesOthers() throws {
        let library = TrainingPresetLibrary(folder: tempDir())
        let outside = tempDir().appendingPathComponent("shared.json")
        try fast.encoded().write(to: outside)
        let imported = try library.importFile(outside)
        #expect(imported == fast)
        #expect(library.load().presets == [fast])
        let junk = tempDir().appendingPathComponent("junk.json")
        try Data("{}".utf8).write(to: junk)
        #expect(throws: TrainingPreset.Failure.self) { try library.importFile(junk) }
        #expect(library.load().presets.count == 1)
    }
}

@Suite struct TrainingPreviewTests {
    @Test func testImagesUseTheTurboWhenItsFilesAreThere() {
        let u = URL(fileURLWithPath: "/tmp/x")
        var r = TrainingRequest(baseModel: u, dataset: u, output: u)
        let turbo = r.sampleRecipe(turboAvailable: true)
        #expect(turbo == .init(usesTurbo: true, steps: 4, cfg: 1, slg: .off))
        let base = r.sampleRecipe(turboAvailable: false)
        #expect(base == .init(usesTurbo: false, steps: r.sampleSteps, cfg: r.sampleCFG, slg: .official))
        r.sampleTurbo = false
        #expect(!r.sampleRecipe(turboAvailable: true).usesTurbo)
        r.sampleTurbo = true
        r.mode = .edit  // edit references stay on the Base flow sampler
        #expect(!r.sampleRecipe(turboAvailable: true).usesTurbo)
    }

    @Test func savingMemoryFollowsThePresetOnlyOnBigMacs() {
        let fast = TrainingPreset.fastCharacter
        #expect(fast.gradientCheckpointing == false)
        #expect(fast.savesMemory(physicalMemory: 192 << 30) == false)
        #expect(fast.savesMemory(physicalMemory: 36 << 30) == true)  // under 64 GB: always save memory
        var unset = fast
        unset.gradientCheckpointing = nil
        #expect(unset.savesMemory(physicalMemory: 192 << 30) == nil)  // keep whatever is set
    }
}
