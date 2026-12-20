import AppKit
import Foundation
import MossForgeCore

/// Train → Preset files (`TrainingPreset`, `TrainingPresetLibrary`): apply, save, import and reveal the
/// presets in `<models>/presets/training/`.
extension AppStore {
    var trainPresetLibrary: TrainingPresetLibrary { TrainingPresetLibrary(models: settings.modelsDirectory) }

    func refreshTrainPresets() {
        let loaded = trainPresetLibrary.load()
        trainPresets = loaded.presets
        if !loaded.skipped.isEmpty { trainPresetStatus = "Skipped \(loaded.skipped.joined(separator: ", ")) — not a valid training preset." }
    }

    /// Fills the Train page from a preset file (steps scale to the dataset when the preset says so).
    func applyTrainPreset(_ p: TrainingPreset, imageCount: Int) {
        var d = trainDraft
        d.profile = p == .fastCharacter ? .character : .custom
        d.resolution = p.resolution
        d.rank = p.rank
        d.learningRate = p.learningRate
        d.targets = p.targets
        d.factorization = p.factorization
        d.lokrFactor = p.lokrFactor
        d.steps = p.steps(imageCount: imageCount)
        d.saveEvery = p.saveEvery(steps: d.steps)
        if let v = p.savesMemory(physicalMemory: MossMemoryTier.physicalMemory) { d.checkpointing = v }
        if let v = p.captionDropout { d.captionDropout = v }
        if let v = p.testSteps { d.testSteps = v }
        if let v = p.testResolution { d.testResolution = v }
        d.presetFile = p.name
        trainDraft = d
        trainPresetStatus = ""
    }

    /// The Train page's current settings as a preset (a fixed step count).
    func currentTrainPreset(named name: String) -> TrainingPreset {
        let d = trainDraft
        return TrainingPreset(
            name: name.trimmingCharacters(in: .whitespaces), summary: "Saved from the Train page.", resolution: d.resolution, rank: d.rank,
            learningRate: d.learningRate, targets: d.targets, factorization: d.factorization, lokrFactor: d.lokrFactor, steps: d.steps,
            checkpoints: d.saveEvery > 0 ? max(1, Int((Double(d.steps) / Double(d.saveEvery)).rounded())) : 0,
            gradientCheckpointing: d.checkpointing, captionDropout: d.captionDropout, testSteps: d.testSteps,
            testResolution: d.testResolution)
    }

    func saveTrainPreset(named name: String) {
        do {
            let url = try trainPresetLibrary.save(currentTrainPreset(named: name))
            trainDraft.presetFile = name.trimmingCharacters(in: .whitespaces)
            trainPresetStatus = "Saved \(url.lastPathComponent)."
        } catch { trainPresetStatus = error.localizedDescription }
        refreshTrainPresets()
    }

    func importTrainPresets(imageCount: Int) {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [.json]
        panel.allowsMultipleSelection = true
        panel.message = "Choose MossForge training preset files (.json)."
        guard panel.runModal() == .OK else { return }
        var imported: [TrainingPreset] = []
        var failed: [String] = []
        for url in panel.urls {
            do { imported.append(try trainPresetLibrary.importFile(url)) } catch {
                failed.append("\(url.lastPathComponent): \(error.localizedDescription)")
            }
        }
        refreshTrainPresets()
        if imported.count == 1 { applyTrainPreset(imported[0], imageCount: imageCount) }
        trainPresetStatus = ([imported.isEmpty ? nil : "Imported \(imported.map(\.name).joined(separator: ", "))."] + failed.map(Optional.some))
            .compactMap { $0 }.joined(separator: " ")
    }

    func revealTrainPresets() {
        let folder = trainPresetLibrary.folder
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        NSWorkspace.shared.activateFileViewerSelecting([folder])
    }
}
