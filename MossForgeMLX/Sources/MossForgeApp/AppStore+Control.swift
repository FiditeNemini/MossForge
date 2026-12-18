import Foundation
import MossForgeCore
import MossForgeEngine

/// ControlNet-style LoRAs (thedeoxen's MOSS-Image Control: canny, depth, pose, …): ai-toolkit edit
/// LoRAs that take a control map as Picture 1. Generate → Edit → Control picks one; Make Map turns a
/// photo in a well into the map (canny / pose / depth / normal in the engine, lineart / scribble on MLX).
extension AppStore {
    /// Installed control LoRAs, one per kind (the first file found), in `MossControlKind` order.
    var controlLoRAs: [(kind: MossControlKind, url: URL)] {
        var seen: [MossControlKind: URL] = [:]
        for url in availableLoRAs { if let k = editInfo(url).control, seen[k] == nil { seen[k] = url } }
        return MossControlKind.allCases.compactMap { k in seen[k].map { (k, $0) } }
    }

    /// The control LoRA in the stack at a non-zero strength.
    var activeControl: MossControlKind? {
        draft.loras.lazy.filter { $0.strength != 0 }.compactMap { self.editInfo($0.url).control }.first
    }

    /// Swap the stack's control LoRA for `kind`'s (at its trained strength, 1.0), or remove it. Other
    /// edit LoRAs leave too — a control LoRA reads Picture 1 as a map, not a photo to edit — and the
    /// layout goes back to Auto (ai-toolkit, from the file).
    func setControl(_ kind: MossControlKind?) {
        draft.loras.removeAll { editInfo($0.url).isEdit }
        if let kind, let url = controlLoRAs.first(where: { $0.kind == kind })?.url {
            draft.loras.append(.init(url: url, strength: 1))
            draft.editLayout = nil
        }
    }

    /// Where extracted maps live (kept, so a gallery image's sidecar can still find its reference).
    static var controlMapsDirectory: URL {
        FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("MossForge/ControlMaps", isDirectory: true)
    }

    /// Replace reference `index` with its `kind` map, made from the original photo when it's already a
    /// map (so new thresholds re-extract rather than run on edges).
    func extractControlMap(at index: Int, kind: MossControlKind) async throws {
        guard draft.references.indices.contains(index) else { return }
        let current = draft.references[index]
        let source = controlOriginals[current] ?? current
        let stem = source.deletingPathExtension().lastPathComponent
        let output = Self.controlMapsDirectory.appendingPathComponent("\(stem)-\(kind.rawValue)-\(UUID().uuidString.prefix(8)).png")
        let request = ControlMapRequest(
            image: source, kind: kind, output: output, cannyLow: cannyLow, cannyHigh: cannyHigh, models: settings.modelsDirectory)
        // Lineart / scribble run on the GPU: queue them behind generation like the other models.
        let (engine, queue) = (engine, inferenceQueue)
        let result = kind.runsOnBackend
            ? try await queue.run { try await engine.controlMap(request) }
            : try await engine.controlMap(request)
        guard draft.references.indices.contains(index), draft.references[index] == current else { return }
        draft.references[index] = result.url
        controlOriginals[result.url] = source
        if draft.editMask?.source == current { draft.editMask = nil }
    }

    /// Put the photo a map was made from back in its well.
    func restoreControlOriginal(at index: Int) {
        guard draft.references.indices.contains(index), let original = controlOriginals[draft.references[index]] else { return }
        draft.references[index] = original
    }
}
