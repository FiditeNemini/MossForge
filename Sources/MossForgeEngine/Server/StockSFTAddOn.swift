import Foundation
import MossForgeCore

/// Generate's two add-ons for OpenMOSS's own SFT weights (`StockSFT`), as the server offers them. The app hides or greys
/// out what can't run; over HTTP the same rules refuse the request and say why.
enum StockSFTAddOn: CaseIterable {
    /// `remove_stripes`: the Destripe LoRA.
    case removeStripes
    /// `profile: "high"`: the 15-pass recipe (`HybridTurboSpec`).
    case highQuality

    /// `GenerationProfile.id` of the one profile the server takes.
    static let highQualityProfile = "high"
    /// Steps of the High quality recipe, for job progress (some take two passes: 15 in all).
    static let highQualitySteps = HybridTurboSpec(student: LoRASpec(url: URL(fileURLWithPath: StockSFT.studentPath))).steps

    var title: String { self == .removeStripes ? "Remove stripes" : "High quality (15 passes)" }
    var loraPath: String { self == .removeStripes ? StockSFT.destripePath : StockSFT.studentPath }
    /// Its group in Get Models.
    private var group: String { self == .removeStripes ? "destripe" : "high-quality" }

    func lora(in models: URL) -> URL { models.appendingPathComponent(loraPath) }

    /// Why it can't run from this models folder; `nil` = it can. The server always runs SFT and Turbo on the
    /// layout's SFT model, so that is the file `StockSFT` has to recognise.
    func unavailableReason(in models: URL) -> String? {
        guard let dit = MossModelLayout.find(.sftDiT, in: models), StockSFT.matches(fileName: dit.lastPathComponent) else {
            return "\(title) needs the standard SFT model (\(MossModelLayout.Component.sftDiT.candidates.joined(separator: " or ")))"
        }
        guard FileManager.default.fileExists(atPath: lora(in: models).path) else {
            return "\(title) needs \(loraPath), which isn't installed: get it in the app under Models → Get Models, "
                + "or with `mossforge models download --groups \(group)`"
        }
        return nil
    }

    func require(in models: URL) throws {
        if let reason = unavailableReason(in: models) { throw EngineError.invalidRequest(reason) }
    }

    /// The availability half of its `GET /v1/moss/options` entry.
    func availability(in models: URL) -> [String: Any] {
        guard let reason = unavailableReason(in: models) else { return ["available": true] }
        return ["available": false, "unavailable_reason": reason]
    }
}
