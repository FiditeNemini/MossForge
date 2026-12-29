import Foundation

/// OpenMOSS's own SFT weights (any precision, or the Essentials download with the 4-step Turbo built in), told apart
/// from merges by file name. Two add-ons are for these only: Destripe (a merge may already have a debanding LoRA
/// built in, and correcting twice does harm) and the 15-pass recipe, whose student LoRA was trained on stock SFT.
public enum StockSFT {
    public static let destripePath = "lora/nynxz/nynxz-destripe-sft.safetensors"
    public static let studentPath = "lora/visualinference/visualinference-student-sft.safetensors"

    public static func matches(fileName: String) -> Bool {
        fileName.range(
            of: #"^moss_image_sft(_akhaliq-4step-sft)?_(bf16|fp16|fp32|int8|int8_convrot|fp8_scaled)\.safetensors$"#,
            options: [.regularExpression, .caseInsensitive]) != nil
    }

    /// `loras` plus Destripe at its author's strength (1.0 up to 768 px square, 1.5 above) — unchanged when they
    /// already have it or another debanding LoRA (Kijai's makes the same correction).
    public static func removingStripes(from loras: [LoRASpec], destripe: URL, pixels: Int = 1_048_576) -> [LoRASpec] {
        guard !loras.contains(where: { correctsStripes($0.url) }) else { return loras }
        return loras + [LoRASpec(url: destripe, strength: pixels <= 768 * 768 ? 1 : 1.5)]
    }

    /// By file name: "destripe" or "deband".
    public static func correctsStripes(_ lora: URL) -> Bool {
        let name = lora.lastPathComponent.lowercased()
        return name.contains("destripe") || name.contains("deband")
    }
}
