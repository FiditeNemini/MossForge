import MossForgeCore

/// Where a flow-sampler Turbo LoRA goes: added into the DiT's weights as they load (Settings → Speed), or applied
/// beside them at every step like any other LoRA.
///
/// Merging saves each block its fp32 LoRA pass. The sum is done in fp32 and the weights are then held in the working
/// precision, so images differ slightly from the unmerged route. The data-space Turbo (lodestones') always stays
/// unmerged: its deltas are below the working precision.
public enum TurboMerge {
    public static func place(
        _ turbo: LoRASpec, merging: Bool, working: WeightPrecision
    ) -> (merged: LoRASpec?, runtime: [LoRASpec]) {
        let survives = working == .float16 || working == .float32  // bf16 rounds much of the delta away
        return merging && survives && turbo.strength != 0 ? (turbo, []) : (nil, [turbo])
    }
}
