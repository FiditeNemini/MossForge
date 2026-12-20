import Foundation

// LoRA training profiles: MOSS layer sets (all-linear = attention + FFN), a run-length scale for the Train page's Quick /
// Standard / Detailed presets, and a checkpoint interval.

/// What kind of LoRA an image dataset is for. Each type fills the Train page's hyperparameters
/// with a starting point for that class of adapter; Custom leaves them as they are. The Quick /
/// Standard / Detailed presets stay the run-length (and resolution) axis beside it.
///
/// Each type is a measured 512² preset (`TrainingPreset.fastCharacter/fastConcept/fastStyle`, 2026-12-20/21):
/// - Character: identity lives in fine detail, so attention + FFN at rank 32, 3e-4, ~25 steps per image.
/// - Concept (an object, pose, outfit, action): composition, so attention only at rank 16, 4e-4, ~10 per image.
/// - Style: texture and palette everywhere, so attention + FFN at rank 32, 3e-4, ~15 per image.
public enum LoRATrainingProfile: String, Sendable, Codable, CaseIterable, Identifiable {
    case custom, character, concept, style

    public var id: String { rawValue }

    public struct Settings: Sendable, Equatable {
        public var rank: Int
        public var learningRate: Double
        public var steps: Int
        public var targets: LoRATargetSet
        public var factorization: LoRAFactorization
        /// Training resolution (side of the square pixel budget).
        public var resolution: Int
        /// About four checkpoints per run (each gets the test images).
        public var saveEvery: Int
    }

    public var title: String {
        switch self {
        case .custom: "Custom"
        case .character: "Character"
        case .concept: "Concept"
        case .style: "Style"
        }
    }

    public var summary: String {
        switch self {
        case .custom: "Every hyperparameter by hand."
        case .character:
            "One person or character, consistent from close-up to full body. Attention + FFN at rank 32 so "
                + "the face and build come through — at 512² with a higher learning rate, ~10 minutes for 12 images."
        case .concept:
            "An object, outfit, pose or action you can place in new scenes. Attention only at rank 16, so "
                + "it learns the idea without the training images' look — ~6 minutes for 20 images."
        case .style:
            "A look — medium, brushwork, palette, lighting — applied to any subject. Attention + FFN at rank 32 "
                + "so texture transfers — ~10 minutes for 20 images."
        }
    }

    /// How to caption this kind of dataset (the part people most often get wrong).
    public var captionTip: String {
        switch self {
        case .custom: ""
        case .character:
            "Start each caption with the trigger word, then describe the shot, pose, outfit and setting — "
                + "not the face or hair you want the LoRA to learn."
        case .concept:
            "Name the concept with the trigger word and describe everything else in the image, so only the "
                + "concept is tied to the trigger."
        case .style:
            "Describe the subject and scene plainly and leave the style out (or use only the trigger for it), "
                + "so the look attaches to the trigger rather than to the subjects."
        }
    }

    /// The dataset size this type is tuned for.
    public var recommendedImages: ClosedRange<Int> {
        switch self {
        case .custom, .character: 15...30
        case .concept: 15...40
        case .style: 20...50
        }
    }

    // Each type is its measured fast preset (`TrainingPreset.fastCharacter/fastConcept/fastStyle`, 2026-12-20/21
    // sweeps at 512², board `train-compare-512`).
    var preset: TrainingPreset {
        switch self {
        case .concept: .fastConcept
        case .style: .fastStyle
        case .custom, .character: .fastCharacter
        }
    }
    var rank: Int { preset.rank }
    var targets: LoRATargetSet { preset.targets }
    var stepsPerImage: Int { preset.stepsPerImage ?? 25 }
    var learningRate: Double { preset.learningRate }
    var resolution: Int { preset.resolution }

    /// Steps stay within this band whatever the dataset size (before the run-length scale).
    public var stepBand: ClosedRange<Int> { self == .custom ? 1000...2500 : preset.stepRange }

    /// The run length before a dataset is picked.
    public var typicalSteps: Int {
        switch self {
        case .custom: 2000
        case .character: 300
        case .concept: 200
        case .style: 300
        }
    }

    /// The settings for a dataset of `imageCount` images (0 = not picked yet); `nil` for Custom.
    public func settings(imageCount: Int) -> Settings? {
        guard self != .custom else { return nil }
        let raw = imageCount > 0 ? imageCount * stepsPerImage : typicalSteps
        let steps = max(50, Self.round50(Double(min(max(raw, stepBand.lowerBound), stepBand.upperBound))))
        return Settings(
            rank: rank, learningRate: learningRate, steps: steps, targets: targets, factorization: .lora,
            resolution: resolution, saveEvery: max(50, Self.round50(Double(steps) / 4)))
    }

    static func round50(_ v: Double) -> Int { Int((v / 50).rounded()) * 50 }
}
