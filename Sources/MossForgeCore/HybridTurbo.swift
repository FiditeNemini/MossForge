import Foundation

/// The 15-pass hybrid Turbo: a student LoRA draws the composition without CFG, the full SFT model takes
/// the third step (where large lettering forms) and finishes the detail with four DPM-Solver++(2M) steps.
///
/// Adapted from felix-ab/moss-image-mlx `turbo.py` (Apache-2.0; weights
/// VisualInference/MOSS-Image-SFT-Turbo-MLX). The recipe is fixed: the student was trained on exactly
/// these σ, so steps and shift don't apply.
public struct HybridTurboSpec: Sendable, Equatable, Codable {
    /// Attached for the student's steps only. Must be a plain low-rank LoRA.
    public var student: LoRASpec
    /// Experimental: few-step LoRAs that finish instead of the full model, so no step needs CFG (9 passes).
    /// Attached for the finish only; plain low-rank LoRAs, like the student.
    public var finishers: [LoRASpec]

    public init(student: LoRASpec, finishers: [LoRASpec] = []) {
        self.student = student
        self.finishers = finishers
    }

    /// Composition steps, as indices on the official 50-step grid (the last is the hand-over).
    static let prefix = [0, 4, 9, 15, 21, 28, 35]
    /// The composition step the full model takes instead of the student.
    static let guidedStep = 2
    /// The full model's finish, on the same grid; then σ = 0.
    static let finish = [35, 40, 44, 47]
    /// The few-step LoRAs' finish: the last three of the official 8-step σ.
    static let turboFinish = [35, 42, 49]
    public var steps: Int { Self.prefix.count - 1 + (finishers.isEmpty ? Self.finish : Self.turboFinish).count }

    func plan(slg: SkipLayerGuidance) -> [MossSamplerStep] {
        let (prefix, turbo) = (Self.prefix, !finishers.isEmpty)
        let finish = turbo ? Self.turboFinish : Self.finish
        let grid = MossSchedule.pipelineSigmas(steps: 50, shift: 5)
        let sigmas = (prefix.dropLast() + finish).map { grid[$0] } + [0]
        return (0..<steps).map { i in
            let composing = i < prefix.count - 1
            let student = composing && (turbo || i != Self.guidedStep)
            let guided = !student && !turbo
            return MossSamplerStep(
                index: i, sigma: sigmas[i], nextSigma: sigmas[i + 1], timestep: 1000 * sigmas[i], usesNegative: guided,
                uncondSkipLayers: guided && slg.isActive(step: i, of: steps) ? slg.uncondSkipLayers : [], slgLayers: [],
                usesStudent: student, solver: composing || turbo ? .euler : .dpmpp2M)
        }
    }
}

/// How one step turns the predicted velocity into the next latent.
public enum MossSolver: String, Sendable, Equatable {
    case euler
    /// Second-order multistep on the clean estimate; its first step is first-order.
    case dpmpp2M
}

extension MossGuidance {
    /// DPM-Solver++(2M) on the flow path: `x_next = x·c.x + clean·c.clean + olderClean·c.older`, where
    /// `clean = x − σ·v` and `olderClean` is the previous step's (at `previousSigma`; nil = first step).
    public static func dpmpp2M(sigma: Double, nextSigma: Double, previousSigma: Double?) -> (x: Double, clean: Double, older: Double) {
        guard nextSigma > 0 else { return (0, 1, 0) }
        func lambda(_ s: Double) -> Double { log((1 - s) / s) }
        let ratio = nextSigma / sigma
        let k = (1 - nextSigma) - (1 - sigma) * ratio
        guard let previousSigma else { return (ratio, k, 0) }
        let r = (lambda(sigma) - lambda(previousSigma)) / (lambda(nextSigma) - lambda(sigma))
        return (ratio, k * (1 + 1 / (2 * r)), -k / (2 * r))
    }
}

extension GenerationRequest {
    /// Run as the hybrid Turbo: SFT, CFG 3 on the full model's steps, the official layer skip.
    public mutating func apply(_ hybrid: HybridTurboSpec) {
        self.hybrid = hybrid
        variant = .sft
        sampler = .flowEuler
        steps = hybrid.steps
        cfg = hybrid.finishers.isEmpty ? MossVariant.sft.defaults.cfg : 1
        shift = MossVariant.sft.defaults.shift
        slg = .official
    }

    func validateHybrid() throws {
        guard let hybrid else { return }
        func refuse(_ why: String) -> EngineError { .invalidRequest("the 15-pass Turbo \(why)") }
        guard variant == .sft, sampler == .flowEuler, distill == nil else { throw refuse("runs on SFT, without another Turbo") }
        guard cfg > 1 || !hybrid.finishers.isEmpty else { throw refuse("needs CFG above 1 for the full model's steps") }
        guard !ancestral else { throw refuse("can't add fresh noise at each step") }
        guard references.isEmpty, edit == nil else { throw refuse("can't edit images yet") }
    }
}
