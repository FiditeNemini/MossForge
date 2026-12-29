import Foundation
import Testing

@testable import MossForgeCore

/// The 15-pass hybrid Turbo (VisualInference/MOSS-Image-SFT-Turbo-MLX): a student LoRA draws the
/// composition, the full model takes the third step and the DPM-Solver++(2M) finish.
@Suite("HybridTurbo — student steps, one guided step, full-model finish")
struct HybridTurboTests {
    static let student = LoRASpec(url: URL(fileURLWithPath: "/tmp/student.safetensors"))

    static func request() -> GenerationRequest {
        var r = GenerationRequest(prompt: "a cat")
        r.apply(HybridTurboSpec(student: student))
        return r
    }

    @Test func planIsFifteenPassesOnTheOfficialGrid() {
        let plan = MossSamplerPlan(request: Self.request())
        let expected = [1, 0.983, 0.957, 0.919, 0.871, 0.791, 0.671, 0.536, 0.373, 0.193]
        #expect(plan.steps.count == 10 && plan.totalForwards == 15)
        for (step, sigma) in zip(plan.steps, expected) { #expect(abs(step.sigma - sigma) < 1e-9) }
        for (a, b) in zip(plan.steps, plan.steps.dropFirst()) { #expect(a.nextSigma == b.sigma) }
        #expect(plan.steps.last?.nextSigma == 0)
    }

    @Test func studentRunsWithoutGuidanceAndTheFullModelWithIt() {
        let steps = MossSamplerPlan(request: Self.request()).steps
        #expect(steps.map(\.usesStudent) == [true, true, false, true, true, true, false, false, false, false])
        for s in steps {
            #expect(s.usesNegative == !s.usesStudent)
            #expect(s.uncondSkipLayers == (s.usesStudent ? [] : [22]))
        }
        #expect(steps.map(\.solver) == Array(repeating: .euler, count: 6) + Array(repeating: .dpmpp2M, count: 4))
    }

    /// With few-step LoRAs as finishers nothing needs CFG: the student composes, they take over at σ 0.671.
    @Test func finisherLoRAsReplaceTheFullModel() throws {
        let finisher = LoRASpec(url: URL(fileURLWithPath: "/tmp/turbo.safetensors"), strength: 0.75)
        var r = GenerationRequest(prompt: "a cat")
        r.apply(HybridTurboSpec(student: Self.student, finishers: [finisher]))
        let plan = MossSamplerPlan(request: r)
        #expect(plan.totalForwards == 9 && r.steps == 9 && r.cfg == 1)
        #expect(plan.steps.map(\.usesStudent) == Array(repeating: true, count: 6) + Array(repeating: false, count: 3))
        #expect(plan.steps.allSatisfy { $0.solver == .euler && !$0.usesNegative })
        let tail = zip(plan.steps.suffix(3), [0.671, 0.463, 0.024])
        for (step, sigma) in tail { #expect(abs(step.sigma - sigma) < 1e-9) }
        try r.validate()
    }

    @Test func ordinaryRequestsAreUntouched() {
        let steps = MossSamplerPlan(request: GenerationRequest(prompt: "a cat")).steps
        #expect(steps.allSatisfy { !$0.usesStudent && $0.solver == .euler })
    }

    /// Values from the author's formula (moss_image_mlx/turbo.py, `sample`), computed in Python.
    @Test func dpmSolverCoefficientsMatchTheReference() {
        let first = MossGuidance.dpmpp2M(sigma: 0.671, nextSigma: 0.536, previousSigma: nil)
        #expect(abs(first.x - 0.536 / 0.671) < 1e-12 && first.older == 0)
        #expect(abs(first.clean - (0.464 - 0.329 * 0.536 / 0.671)) < 1e-12)
        let second = MossGuidance.dpmpp2M(sigma: 0.536, nextSigma: 0.373, previousSigma: 0.671)
        #expect(abs(second.x - (0.695895522388)) < 1e-9)
        #expect(abs(second.clean - (0.481609044411)) < 1e-9)
        #expect(abs(second.older - (-0.177504566799)) < 1e-9)
        let last = MossGuidance.dpmpp2M(sigma: 0.193, nextSigma: 0, previousSigma: 0.373)
        #expect(last.x == 0 && last.clean == 1 && last.older == 0)
    }

    /// If the clean estimate never changes, the solver stays on the straight line to it.
    @Test func constantCleanEstimateStaysOnTheFlowLine() {
        let (clean, noise) = (0.3, -1.2)
        let at = { (s: Double) in (1 - s) * clean + s * noise }
        let c = MossGuidance.dpmpp2M(sigma: 0.536, nextSigma: 0.373, previousSigma: 0.671)
        #expect(abs(c.x * at(0.536) + (c.clean + c.older) * clean - at(0.373)) < 1e-12)
    }

    @Test func refusesWhatItWasNotMadeFor() {
        #expect(throws: Never.self) { try Self.request().validate() }
        var noGuidance = Self.request()
        noGuidance.cfg = 1
        var ancestral = Self.request()
        ancestral.ancestral = true
        var edit = Self.request()
        edit.references = [URL(fileURLWithPath: "/tmp/a.png")]
        var base = Self.request()
        base.variant = .base
        for bad in [noGuidance, ancestral, edit, base] { #expect(throws: EngineError.self) { try bad.validate() } }
    }
}
