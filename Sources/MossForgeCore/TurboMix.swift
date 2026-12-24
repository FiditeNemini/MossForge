import Foundation

/// Turbo LoRAs used together, each at its own strength, with the sampler settings that go with them.
public struct TurboMix: Sendable, Equatable, Codable {
    public var loras: [LoRASpec]
    public var steps: Int
    public var schedule: MossScheduleKind
    /// Euler a instead of Euler.
    public var ancestral: Bool

    public init(loras: [LoRASpec] = [], steps: Int = 6, schedule: MossScheduleKind = .official, ancestral: Bool = false) {
        self.loras = loras
        self.steps = steps
        self.schedule = schedule
        self.ancestral = ancestral
    }

    /// Without a Turbo a handful of steps at CFG 1 only gives a blur.
    public var isUsable: Bool { loras.contains { $0.strength != 0 } }

    public var summary: String {
        let names = loras.filter { $0.strength != 0 }
            .map { "\($0.url.deletingPathExtension().lastPathComponent) " + String(format: "%.2f", $0.strength) }
        return names.joined(separator: ", ") + " · \(ancestral ? "Euler a" : "Euler") · \(schedule.title) · \(steps) steps"
    }
}

extension MossScheduleKind {
    public var title: String { self == .official ? "MOSS" : "Simple" }
}

extension GenerationRequest {
    /// Run with these LoRAs in place of the standard Turbo, at CFG 1.
    public mutating func apply(_ mix: TurboMix) {
        variant = .sft
        distill = nil
        sampler = MossVariant.sft.defaults.sampler
        loras = mix.loras.filter { $0.strength != 0 }
        steps = mix.steps
        cfg = 1
        shift = 5
        schedule = mix.schedule
        ancestral = mix.ancestral
    }
}
