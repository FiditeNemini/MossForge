import Foundation

// Ported from the Python moss_automerge.py (2026-12-25), which it is tested against.
//
// Every checkpoint is split as  W_i = Base + a_i·(SFT − Base) + own_i  (a_i = `sftShare`), and the result is
//     Base + level·(SFT − Base) + Σ_i w_i·own_i
// The ratios w minimise  Σ_i p_i·L_i(w) + μ·‖Σ w_j own_j‖²/s ,  0 ≤ w ≤ cap, where L_i is the share of model i's
// change lost to scaling and to the other models. p is the user's preference, μ the drift penalty.

/// Part of the network a preference applies to.
public struct MergeArea: Sendable, Identifiable {
    public var id: String
    public var title: String
    public var contains: @Sendable (String) -> Bool

    public init(id: String, title: String, contains: @escaping @Sendable (String) -> Bool) {
        self.id = id
        self.title = title
        self.contains = contains
    }

    public static let everything = MergeArea(id: "all", title: "Everything") { _ in true }

    /// What the Merge page offers as tick boxes. One entry = no tick boxes.
    public static let choices: [MergeArea] = [.everything]

    /// `layers.12.attn` → 12; nil for groups outside the DiT blocks.
    public static func block(of group: String) -> Int? {
        let p = group.split(separator: ".")
        return p.count > 1 && p[0] == "layers" ? Int(p[1]) : nil
    }
}

/// What the solver needs to know about the weights; measured once per set of models.
public struct SmartMergeStats: Sendable, Equatable, Codable {
    public var models: Int
    /// ‖own_i‖² over the whole model.
    public var energy: [Double]
    /// Where each model sits between Base (0) and SFT (1).
    public var sftShare: [Double]
    /// Expected ‖·‖² of one bf16 rounding pass.
    public var roundingEnergy: Double
    public var groups: [String]
    /// Per group, `n×n×n` row-major: ⟨own_j own_iᵀ, own_k own_iᵀ⟩ / ‖own_i own_iᵀ‖², weighted by the share of model
    /// i's change in that group.
    public var t: [[Double]]
    /// Per group, `n×n`: ⟨own_j, own_k⟩.
    public var g: [[Double]]

    public init(models: Int, energy: [Double], sftShare: [Double], roundingEnergy: Double, groups: [String], t: [[Double]], g: [[Double]]) {
        self.models = models
        self.energy = energy
        self.sftShare = sftShare
        self.roundingEnergy = roundingEnergy
        self.groups = groups
        self.t = t
        self.g = g
    }

    /// Nothing of its own beyond rounding: a plain Base/SFT blend.
    public func isPlainBlend(_ i: Int) -> Bool { energy[i] < 2.5 * roundingEnergy }

    /// The statistics group of a canonical DiT key: a block's attention or feed-forward half, or the rest.
    public static func group(of key: String) -> String {
        let p = key.split(separator: ".")
        guard p.count > 2, p[0] == "layers", Int(p[1]) != nil else { return "other" }
        return "layers.\(p[1])." + (key.contains(".ffn") ? "ffn" : "attn")
    }
}

public struct SmartMergeSolution: Sendable, Equatable {
    /// `[area][model]`.
    public var ratios: [[Double]]
    /// Percent of each model's own change predicted to survive. A weight-space estimate, not an image score;
    /// negative means drowned out.
    public var kept: [Double]
    var areaOfGroup: [String: Int]

    public func ratio(model: Int, group: String) -> Double { areaOfGroup[group].map { ratios[$0][model] } ?? 0 }
}

public enum SmartMergeSolver {
    public static let defaultDrift = 0.05

    /// `preferences[area][model]` ≥ 0; 0 leaves the model out of that area. A group belongs to the first area that
    /// contains it. `fixed` holds a model at a ratio the user chose; the others are solved around it.
    public static func solve(
        _ s: SmartMergeStats, preferences: [[Double]], areas: [MergeArea], fixed: [Int: Double] = [:],
        drift: Double = defaultDrift, cap: Double = 1
    ) -> SmartMergeSolution {
        let n = s.models
        let live = s.energy.filter { $0 > 0 }.sorted()
        // Median, so one oversized model can't set the scale.
        let scale = live.isEmpty ? 1 : (live[(live.count - 1) / 2] + live[live.count / 2]) / 2
        var areaOf: [String: Int] = [:]
        for g in s.groups { areaOf[g] = areas.firstIndex { $0.contains(g) } }

        var ratios: [[Double]] = []
        for a in areas.indices {
            let total = preferences[a].reduce(0, +)
            guard total > 0 else { ratios.append(Array(repeating: 0, count: n)); continue }
            let p = preferences[a].map { $0 / total }
            var h = [Double](repeating: 0, count: n * n), b = [Double](repeating: 0, count: n)
            for (gi, group) in s.groups.enumerated() where areaOf[group] == a {
                for j in 0..<n {
                    for k in 0..<n {
                        for i in 0..<n { h[j * n + k] += p[i] * s.t[gi][(i * n + j) * n + k] }
                        h[j * n + k] += drift * s.g[gi][j * n + k] / scale
                    }
                    b[j] += p[j] * s.t[gi][(j * n + j) * n + j]
                    for i in 0..<n where i != j { b[j] += p[i] * s.t[gi][(i * n + j) * n + i] }
                }
            }
            ratios.append(boxQP(h, b, cap: cap, allowed: p.map { $0 > 0 }, fixed: fixed))
        }

        var lost = [Double](repeating: 0, count: n)
        for (gi, group) in s.groups.enumerated() {
            let w = areaOf[group].map { ratios[$0] } ?? Array(repeating: 0, count: n)
            for i in 0..<n {
                func t(_ j: Int, _ k: Int) -> Double { s.t[gi][(i * n + j) * n + k] }
                lost[i] += t(i, i)
                for j in 0..<n {
                    lost[i] -= 2 * w[j] * t(j, i)
                    for k in 0..<n { lost[i] += w[j] * w[k] * t(j, k) }
                }
            }
        }
        return SmartMergeSolution(ratios: ratios, kept: lost.map { 100 * (1 - $0) }, areaOfGroup: areaOf)
    }

    /// `min wᵀHw − 2bᵀw`, `0 ≤ w ≤ cap`, by coordinate descent (convex).
    static func boxQP(_ h: [Double], _ b: [Double], cap: Double, allowed: [Bool], fixed: [Int: Double] = [:]) -> [Double] {
        let n = b.count
        var w = (0..<n).map { allowed[$0] ? fixed[$0] ?? 0 : 0 }
        for _ in 0..<20000 {
            var biggest = 0.0
            for j in 0..<n where allowed[j] && fixed[j] == nil && h[j * n + j] > 1e-15 {
                let hw = (0..<n).reduce(0) { $0 + h[j * n + $1] * w[$1] }
                let new = min(cap, max(0, w[j] + (b[j] - hw) / h[j * n + j]))
                biggest = max(biggest, abs(new - w[j]))
                w[j] = new
            }
            if biggest < 1e-10 { break }
        }
        return w
    }
}

/// The files an analysis reads.
public struct SmartMergeInputs: Sendable, Hashable, Codable {
    public var base: URL
    public var sft: URL
    public var models: [URL]
    public static let maxModels = 10

    public init(base: URL, sft: URL, models: [URL]) {
        self.base = base
        self.sft = sft
        self.models = models
    }

    public func validate() throws {
        guard (1...Self.maxModels).contains(models.count) else {
            throw EngineError.invalidRequest("a smart merge takes 1 to \(Self.maxModels) models")
        }
        let all = ([base, sft] + models).map(\.standardizedFileURL)
        guard Set(all).count == all.count else {
            throw EngineError.invalidRequest("Base, SFT and each model must be different files")
        }
    }
}

/// A solved merge, ready to write.
public struct SmartMergePlan: Sendable, Equatable, Codable {
    public enum Product: Sendable, Equatable, Codable {
        case model
        /// The models' own parts only (no SFT share), so it can go on stock Base or SFT.
        case lora(rank: Int)
    }
    public var inputs: SmartMergeInputs
    public var sftShare: [Double]
    public var sftLevel: Double
    /// Statistics group (`SmartMergeStats.group(of:)`) → one ratio per model.
    public var ratios: [String: [Double]]
    public var product: Product

    public init(inputs: SmartMergeInputs, sftShare: [Double], sftLevel: Double, ratios: [String: [Double]], product: Product) {
        self.inputs = inputs
        self.sftShare = sftShare
        self.sftLevel = sftLevel
        self.ratios = ratios
        self.product = product
    }

    /// The same recipe, written as something else.
    public func making(_ product: Product) -> SmartMergePlan {
        var plan = self
        plan.product = product
        return plan
    }

    public func validate(precision: WeightPrecision) throws {
        try inputs.validate()
        guard (0...1).contains(sftLevel) else { throw EngineError.invalidRequest("the SFT level must be 0…1") }
        guard sftShare.count == inputs.models.count, ratios.values.allSatisfy({ $0.count == inputs.models.count }) else {
            throw EngineError.invalidRequest("a smart merge needs one ratio per model")
        }
        if case .lora(let rank) = product {
            guard (1...1024).contains(rank) else { throw EngineError.invalidRequest("LoRA rank must be 1…1024 (got \(rank))") }
            guard [.bfloat16, .float16, .float32].contains(precision) else {
                throw EngineError.invalidRequest("a LoRA is saved as bf16, fp16 or fp32 (not \(precision.rawValue))")
            }
        }
    }

    /// `Portraits 0.45, Film 0.69` (mean over the groups).
    public var summary: String {
        inputs.models.enumerated().map { i, m in
            let mean = ratios.isEmpty ? 0 : ratios.values.reduce(0) { $0 + $1[i] } / Double(ratios.count)
            return m.deletingPathExtension().lastPathComponent + String(format: " %.2f", mean)
        }.joined(separator: ", ")
    }
}
