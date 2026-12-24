import Foundation
import MLX
import MLXRandom
import MossForgeCore
import MossForgeEngine

/// The GPU half of the smart merge (maths: `SmartMerge.swift` in Core; ported from the original
/// Python `moss_automerge.py`). Every pass streams one tensor of every model at a time.
extension MossModelTools {
    /// Rows a tensor is sketched to before the `rows × rows` products. Exact at or below it.
    static let sketchRows = 1024

    private final class Checkpoint {
        let plan: WeightLoadPlan
        let source: TensorSource
        init(_ url: URL) throws {
            if case .dit(_, let p) = try MossInspector.inspect(url), MossExport.isQuantized(p) {
                throw EngineError.invalidRequest("\(url.lastPathComponent) is quantized; its rounding would be merged as if it were training. Use the bf16, fp16 or fp32 file.")
            }
            plan = try MossWeightPlan.build(url: url, prefix: MossDiTConfig.keyPrefix(of: url))
            source = try TensorSource(url: url)
        }
        func tensor(_ key: String) throws -> MLXArray? { try WeightLoader.tensor(key, plan: plan, from: source)?.asType(.float32) }
        deinit { source.close() }
    }

    /// A buffer computed from the config, stored by some files and rounded to bf16 by others. Never merged.
    private static func isBuffer(_ key: String) -> Bool { key == "rope.bands" }

    private static func open(_ i: SmartMergeInputs) throws -> (base: Checkpoint, sft: Checkpoint, models: [Checkpoint], shapes: [String: [Int]]) {
        let base = try Checkpoint(i.base), sft = try Checkpoint(i.sft), models = try i.models.map(Checkpoint.init)
        let shapes = base.plan.logicalShapes
        for (url, c) in zip([i.sft] + i.models, [sft] + models) {
            let other = c.plan.logicalShapes
            let bad = shapes.filter { !isBuffer($0.key) && other[$0.key] != $0.value }.keys.sorted()
            guard bad.isEmpty else {
                throw EngineError.invalidRequest("\(url.lastPathComponent) isn't a full MOSS-Image model (\(bad.count) tensors missing or different, e.g. \(bad[0]))")
            }
        }
        return (base, sft, models, shapes)
    }

    /// `[SFT − Base, W_1 − Base, …]` flattened to `[n+1, count]`, plus Base itself.
    private static func rows(_ key: String, _ f: (base: Checkpoint, sft: Checkpoint, models: [Checkpoint], shapes: [String: [Int]])) throws -> (MLXArray, [MLXArray]) {
        let b = try f.base.tensor(key)!
        return (b, try ([f.sft] + f.models).map { try $0.tensor(key)! - b })
    }

    /// Double-precision inner products: float32 per short run on the GPU, summed on the CPU.
    private static func dot(_ a: MLXArray, _ b: MLXArray) -> Double {
        let p = (a * b).reshaped([-1])
        let run = 4096, whole = p.dim(0) / run * run
        var out = 0.0
        if whole > 0 { out += p[0..<whole].reshaped([-1, run]).sum(axis: 1).asArray(Float.self).reduce(0) { $0 + Double($1) } }
        if whole < p.dim(0) { out += Double(p[whole...].sum().item(Float.self)) }
        return out
    }

    static func analyseMerge(_ inputs: SmartMergeInputs, progress: ProgressHandler?) throws -> SmartMergeStats {
        let f = try open(inputs)
        let n = inputs.models.count
        let keys = f.shapes.keys.filter { !isBuffer($0) }.sorted()
        let steps = keys.count * 2
        func step(_ i: Int, _ what: String) throws {
            if Task.isCancelled { throw CancellationError() }
            if i % 4 == 0 { progress?(GenerationProgress(step: i, totalSteps: steps, message: what)) }
        }
        return try withBoundedCache {
            // Pass 1: each model's place between Base and SFT.
            var ss = 0.0, rounding = 0.0
            var dots = [Double](repeating: 0, count: n)
            for (i, key) in keys.enumerated() {
                try step(i, "finding each model's parents")
                try autoreleasepool {
                    let (b, d) = try rows(key, f)
                    ss += dot(d[0], d[0])
                    for m in 0..<n { dots[m] += dot(d[m + 1], d[0]) }
                    let ulp = MLXArray(Float(2)).pow(maximum(b.abs(), MLXArray(Float(1e-30))).log2().floor() - 7)
                    rounding += dot(ulp, ulp) / 12
                }
            }
            guard ss > 0 else { throw EngineError.invalidRequest("Base and SFT are identical") }
            let share = dots.map { $0 / ss }

            // Pass 2: the solver's products, on the own parts only.
            var energy = [Double](repeating: 0, count: n)
            var t: [String: [Double]] = [:], g: [String: [Double]] = [:]
            for (i, key) in keys.enumerated() {
                try step(keys.count + i, "comparing what they learned")
                guard f.shapes[key]!.count >= 2 else {
                    continue  // norms and biases: too small to matter to the ratios
                }
                try autoreleasepool {
                    let (_, d) = try rows(key, f)
                    let own = (0..<n).map { d[$0 + 1] - Float(share[$0]) * d[0] }
                    eval(own)
                    let group = SmartMergeStats.group(of: key)
                    var gram = [Double](repeating: 0, count: n * n)
                    for j in 0..<n { for k in j..<n { gram[j * n + k] = dot(own[j], own[k]); gram[k * n + j] = gram[j * n + k] } }
                    let r = own[0].dim(0)
                    func sketch(_ seed: UInt64) -> [MLXArray] {
                        guard r > sketchRows else { return own }
                        let s = (MLXRandom.bernoulli(0.5, [sketchRows, r], key: MLXRandom.key(seed)).asType(.float32) * 2 - 1) / Float(sketchRows).squareRoot()
                        return own.map { matmul(s, $0) }
                    }
                    let a = sketch(UInt64(2 * i)), bT = sketch(UInt64(2 * i + 1))
                    var tk = t[group] ?? Array(repeating: 0, count: n * n * n)
                    for m in 0..<n where gram[m * n + m] > 0 {
                        let e = gram[m * n + m]
                        let right = bT[m].T * Float(1 / e)
                        let p = (0..<n).map { matmul(a[$0], right) }
                        eval(p)
                        let norm = dot(p[m], p[m])
                        guard norm > 0 else { continue }
                        for j in 0..<n {
                            for k in j..<n {
                                let v = e * dot(p[j], p[k]) / norm
                                tk[(m * n + j) * n + k] += v
                                if k != j { tk[(m * n + k) * n + j] += v }
                            }
                        }
                    }
                    t[group] = tk
                    g[group] = zip(g[group] ?? Array(repeating: 0, count: n * n), gram).map(+)
                    for m in 0..<n { energy[m] += gram[m * n + m] }
                }
            }
            let groups = t.keys.sorted()
            for group in groups {
                t[group] = t[group]!.enumerated().map { idx, v in energy[idx / (n * n)] > 0 ? v / energy[idx / (n * n)] : 0 }
            }
            progress?(GenerationProgress(step: steps, totalSteps: steps, message: "done"))
            return SmartMergeStats(
                models: n, energy: energy, sftShare: share, roundingEnergy: rounding, groups: groups, t: groups.map { t[$0]! }, g: groups.map { g[$0]! })
        }
    }

    /// Self-check: three made-up finetunes with known parentage; returns the worst parentage error and the worst
    /// error of a merged file and of its LoRA (fused back onto SFT) against the formula.
    public static func smartMergeSelfTest() throws -> (share: Double, model: Float, lora: Float) {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("mf-smart-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let shapes: [String: [Int]] = [
            "layers.0.proj.qkv.weight": [192, 64], "layers.0.proj.o.weight": [64, 64], "layers.0.proj.ffn_up_gate.weight": [192, 64],
            "layers.0.proj.ffn_down.weight": [64, 96], "layers.0.norm1.weight": [64],
        ]
        var seed: UInt64 = 0
        func noise(_ s: [Int], _ scale: Float) -> MLXArray { seed += 1; return MLXRandom.normal(s, key: MLXRandom.key(seed)) * scale }
        let base = shapes.mapValues { noise($0, 0.05) }
        let step = shapes.mapValues { noise($0, 0.01) }
        let shares: [Float] = [0, 1, 0.5]
        let own = (0..<3).map { _ in shapes.mapValues { s in s.count == 2 ? matmul(noise([s[0], 4], 0.05), noise([4, s[1]], 0.05)) : noise(s, 0.001) } }
        func save(_ name: String, _ w: [String: MLXArray]) throws -> URL {
            let u = dir.appendingPathComponent(name + ".safetensors")
            try write(w, precision: .float32, to: u, op: "selftest")
            return u
        }
        func mix(_ level: Float, _ parts: [String: MLXArray]) -> [String: MLXArray] {
            Dictionary(uniqueKeysWithValues: shapes.keys.map { ($0, base[$0]! + level * step[$0]! + parts[$0]!) })
        }
        let zero = shapes.mapValues { MLXArray.zeros($0) }
        let inputs = try SmartMergeInputs(
            base: save("base", mix(0, zero)), sft: save("sft", mix(1, zero)), models: (0..<3).map { try save("m\($0)", mix(shares[$0], own[$0])) })
        let stats = try analyseMerge(inputs, progress: nil)
        let w = [0.7, 0.4, 0.2]
        var plan = SmartMergePlan(
            inputs: inputs, sftShare: stats.sftShare, sftLevel: 0.8,
            ratios: ["layers.0.attn": w, "layers.0.ffn": w, "other": w], product: .model)
        var parts = zero
        for (m, r) in w.enumerated() {
            for k in shapes.keys { parts[k] = parts[k]! + Float(r) * (own[m][k]! + (shares[m] - Float(stats.sftShare[m])) * step[k]!) }
        }
        func worst(_ got: [String: MLXArray], _ want: [String: MLXArray]) -> Float {
            shapes.keys.map { ((got[$0]! - want[$0]!).abs().max() / want[$0]!.abs().max()).item(Float.self) }.max()!
        }
        let out = dir.appendingPathComponent("out.safetensors"), lora = dir.appendingPathComponent("lora.safetensors")
        _ = try smartMerge(plan, precision: .float32, output: out, progress: nil)
        let modelError = max(
            worst(try WeightLoader.load(url: out, working: .float32).arrays, mix(0.8, parts)),
            worst(try mergedWeights(plan) { _ in .float32 }, mix(0.8, parts)))
        plan.product = .lora(rank: 32)
        _ = try smartMerge(plan, precision: .float32, output: lora, progress: nil)
        let config = MossDiTConfig(
            dim: 64, heads: 1, layers: 1, ffnDim: 96, latentChannels: 64, textDim: 64, freqDim: 64, ropeBase: 10000, textBlocks: 0, qkvLayout: .fused)
        var fused = mix(1, zero)
        try fuseLoRA(LoRASpec(url: lora), into: &fused, config: config)
        return (zip(stats.sftShare, shares).map { abs($0 - Double($1)) }.max()!, modelError, worst(fused, mix(1, parts)))
    }

    /// Σ ratio · own part for one tensor.
    private static func ownSum(_ key: String, _ plan: SmartMergePlan, _ d: [MLXArray], shape: [Int]) -> MLXArray {
        var own = MLXArray.zeros(shape)
        for (m, r) in (plan.ratios[SmartMergeStats.group(of: key)] ?? []).enumerated() where r != 0 {
            own = own + Float(r) * (d[m + 1] - Float(plan.sftShare[m]) * d[0])
        }
        return own
    }

    /// The merged DiT in memory, for test images: nothing is written to disk.
    static func mergedWeights(_ plan: SmartMergePlan, storing: (String) -> DType) throws -> [String: MLXArray] {
        let f = try open(plan.inputs)
        return try withBoundedCache {
            var out: [String: MLXArray] = [:]
            for key in f.shapes.keys.sorted() {
                if Task.isCancelled { throw CancellationError() }
                try autoreleasepool {
                    let w: MLXArray
                    if isBuffer(key) {
                        w = try f.base.tensor(key)!
                    } else {
                        let (b, d) = try rows(key, f)
                        w = (b + Float(plan.sftLevel) * d[0] + ownSum(key, plan, d, shape: b.shape)).asType(storing(key))
                    }
                    eval(w)
                    out[key] = w
                }
            }
            return out
        }
    }

    static func smartMerge(_ plan: SmartMergePlan, precision: WeightPrecision, output: URL, progress: ProgressHandler?) throws -> Extraction {
        let t0 = Date()
        let f = try open(plan.inputs)
        let keys = f.shapes.keys.sorted()
        var tensors: [SafetensorsWriter.Tensor] = []
        var builder: LoRABuilder?
        if case .lora(let rank) = plan.product { builder = LoRABuilder(rank: rank, cutoff: .fixed, precision: precision) }
        let layers = Dictionary(uniqueKeysWithValues: MossLoRAExtraction.plan(source: f.shapes, parent: f.shapes).layers.map { ($0.key, $0) })
        try withBoundedCache {
            for (i, key) in keys.enumerated() {
                if Task.isCancelled { throw CancellationError() }
                if i % 4 == 0 { progress?(GenerationProgress(step: i, totalSteps: keys.count + 1, message: builder == nil ? "merging" : "building the LoRA")) }
                try autoreleasepool {
                    if isBuffer(key) {
                        if builder == nil { tensors += try encode(key, f.base.tensor(key)!, precision: precision, keepFP32: true) }
                        return
                    }
                    let (b, d) = try rows(key, f)
                    let own = ownSum(key, plan, d, shape: b.shape)
                    if builder == nil {
                        tensors += try encode(key, b + Float(plan.sftLevel) * d[0] + own, precision: precision)
                    } else if let layer = layers[key] {
                        let energy = dot(own, own)
                        if energy > 0 { builder!.add(own, energy: energy, layer: layer) } else { builder!.unchanged += 1 }
                    }
                }
            }
        }
        progress?(GenerationProgress(step: keys.count, totalSteps: keys.count + 1, message: "writing \(output.lastPathComponent)"))
        let meta = ["produced_by": "MossForge", "op": "smart-merge", "precision": precision.rawValue, "recipe": plan.summary,
            "sft_level": builder == nil ? "\(plan.sftLevel)" : "none (load on Base or SFT)"]
        let bytes = try SafetensorsWriter.write(builder?.tensors ?? tensors, metadata: meta, to: output)
        return Extraction(result: Result(output: output, bytes: bytes, seconds: Date().timeIntervalSince(t0)), report: builder?.report ?? "")
    }
}
