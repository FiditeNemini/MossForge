import Foundation
import Testing

@testable import MossForgeCore
@testable import MossForgeEngine

@Suite("Joining LoRAs — one file that does what several did together")
struct LoRAJoinTests {
    // dim 4, ffn 6: qkv [12,4], o [4,4].
    private let config = MossDiTConfig(
        dim: 4, heads: 1, layers: 1, ffnDim: 6, latentChannels: 4, textDim: 4, freqDim: 4, ropeBase: 10000, textBlocks: 0, qkvLayout: .fused)
    private let shapes = ["layers.0.proj.qkv.weight": [12, 4], "layers.0.proj.o.weight": [4, 4], "layers.0.norm1.weight": [4]]

    private func file(_ dir: URL, _ name: String, _ t: [(String, [Int])], alpha: [String: Float] = [:]) throws -> URL {
        var seed: Float = Float(name.count)
        var out: [SafetensorsWriter.Tensor] = try t.map { key, shape in
            let v = (0..<shape.reduce(1, *)).map { _ -> Float in seed = (seed * 1.7 + 0.31).truncatingRemainder(dividingBy: 2); return seed - 1 }
            return .init(name: key, dtype: .float32, shape: shape, data: try SafetensorsCodec.encodeFloats(v, as: .float32))
        }
        for (k, v) in alpha { out.append(.init(name: k, dtype: .float32, shape: [], data: try SafetensorsCodec.encodeFloats([v], as: .float32))) }
        let url = dir.appendingPathComponent(name + ".safetensors")
        try SafetensorsWriter.write(out, to: url)
        return url
    }

    /// Σ strength · ΔW over the files, dense.
    private func delta(_ specs: [LoRASpec]) throws -> [String: [Float]] {
        var out = shapes.mapValues { [Float](repeating: 0, count: $0.reduce(1, *)) }
        for s in specs {
            let plan = try MossLoRAKeyMap.plan(url: s.url, config: config, targetShapes: shapes)
            let r = try SafetensorsReader(url: s.url)
            defer { r.close() }
            func read(_ n: String) throws -> [Float] { try SafetensorsCodec.decodeFloats(r.bytes(n), dtype: .float32) }
            for p in plan.parts {
                let w = Float(s.strength(forBlock: p.block)), down = try read(p.down)
                if p.kind == .weightDiff { for i in down.indices { out[p.target]![i] += w * down[i] }; continue }
                let up = try read(p.up), cols = down.count / p.rank
                for i in 0..<(up.count / p.rank) { for j in 0..<cols { for k in 0..<p.rank {
                    out[p.target]![(i + (p.rows?.lowerBound ?? 0)) * cols + j] += w * p.scale * up[i * p.rank + k] * down[k * cols + j]
                } } }
            }
        }
        return out
    }

    @Test func theJoinedFileAddsTheSameChangeAtStrengthOne() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("join-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        // One fused with an alpha and a norm diff, one split into q / k / v: the two layouts the Turbos come in.
        let m = "diffusion_model.layers.0.proj."
        let a = try file(dir, "a", [(m + "qkv.lora_down.weight", [2, 4]), (m + "qkv.lora_up.weight", [12, 2]), (m + "o.lora_down.weight", [1, 4]),
            (m + "o.lora_up.weight", [4, 1]), ("diffusion_model.layers.0.norm1.diff", [4])], alpha: [m + "qkv.alpha": 1])
        let b = try file(dir, "bbb", [(m + "q.lora_A.weight", [3, 4]), (m + "q.lora_B.weight", [4, 3]), (m + "v.lora_A.weight", [1, 4]), (m + "v.lora_B.weight", [4, 1])])
        let specs = [LoRASpec(url: a, strength: 0.75), LoRASpec(url: b, strength: 0.25)]
        let out = dir.appendingPathComponent("joined.safetensors")
        let r = try MossLoRAJoin.write(specs, config: config, targetShapes: shapes, to: out)
        #expect(r.layers == 2 && r.maxRank == 6)
        let want = try delta(specs), got = try delta([LoRASpec(url: out)])
        for k in shapes.keys { for (x, y) in zip(want[k]!, got[k]!) { #expect(abs(x - y) < 1e-5) } }
    }

    @Test func keysThatDontFitAreRefused() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("join-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let bad = try file(dir, "bad", [("other.block.lora_down.weight", [2, 4]), ("other.block.lora_up.weight", [4, 2])])
        #expect(throws: EngineError.self) { try MossLoRAJoin.write([LoRASpec(url: bad)], config: config, targetShapes: shapes, to: dir.appendingPathComponent("x.safetensors")) }
        let lokr = try file(dir, "lokr", [("diffusion_model.layers.0.proj.o.lokr_w1", [2, 2]), ("diffusion_model.layers.0.proj.o.lokr_w2", [2, 2])])
        #expect(throws: EngineError.self) { try MossLoRAJoin.write([LoRASpec(url: lokr)], config: config, targetShapes: shapes, to: dir.appendingPathComponent("x.safetensors")) }
    }

    @Test func itIsListedAsATurboForBothFamilies() throws {
        let mix = TurboMix(loras: [LoRASpec(url: URL(fileURLWithPath: "/l/a.safetensors"), strength: 0.75)], steps: 6, schedule: .simple)
        let s = ModelToolRequest.outputSidecar(source: ModelSidecar(families: [.base]), operation: .joinTurbo(mix), precision: .float32, sourceName: "base").sidecar
        #expect(Set(s.families) == [.base, .sft] && s.strength == 1)
        #expect(s.distill == DistillInfo(steps: 6, route: .flow, schedule: .simple))
        #expect(s.notes?.contains("a 0.75 · Euler · Simple · 6 steps") == true)
        let empty = ModelToolRequest(input: URL(fileURLWithPath: "/b"), operation: .joinTurbo(TurboMix()), precision: .float32, output: URL(fileURLWithPath: "/o"))
        #expect(throws: EngineError.self) { try empty.validate() }
    }
}
