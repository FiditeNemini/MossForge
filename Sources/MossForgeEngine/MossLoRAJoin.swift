import Foundation
import MossForgeCore

/// Several LoRAs in one file, each one's strength built in. Low-rank updates add by stacking their factors
/// (`up₁·down₁ + up₂·down₂ = [up₁ up₂]·[down₁ down₂]ᵀ`), so nothing is approximated. Split q / k / v updates land
/// on their rows of the fused qkv. fp32, like the Turbo files it's mostly for.
public enum MossLoRAJoin {
    public struct Report: Sendable, Equatable {
        public var bytes: Int
        public var layers: Int
        public var maxRank: Int
    }

    private struct Stack {
        /// `(rows covered, rank, up, down)`, up already scaled.
        var parts: [(rows: Range<Int>, rank: Int, up: [Float], down: [Float])] = []
        var rank: Int { parts.reduce(0) { $0 + $1.rank } }
    }

    @discardableResult
    public static func write(
        _ loras: [LoRASpec], config: MossDiTConfig, targetShapes: [String: [Int]], metadata: [String: String] = [:], to output: URL
    ) throws -> Report {
        var stacks: [String: Stack] = [:]
        var diffs: [String: [Float]] = [:]
        for spec in loras where spec.strength != 0 {
            let plan = try MossLoRAKeyMap.plan(url: spec.url, config: config, targetShapes: targetShapes)
            guard plan.unmapped.isEmpty else { throw EngineError.unmappedKeys(Array(plan.unmapped.prefix(8))) }
            let reader = try SafetensorsReader(url: spec.url)
            defer { reader.close() }
            let types = Dictionary(reader.descriptors.map { ($0.name, $0.dtype) }, uniquingKeysWith: { a, _ in a })
            func read(_ name: String) throws -> [Float] {
                guard let t = types[name].flatMap(TensorDType.init(rawValue:)) else {
                    throw EngineError.invalidRequest("\(spec.url.lastPathComponent): can't read \(name)")
                }
                return try SafetensorsCodec.decodeFloats(reader.bytes(name), dtype: t)
            }
            for part in plan.parts {
                if Task.isCancelled { throw CancellationError() }
                let strength = Float(spec.strength(forBlock: part.block))
                guard strength != 0 else { continue }
                switch part.kind {
                case .lowRank:
                    let scale = strength * part.scale
                    stacks[part.target, default: Stack()].parts.append(
                        (part.rows ?? 0..<targetShapes[part.target]![0], part.rank, try read(part.up).map { $0 * scale }, try read(part.down)))
                case .weightDiff, .biasDiff:
                    let d = try read(part.down).map { $0 * strength }
                    diffs[part.target] = diffs[part.target].map { zip($0, d).map(+) } ?? d
                case .kronecker, .hadamard:
                    throw EngineError.invalidRequest("\(spec.url.lastPathComponent) is a LoKr or LoHa file, which can't be joined into one LoRA")
                }
            }
        }
        guard !stacks.isEmpty else { throw EngineError.invalidRequest("these LoRAs change nothing") }

        var tensors: [SafetensorsWriter.Tensor] = []
        func add(_ name: String, _ shape: [Int], _ v: [Float]) throws {
            tensors.append(.init(name: name, dtype: .float32, shape: shape, data: try SafetensorsCodec.encodeFloats(v, as: .float32)))
        }
        for (target, stack) in stacks.sorted(by: { $0.key < $1.key }) {
            let (out, rank) = (targetShapes[target]![0], stack.rank)
            var up = [Float](repeating: 0, count: out * rank)
            var column = 0
            for p in stack.parts {
                for i in p.rows.indices { for k in 0..<p.rank { up[i * rank + column + k] = p.up[(i - p.rows.lowerBound) * p.rank + k] } }
                column += p.rank
            }
            let names = MossLoRAExtraction.names(for: .init(key: target, kind: .lowRank, shape: targetShapes[target]!))
            try add(names.down, [rank, targetShapes[target]![1]], stack.parts.flatMap(\.down))
            try add(names.up, [out, rank], up)
            try add(names.alpha, [], [Float(rank)])  // alpha = rank, so strength 1 is the mix
        }
        for (target, d) in diffs.sorted(by: { $0.key < $1.key }) {
            let kind: MossLoRAExtraction.Layer.Kind = target.hasSuffix(".bias") ? .biasDiff : .weightDiff
            try add(MossLoRAExtraction.names(for: .init(key: target, kind: kind, shape: targetShapes[target]!)).down, targetShapes[target]!, d)
        }
        let bytes = try SafetensorsWriter.write(tensors, metadata: metadata, to: output)
        return Report(bytes: bytes, layers: stacks.count, maxRank: stacks.values.map(\.rank).max() ?? 0)
    }
}
