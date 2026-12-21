import Foundation
import MLX
import MossForgeCore

/// `moss-mlx vae-memory`: peak memory of the VAE alone by image size, block by block against one graph, and
/// whether the two give the same numbers. Stops before anything over `ceiling`.
public enum VAEMemory {
    static let ceiling = 60 << 30

    public static func run(vae url: URL, sizes: [(Int, Int)], line: (String) -> Void) throws {
        Memory.cacheLimit = MossMemoryTier.cacheLimit()
        let vae = try FluxVAE.load(url: url)
        defer { FluxVAE.stagesBlocks = true }
        for (width, height) in sizes {
            let tokens = MLXRandom.normal([1, 128, height / 16, width / 16], key: MLXRandom.key(1))
            let image = MLXRandom.uniform(0..<1, [1, 3, height, width], key: MLXRandom.key(2))
            eval(tokens, image)
            for (name, work) in [("decode", { vae.decode(tokens) }), ("encode", { vae.encode(image) })] {
                var results: [MLXArray] = []
                for staged in [true, false] {
                    FluxVAE.stagesBlocks = staged
                    MLX.GPU.clearCache()
                    Memory.peakMemory = 0
                    let base = Memory.activeMemory, start = Date()
                    let out = work()
                    eval(out)
                    let extra = Memory.peakMemory - base
                    results.append(out)
                    line(String(format: "%dx%d %@ %@: +%.1f GB peak, %.2f s", width, height, name, staged ? "by block" : "one graph",
                        Double(extra) / 1_073_741_824, Date().timeIntervalSince(start)))
                    if extra > ceiling / 2 { line("stopping: near the ceiling"); return }
                }
                line("   largest difference \(abs(results[0] - results[1]).max().item(Float.self))")
            }
        }
    }
}
