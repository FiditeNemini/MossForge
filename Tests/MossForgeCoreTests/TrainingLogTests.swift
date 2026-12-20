import Foundation
import Testing

@testable import MossForgeCore

/// Settings → Training logs (opt-in): one plain-text log per run beside the checkpoints, flushed line
/// by line so the last line survives a crash or a memory kill.
@Suite struct TrainingLogTests {
    let output = URL(fileURLWithPath: "/m/lora/trained/fox.safetensors")

    func tempDir() -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("traininglog-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    @Test func offByDefault() {
        let r = TrainingRequest(baseModel: output, dataset: output, output: output)
        #expect(r.writesLog == false)
    }

    @Test func eachRunGetsItsOwnFileBesideTheCheckpoints() {
        var c = DateComponents()
        (c.year, c.month, c.day, c.hour, c.minute, c.second) = (2026, 12, 20, 14, 41, 10)
        let date = Calendar.current.date(from: c)!
        let url = TrainingLog.url(output: output, started: date)
        #expect(url.path == "/m/lora/trained/fox-checkpoints/logs/fox-20261220-144110.log")
    }

    @Test func linesAreOnDiskBeforeTheLogCloses() throws {
        let url = tempDir().appendingPathComponent("a/b/run.log")
        let log = try TrainingLog(url: url)
        log.write("first")
        log.write("second")
        // Read while the handle is still open, as after a crash.
        let text = try String(contentsOf: url, encoding: .utf8)
        let lines = text.split(separator: "\n")
        #expect(lines.count == 2)
        #expect(lines[0].hasSuffix("  first"))
        #expect(lines[1].hasSuffix("  second"))
        withExtendedLifetime(log) {}
    }

    @Test func gigabytesReadPlainly() {
        #expect(TrainingLog.gb(51_300_000_000) == "47.8 GB")
        #expect(TrainingLog.gb(0) == "0.0 GB")
    }

    @Test func stepLineCarriesLossTimingAndMemory() {
        let line = TrainingLog.stepLine(
            step: 12, total: 1000, loss: 0.41234, average: 0.4, sigma: 0.53, seconds: 3.21, bucket: "1024×1536",
            memory: .init(active: 1 << 30, cache: 2 << 30, peak: 3 << 30, footprint: 4 << 30))
        #expect(line == "step 12/1000  loss 0.4123  avg 0.4000  σ 0.53  3.21 s  1024×1536  "
            + "active 1.0 GB  cache 2.0 GB  peak 3.0 GB  footprint 4.0 GB")
    }

    @Test func headerDescribesTheRunWithoutCaptions() {
        var r = TrainingRequest(
            baseModel: URL(fileURLWithPath: "/m/dit/base.safetensors"), dataset: URL(fileURLWithPath: "/d/indie"),
            output: output, rank: 32, alpha: 32, steps: 1000, targets: .attentionAndFFN, saveEvery: 250, trigger: "indie")
        r.samplePrompts = ["secret prompt"]
        let lines = TrainingLog.header(request: r, imageCount: 12, system: .init(app: "0.2.18 (170)", os: "macOS 27.4", memoryGB: 192))
        let text = lines.joined(separator: "\n")
        #expect(text.contains("MossForge 0.2.18 (170)"))
        #expect(text.contains("192 GB"))
        #expect(text.contains("12 images"))
        #expect(text.contains("rank 32"))
        #expect(text.contains("1000 steps"))
        #expect(text.contains("1024²"))
        #expect(text.contains("gradient checkpointing on"))
        #expect(text.contains("base.safetensors"))
        #expect(!text.contains("secret prompt"))
        #expect(text.contains("test images: 1 at 512², 20 steps, CFG 3.0"))
        let turbo = TrainingLog.header(request: r, imageCount: 12, system: .init(app: "x", os: "y", memoryGB: 1), turboTests: true)
        #expect(turbo.contains("test images: 1 at 512², SFT + Turbo, 4 steps, CFG 1.0"))
    }

    @Test func processFootprintIsReadable() {
        #expect(TrainingLog.processFootprint() > 0)
    }
}
