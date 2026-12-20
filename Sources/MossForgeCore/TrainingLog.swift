import Darwin
import Foundation

/// Settings → Training logs (opt-in, `TrainingRequest.writesLog`): one plain-text log per run at
/// `<name>-checkpoints/logs/<name>-<yyyyMMdd-HHmmss>.log`. Each line is written and synced to disk
/// at once, so when the app is killed (a crash, or macOS ending it under memory pressure) the last
/// line shows how far the run got and what memory looked like. It holds settings, phases, per-step
/// loss / timing / memory and errors — never captions or test prompts.
public final class TrainingLog: @unchecked Sendable {
    public let url: URL
    private let handle: FileHandle
    private let lock = NSLock()
    private static let stamp: DateFormatter = {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        return f
    }()

    public init(url: URL) throws {
        self.url = url
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) { FileManager.default.createFile(atPath: url.path, contents: nil) }
        handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
    }

    deinit { try? handle.close() }

    /// Appends `"<timestamp>  <message>"` and syncs it to disk.
    public func write(_ message: String, at date: Date = Date()) {
        lock.lock()
        defer { lock.unlock() }
        let line = "\(Self.stamp.string(from: date))  \(message)\n"
        try? handle.write(contentsOf: Data(line.utf8))
        try? handle.synchronize()
    }

    /// `<dir>/<name>-checkpoints/logs/<name>-<yyyyMMdd-HHmmss>.log`.
    public static func url(output: URL, started: Date) -> URL {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "yyyyMMdd-HHmmss"
        let name = output.deletingPathExtension().lastPathComponent
        return output.deletingLastPathComponent().appendingPathComponent("\(name)-checkpoints/logs")
            .appendingPathComponent("\(name)-\(f.string(from: started)).log")
    }

    public struct System: Sendable, Equatable {
        public var app: String
        public var os: String
        public var memoryGB: Int
        public init(app: String, os: String, memoryGB: Int) {
            self.app = app
            self.os = os
            self.memoryGB = memoryGB
        }

        /// This process: bundle version, macOS version, installed memory.
        public static var current: System {
            let info = Bundle.main.infoDictionary
            let version = (info?["CFBundleShortVersionString"] as? String).map { v in
                (info?["CFBundleVersion"] as? String).map { "\(v) (\($0))" } ?? v
            } ?? "dev"
            let v = ProcessInfo.processInfo.operatingSystemVersion
            return System(app: version, os: "macOS \(v.majorVersion).\(v.minorVersion).\(v.patchVersion)",
                memoryGB: Int((Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824).rounded()))
        }
    }

    /// What the run is: app, Mac, settings, model and dataset size (no captions or prompts).
    /// `turboTests`: the test images run on SFT + the Turbo (`TrainingRequest.sampleRecipe`).
    public static func header(request r: TrainingRequest, imageCount: Int, system: System, turboTests: Bool = false) -> [String] {
        let side = Int(Double(r.pixels).squareRoot())
        let adapter = r.factorization == .lokr
            ? "LoKr factor \(r.lokrFactor <= 0 ? "auto" : "\(r.lokrFactor)")" : "rank \(r.rank) / alpha \(r.alpha)"
        var lines = [
            "MossForge \(system.app) training log — \(system.os), \(system.memoryGB) GB memory",
            "mode \(r.mode.rawValue), \(r.mode == .slider ? "no images" : "\(imageCount) images"), \(r.steps) steps, \(side)², "
                + "\(adapter), lr \(r.learningRate), \(r.targets.displayName), gradient checkpointing \(r.gradientCheckpointing ? "on" : "off")",
            "base model \(r.baseModel.lastPathComponent), output \(r.output.lastPathComponent), checkpoint every "
                + (r.saveEvery > 0 ? "\(r.saveEvery) steps" : "— (end only)"),
        ]
        let tests = r.mode == .slider ? r.sliderTestWeights.count : r.preparedSamplePrompts.count
        lines.append(tests > 0
            ? { let t = r.sampleRecipe(turboAvailable: turboTests)
                return "test images: \(tests) at \(Int(Double(r.samplePixels).squareRoot()))², \(t.usesTurbo ? "SFT + Turbo, " : "")\(t.steps) steps, CFG \(t.cfg)" }()
            : "test images: none")
        return lines
    }

    /// Memory at a point in the run, in bytes: MLX active / cache / peak and the process footprint
    /// (what macOS counts against the app — the number that gets it killed).
    public struct Memory: Sendable, Equatable {
        public var active: Int
        public var cache: Int
        public var peak: Int
        public var footprint: Int
        public init(active: Int, cache: Int, peak: Int, footprint: Int) {
            self.active = active
            self.cache = cache
            self.peak = peak
            self.footprint = footprint
        }

        public var description: String {
            "active \(gb(active))  cache \(gb(cache))  peak \(gb(peak))  footprint \(gb(footprint))"
        }
    }

    public static func stepLine(
        step: Int, total: Int, loss: Double, average: Double, sigma: Double, seconds: Double, bucket: String, memory: Memory
    ) -> String {
        String(format: "step %d/%d  loss %.4f  avg %.4f  σ %.2f  %.2f s  ", step, total, loss, average, sigma, seconds)
            + "\(bucket)  \(memory.description)"
    }

    public static func gb(_ bytes: Int) -> String { String(format: "%.1f GB", Double(bytes) / 1_073_741_824) }

    /// This process's physical footprint in bytes (Activity Monitor's "Memory").
    public static func processFootprint() -> Int {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Int(info.phys_footprint) : 0
    }
}
