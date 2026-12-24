import Foundation
import MossForgeCore
import MossForgeEngine
import Observation

/// The Server screen's view of the **real** resident server: a `MossHTTPServer` (the same
/// listener + routes `moss-mlx serve` runs) over the live engine, with start/stop, the bind
/// host and a request log.
///
/// Local-first: with network access OFF (the default) it binds loopback only
/// (`127.0.0.1`), invisible to the LAN; turning access on in Settings rebinds to all
/// interfaces. The bind host is decided by `NetworkPolicy`, the single egress gate.
@MainActor
@Observable
final class ServerController {
    struct LogEntry: Identifiable {
        let id = UUID()
        let line: String
        let date = Date()
    }

    private(set) var running = false
    private(set) var log: [LogEntry] = []
    /// Last error surfaced to the UI (e.g. port in use).
    private(set) var lastError: String?

    private var server: MossHTTPServer?
    /// Shared with the app's own generation (`AppStore.inferenceQueue`).
    private let queue: InferenceQueue
    /// Kept across restarts, so a client polling a job still finds it after a setting changed.
    private let jobs = GenerationJobStore()
    private var engine = MossEngine()
    /// What the server was last set up with (`nil` before the first `attach`).
    private var setup: ServerSetup?

    init(queue: InferenceQueue) {
        self.queue = queue
    }

    /// Point the server at the current engine + settings. Restarts if anything it serves
    /// with changed while running.
    func attach(engine: MossEngine, settings: AppSettings) {
        let old = setup
        let new = ServerSetup(
            engine: engine.id, modelsDirectory: settings.modelsDirectory, policy: settings.networkPolicy, port: settings.serverPort,
            token: settings.serverToken, idleUnloadMinutes: settings.idleUnloadMinutes)
        self.engine = engine
        setup = new
        if old.map(new.needsIdleRelease(from:)) ?? true {
            // Covers in-app generation too: the queue is shared, so the clock is "no GPU job".
            let minutes = new.idleUnloadMinutes
            let queue = queue
            Task {
                await queue.setIdleRelease(after: minutes > 0 ? .seconds(minutes * 60) : nil) {
                    await engine.releaseResidentModels()
                }
            }
        }
        if running, old.map(new.needsRestart(from:)) ?? true { restart() }
    }

    var bindHost: String { (setup?.policy ?? NetworkPolicy()).serverBindHost }

    func toggle() { running ? stop() : start() }

    func restart() {
        stop()
        start()
    }

    func start() {
        guard server == nil, let setup else { return }
        lastError = nil
        guard let port = UInt16(exactly: setup.port), port > 0 else {
            lastError = "Invalid port \(setup.port)."
            return
        }
        let server = MossHTTPServer(router: MossServerRouter(
            engine: engine, modelsDirectory: setup.modelsDirectory, queue: queue, jobs: jobs))
        server.onLog = { [weak self] line in Task { @MainActor in self?.append(line) } }
        self.server = server
        running = true
        Task {
            do {
                try await server.start(port: port, policy: setup.policy, token: setup.token)
            } catch {
                lastError = "Failed to start: \(error.localizedDescription)"
                append("start failed — \(error.localizedDescription)")
                if self.server === server { self.server = nil; running = false }
            }
        }
    }

    func stop() {
        server?.stop()
        server = nil
        running = false
    }

    /// Entries kept in the scrollable request log (oldest dropped first).
    static let logLimit = 500

    func clearLog() { log.removeAll() }

    /// Chronological: newest last, like a terminal; the view follows the tail.
    private func append(_ line: String) {
        log.append(LogEntry(line: line))
        if log.count > Self.logLimit { log.removeFirst(log.count - Self.logLimit) }
    }
}
