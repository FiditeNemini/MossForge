import Foundation
import MossForgeCore
import Network

/// The resident server's transport: a dependency-free HTTP/1.1 listener on Apple's Network
/// framework that feeds `MossServerRouter`. Shared by the app's Server screen and the
/// headless `moss-mlx serve`.
///
/// Local-first: with network access off (`NetworkPolicy`, the default) it binds loopback
/// only, invisible to the LAN; with access on it binds all interfaces. `ServerAccess` decides
/// which requests are answered: other devices need the access token, websites are refused.
public final class MossHTTPServer: @unchecked Sendable {
    public let router: MossServerRouter
    /// Called (on the server's queue) for lifecycle events, job start/finish, and one line
    /// per request.
    public var onLog: (@Sendable (String) -> Void)? {
        didSet { router.events.setHandler(onLog) }
    }

    private let lock = NSLock()
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "mossforge.server", qos: .userInitiated)

    public init(router: MossServerRouter) {
        self.router = router
    }

    public var isRunning: Bool { lock.withLock { listener != nil } }

    /// Start listening and wait until ready. `port` 0 picks a free one; returns the bound port.
    /// `token` is what other devices must send; without one only this Mac is answered.
    @discardableResult
    public func start(port: UInt16, policy: NetworkPolicy, token: String? = nil) async throws -> UInt16 {
        guard !isRunning else { throw EngineError.invalidRequest("server already running") }
        // A listener that was just stopped lets go of its port a moment later: wait for it, for up to a second.
        for _ in 0..<20 {
            do { return try await listen(port: port, policy: policy, token: token) } catch let error as NWError {
                guard case .posix(.EADDRINUSE) = error else { throw error }
                try await Task.sleep(for: .milliseconds(50))
            }
        }
        return try await listen(port: port, policy: policy, token: token)
    }

    private func listen(port: UInt16, policy: NetworkPolicy, token: String?) async throws -> UInt16 {
        let nwPort = NWEndpoint.Port(rawValue: port) ?? .any
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let listener: NWListener
        if policy.egressAllowed {
            listener = try NWListener(using: params, on: nwPort)
        } else {
            // Pin the local endpoint to loopback so off-box connections are never accepted.
            params.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: nwPort)
            listener = try NWListener(using: params)
        }
        let access = ServerAccess(token: token)
        listener.newConnectionHandler = { [weak self] conn in self?.accept(conn, access) }
        lock.withLock { self.listener = listener }

        let bound: UInt16 = try await withCheckedThrowingContinuation { cont in
            let once = OnceFlag()
            listener.stateUpdateHandler = { [weak self] state in
                switch state {
                case .ready:
                    if once.claim() { cont.resume(returning: listener.port?.rawValue ?? port) }
                case .failed(let error):
                    self?.onLog?("listener failed — \(error.localizedDescription)")
                    self?.stop()
                    if once.claim() { cont.resume(throwing: error) }
                case .cancelled:
                    if once.claim() { cont.resume(throwing: EngineError.cancelled) }
                default:
                    break
                }
            }
            listener.start(queue: queue)
        }
        onLog?("listening on \(policy.serverBindHost):\(bound)")
        return bound
    }

    public func stop() {
        let l = lock.withLock { () -> NWListener? in
            defer { listener = nil }
            return listener
        }
        guard let l else { return }
        l.cancel()
        onLog?("stopped")
    }

    // MARK: - Connections

    private func accept(_ conn: NWConnection, _ access: ServerAccess) {
        conn.start(queue: queue)
        receive(conn, access, buffer: Data())
    }

    private func receive(_ conn: NWConnection, _ access: ServerAccess, buffer: Data) {
        conn.receive(minimumIncompleteLength: 1, maximumLength: 1 << 16) { [weak self] data, _, isComplete, error in
            guard let self else { conn.cancel(); return }
            var buf = buffer
            if let data { buf.append(data) }
            switch HTTPRequestParser.parse(buf) {
            case .complete(let request):
                self.respond(conn, access, to: request)
            case .invalid:
                self.send(.error(400, message: "malformed or oversized request"), on: conn)
            case .incomplete:
                if error != nil || isComplete { conn.cancel() } else { self.receive(conn, access, buffer: buf) }
            }
        }
    }

    private func respond(_ conn: NWConnection, _ access: ServerAccess, to request: HTTPRequest) {
        let router = router
        let refusal = access.refusal(for: request, fromThisMac: ServerAccess.isThisMac(conn.endpoint))
        // Holds the server until the reply is sent: a restart may drop it while this job runs.
        Task {
            let started = Date()
            let response = if let refusal { refusal } else { await router.handle(request) }
            let ms = Int(Date().timeIntervalSince(started) * 1000)
            // Status polling (MCP clients poll jobs every ~1.5 s) would drown the log; job
            // start/finish lines already come from the router.
            let polling = request.method == "GET" && response.status == 200
                && (request.path.hasPrefix(MossServerRouter.jobPrefix) || request.path == "/v1/status")
            if !polling {
                self.onLog?("\(response.status) · \(request.method) \(request.path) · \(ms)ms")
            }
            self.send(response, on: conn)
        }
    }

    private func send(_ response: HTTPResponse, on conn: NWConnection) {
        conn.send(content: response.serialized(), completion: .contentProcessed { _ in conn.cancel() })
    }
}

/// Resume-once guard for the start continuation (state updates can repeat).
private final class OnceFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    func claim() -> Bool { lock.withLock { defer { done = true }; return !done } }
}
