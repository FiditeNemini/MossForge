import Foundation
import Network

/// Who the resident server answers.
///
/// - **Another device** (LAN access on) must send the access token: `Authorization: Bearer <token>`. OpenAI-style
///   clients do that with their API key field. Without a token set, only this Mac is answered.
/// - **This Mac** needs no token, but a web page open in a browser here doesn't count as this Mac: requests with a
///   website's `Origin`, or a `Host` that isn't this Mac's loopback name (DNS rebinding), are refused.
public struct ServerAccess: Sendable, Equatable {
    public let token: String?

    public init(token: String?) {
        self.token = token.flatMap { $0.isEmpty ? nil : $0 }
    }

    /// 128 random bits as hex, from the system's secure generator.
    public static func newToken() -> String {
        (0..<16).map { _ in String(format: "%02x", UInt8.random(in: .min ... .max)) }.joined()
    }

    /// The error to answer with, or `nil` when the request may go ahead.
    public func refusal(for request: HTTPRequest, fromThisMac: Bool) -> HTTPResponse? {
        if carriesToken(request) { return nil }
        guard fromThisMac else {
            var r = HTTPResponse.error(
                401, message: "this server needs its access token: send 'Authorization: Bearer <token>' (the token is on MossForge's Server page)")
            r.headers["WWW-Authenticate"] = "Bearer"
            return r
        }
        if let origin = request.headers["origin"], !Self.isLoopback(URLComponents(string: origin)?.host) {
            return .error(403, message: "requests from websites are refused (origin \(origin))")
        }
        if let host = request.headers["host"], !Self.isLoopback(URLComponents(string: "http://\(host)")?.host) {
            return .error(403, message: "unknown host '\(host)': use 127.0.0.1 or localhost, or send the access token")
        }
        return nil
    }

    private func carriesToken(_ request: HTTPRequest) -> Bool {
        guard let token, let header = request.headers["authorization"] else { return false }
        let parts = header.split(separator: " ", maxSplits: 1)
        guard parts.count == 2, parts[0].lowercased() == "bearer" else { return false }
        // Every byte is compared, so the time taken says nothing about how much of a guess was right.
        let (a, b) = (Array(token.utf8), Array(parts[1].utf8))
        guard a.count == b.count else { return false }
        return zip(a, b).reduce(UInt8(0)) { $0 | ($1.0 ^ $1.1) } == 0
    }

    /// Whether a connection's other end is this Mac over loopback.
    static func isThisMac(_ endpoint: NWEndpoint) -> Bool {
        guard case .hostPort(let host, _) = endpoint else { return false }
        switch host {
        case .ipv4(let a): return a.isLoopback
        case .ipv6(let a): return a.isLoopback || a.asIPv4?.isLoopback == true
        default: return false
        }
    }

    static func isLoopback(_ host: String?) -> Bool {
        guard let host = host?.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: "[]")), !host.isEmpty else { return false }
        if host == "localhost" || host.hasSuffix(".localhost") { return true }
        return IPv4Address(host)?.isLoopback == true || IPv6Address(host)?.isLoopback == true
    }
}
