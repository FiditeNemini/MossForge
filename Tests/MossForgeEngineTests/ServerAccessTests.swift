import Foundation
import MossForgeCore
import Network
import Testing

@testable import MossForgeEngine

@Suite struct ServerAccessTests {
    private let access = ServerAccess(token: "s3cret")

    private func status(_ headers: [String: String], thisMac: Bool, _ access: ServerAccess? = nil) -> Int? {
        (access ?? self.access).refusal(for: HTTPRequest(method: "POST", path: "/v1/moss/jobs", headers: headers), fromThisMac: thisMac)?.status
    }

    @Test(arguments: ["127.0.0.1:7860", "localhost:7860", "LOCALHOST", "[::1]:7860", "app.localhost:7860"])
    func thisMacNeedsNoToken(host: String) {
        #expect(status(["host": host], thisMac: true) == nil)
        #expect(status([:], thisMac: true) == nil)
        #expect(status(["host": host, "origin": "http://localhost:3000"], thisMac: true) == nil)  // a local web UI
    }

    @Test(arguments: ["https://evil.example", "null", "https://localhost.evil.example", "https://127.0.0.1.evil.example", "garbage"])
    func aWebsiteInALocalBrowserIsRefused(origin: String) {
        #expect(status(["host": "127.0.0.1:7860", "origin": origin], thisMac: true) == 403)
    }

    @Test(arguments: ["evil.example:7860", "127.0.0.1.evil.example", "localhost.evil.example", ""])
    func dnsRebindingIsRefused(host: String) {
        #expect(status(["host": host], thisMac: true) == 403)
    }

    @Test func otherDevicesNeedTheToken() {
        #expect(status(["host": "192.168.1.5:7860"], thisMac: false) == 401)
        for bad in ["Bearer wrong!", "Bearer s3cre", "Bearer s3crets", "Bearer ", "Bearer", "s3cret", "Basic s3cret"] {
            #expect(status(["host": "192.168.1.5:7860", "authorization": bad], thisMac: false) == 401)
        }
        #expect(status(["host": "192.168.1.5:7860", "authorization": "Bearer s3cret"], thisMac: false) == nil)
        #expect(status(["authorization": "bearer s3cret"], thisMac: false) == nil)
        // Pretending to be local in the headers doesn't help.
        #expect(status(["host": "127.0.0.1:7860", "origin": "http://localhost"], thisMac: false) == 401)
    }

    @Test func withoutATokenNoOtherDeviceIsAnswered() {
        for t in [nil, ""] as [String?] {
            #expect(status(["authorization": "Bearer "], thisMac: false, ServerAccess(token: t)) == 401)
            #expect(status(["authorization": "Bearer x"], thisMac: false, ServerAccess(token: t)) == 401)
        }
    }

    @Test func tokensAreLongAndDifferent() {
        let (a, b) = (ServerAccess.newToken(), ServerAccess.newToken())
        #expect(a.count == 32 && a.allSatisfy(\.isHexDigit))
        #expect(a != b)
    }

    @Test func loopbackPeersAreThisMac() throws {
        func end(_ h: NWEndpoint.Host) -> NWEndpoint { .hostPort(host: h, port: 1) }
        #expect(ServerAccess.isThisMac(end(.ipv4(.loopback))))
        #expect(ServerAccess.isThisMac(end(.ipv6(.loopback))))
        #expect(ServerAccess.isThisMac(end(.ipv6(try #require(IPv6Address("::ffff:127.0.0.1"))))))
        #expect(!ServerAccess.isThisMac(end(.ipv4(try #require(IPv4Address("192.168.1.9"))))))
        #expect(!ServerAccess.isThisMac(end(.ipv6(try #require(IPv6Address("::ffff:192.168.1.9"))))))
    }

    /// Through a real socket: a website is refused, curl is not, and the same port can be taken again at once
    /// (the app restarts the server when a setting changes).
    @Test func theListenerAppliesItAndRestartsOnItsPort() async throws {
        func server() -> MossHTTPServer {
            MossHTTPServer(router: MossServerRouter(engine: MossEngine(), modelsDirectory: FileManager.default.temporaryDirectory))
        }
        func get(_ port: UInt16, origin: String?) async throws -> Int? {
            var r = URLRequest(url: URL(string: "http://127.0.0.1:\(port)/health")!)
            if let origin { r.setValue(origin, forHTTPHeaderField: "Origin") }
            return (try await URLSession.shared.data(for: r).1 as? HTTPURLResponse)?.statusCode
        }
        let first = server()
        let port = try await first.start(port: 0, policy: NetworkPolicy())
        #expect(try await get(port, origin: nil) == 200)
        #expect(try await get(port, origin: "https://evil.example") == 403)
        first.stop()
        let second = server()
        #expect(try await second.start(port: port, policy: NetworkPolicy()) == port)
        defer { second.stop() }
        #expect(try await get(port, origin: nil) == 200)
    }

    /// `stop` lets go of the port a moment later, so an immediate restart used to fail now and then.
    @Test func quickRestartsNeverLoseThePort() async throws {
        let server = MossHTTPServer(router: MossServerRouter(engine: MossEngine(), modelsDirectory: FileManager.default.temporaryDirectory))
        let port = try await server.start(port: 0, policy: NetworkPolicy())
        for _ in 0..<200 {
            server.stop()
            #expect(try await server.start(port: port, policy: NetworkPolicy()) == port)
        }
        server.stop()
    }

    @Test func aPortSomeoneElseHoldsStillFails() async throws {
        func server() -> MossHTTPServer {
            MossHTTPServer(router: MossServerRouter(engine: MossEngine(), modelsDirectory: FileManager.default.temporaryDirectory))
        }
        let (holder, late) = (server(), server())
        let port = try await holder.start(port: 0, policy: NetworkPolicy())
        defer { holder.stop() }
        await #expect(throws: (any Error).self) { try await late.start(port: port, policy: NetworkPolicy()) }
        #expect(!late.isRunning)
    }
}

@Suite struct ServerSetupTests {
    private func setup(_ engine: MossEngine, minutes: Int = 10) -> ServerSetup {
        ServerSetup(engine: engine.id, modelsDirectory: URL(fileURLWithPath: "/m"), policy: NetworkPolicy(), port: 7860, token: "t", idleUnloadMinutes: minutes)
    }

    @Test func aNewEngineOfTheSameKindRestartsTheServerAndTheIdleClock() {
        // Both are called "stub": comparing names kept the server, and idle unload, on the old engine.
        let (old, new) = (MossEngine(), MossEngine())
        #expect(old.backendName == new.backendName)
        #expect(setup(new).needsRestart(from: setup(old)))
        #expect(setup(new).needsIdleRelease(from: setup(old)))
    }

    @Test func theSameEngineChangesNothing() {
        let engine = MossEngine()
        let copy = engine
        #expect(!setup(copy).needsRestart(from: setup(engine)))
        #expect(!setup(copy).needsIdleRelease(from: setup(engine)))
    }

    @Test func eachSettingDoesWhatItNeeds() {
        let base = setup(MossEngine())
        var idle = base
        idle.idleUnloadMinutes = 0
        #expect(!idle.needsRestart(from: base) && idle.needsIdleRelease(from: base))
        var port = base, lan = base, token = base, models = base
        port.port = 7861
        lan.policy = NetworkPolicy(egressAllowed: true)
        token.token = "u"
        models.modelsDirectory = URL(fileURLWithPath: "/n")
        for changed in [port, lan, token, models] {
            #expect(changed.needsRestart(from: base) && !changed.needsIdleRelease(from: base))
        }
    }
}
