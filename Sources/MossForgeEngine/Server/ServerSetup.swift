import Foundation
import MossForgeCore

/// What the app's resident server was started with, and what a change to it means.
public struct ServerSetup: Sendable, Equatable {
    /// `MossEngine.id`: a new engine (Settings → Memory, other component files, models just downloaded) has the same
    /// backend name as the old one, so only its identity tells them apart.
    public var engine: ObjectIdentifier
    public var modelsDirectory: URL
    public var policy: NetworkPolicy
    public var port: Int
    public var token: String
    public var idleUnloadMinutes: Int

    public init(engine: ObjectIdentifier, modelsDirectory: URL, policy: NetworkPolicy, port: Int, token: String, idleUnloadMinutes: Int) {
        self.engine = engine
        self.modelsDirectory = modelsDirectory
        self.policy = policy
        self.port = port
        self.token = token
        self.idleUnloadMinutes = idleUnloadMinutes
    }

    /// A running server must restart to pick the change up.
    public func needsRestart(from old: ServerSetup) -> Bool {
        var same = old
        same.idleUnloadMinutes = idleUnloadMinutes
        return same != self
    }

    /// The idle clock must be set again: another delay, or another engine to unload.
    public func needsIdleRelease(from old: ServerSetup) -> Bool {
        engine != old.engine || idleUnloadMinutes != old.idleUnloadMinutes
    }
}
