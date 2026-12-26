import Foundation

/// `mossforge-manifest.json` at the root of a model-bundle repo laid out like `models/`: download
/// groups (Essentials, SFT, Base, Turbo LoRAs, …) and every file's size and SHA-256.
public struct ModelBundleManifest: Codable, Sendable, Equatable {
    public struct Group: Codable, Sendable, Equatable, Identifiable {
        public var id: String
        public var title: String
        public var summary: String
        /// Selected by default in setup.
        public var `default`: Bool
        public var size: Int64

        public init(id: String, title: String, summary: String, default isDefault: Bool, size: Int64) {
            self.id = id
            self.title = title
            self.summary = summary
            self.default = isDefault
            self.size = size
        }
    }

    public struct File: Codable, Sendable, Equatable {
        /// Relative to `models/`.
        public var path: String
        public var group: String
        public var size: Int64
        public var sha256: String
        /// Set when the file comes from its author's repo instead of the bundle's.
        public var origin: Origin?

        public init(path: String, group: String, size: Int64, sha256: String, origin: Origin? = nil) {
            self.path = path
            self.group = group
            self.size = size
            self.sha256 = sha256
            self.origin = origin
        }
    }

    /// A file in someone else's Hugging Face repo, at a fixed commit.
    public struct Origin: Codable, Sendable, Equatable {
        public var repo: String
        public var revision: String
        public var path: String

        public init(repo: String, revision: String, path: String) {
            self.repo = repo
            self.revision = revision
            self.path = path
        }
    }

    /// A download the app adds to every bundle itself: a file MossForge may not mirror, fetched from its author.
    /// Not in the published manifest, because versions before 0.2.27 would look for it in the bundle and fail.
    public struct Companion: Sendable, Equatable {
        public var group: Group
        public var file: File

        public init(group: Group, file: File) {
            self.group = group
            self.file = file
        }

        /// What reference photos run through. Its page states no licence for the weights, so it is linked, not mirrored.
        public static let editLoRA = Companion(
            group: .init(
                id: "edit-lora", title: "Edit LoRA (chinoll)",
                summary: "Reference photos in Character Studio and Generate → Edit. Comes from the author's own page, "
                    + "which states no licence for it.",
                default: true, size: 297_382_216),
            file: .init(
                path: "lora/chinoll/chinoll-edit-sft.safetensors", group: "edit-lora", size: 297_382_216,
                sha256: "17a48b8c605dcffdedb92a2b887d18cf316505be90802717669fb6556098dcdf",
                origin: .init(
                    repo: "chinoll/Moss-Image-Edit", revision: "3be9c40037e1b89b17aa85ff6f8ee805872aa558",
                    path: "adapter_model.safetensors")))
    }

    public static let fileName = "mossforge-manifest.json"
    public static let format = "mossforge-models"

    public var format: String
    public var version: Int
    public var groups: [Group]
    public var files: [File]

    public init(format: String = ModelBundleManifest.format, version: Int = 1, groups: [Group], files: [File]) {
        self.format = format
        self.version = version
        self.groups = groups
        self.files = files
    }

    /// Decode and check: the right format, and only plain relative paths (it comes off the network).
    public static func decode(_ data: Data) throws -> ModelBundleManifest {
        let m: ModelBundleManifest
        do { m = try JSONDecoder().decode(ModelBundleManifest.self, from: data) } catch {
            throw EngineError.invalidRequest("the model bundle's manifest isn't readable: \(error)")
        }
        guard m.format == format else { throw EngineError.invalidRequest("not a MossForge model bundle (format '\(m.format)')") }
        for f in m.files where !isSafe(f.path) {
            throw EngineError.invalidRequest("the model bundle lists an unsafe path '\(f.path)'")
        }
        return m
    }

    /// `a/b/c.ext`: no leading `/` or `~`, no empty, `.` or `..` components.
    static func isSafe(_ path: String) -> Bool {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.hasPrefix("~") else { return false }
        return path.split(separator: "/", omittingEmptySubsequences: false).allSatisfy { !$0.isEmpty && $0 != "." && $0 != ".." }
    }

    /// With the companions the bundle doesn't already list: groups shown after the first (Essentials), files last, so a
    /// companion that can't be fetched never holds up the bundle's own.
    public func adding(companions: [Companion]) -> ModelBundleManifest {
        var m = self
        for c in companions where !files.contains(where: { $0.sha256 == c.file.sha256 }) {
            m.groups.insert(c.group, at: min(1, m.groups.count))
            m.files.append(c.file)
        }
        return m
    }

    /// Where a group's files come from, when that isn't the bundle.
    public func origin(ofGroup id: String) -> Origin? { files.first { $0.group == id && $0.origin != nil }?.origin }

    public var defaultGroups: Set<String> { Set(groups.filter(\.default).map(\.id)) }

    /// The groups' files that are missing, or on disk at a different size (a partial or older copy).
    public func pending(groups wanted: Set<String>, existingSizes: [String: Int64]) -> [File] {
        files.filter { wanted.contains($0.group) && existingSizes[$0.path] != $0.size }
    }
}

/// Where the bundle lives: a Hugging Face model repo (`owner/name`, Settings → Models) and revision.
public struct ModelBundleSource: Codable, Sendable, Equatable {
    public static let defaultRepo = "FiditeNemini/MossForge"

    public var repo: String
    public var revision: String
    /// `https://huggingface.co` — a `file://` folder in tests.
    public var endpoint: URL

    /// Accepts `owner/name` or a pasted `https://huggingface.co/owner/name` link.
    public init(repo: String = ModelBundleSource.defaultRepo, revision: String = "main", endpoint: URL = URL(string: "https://huggingface.co")!) {
        var r = repo.trimmingCharacters(in: .whitespacesAndNewlines)
        for prefix in ["https://huggingface.co/", "http://huggingface.co/", "huggingface.co/"] where r.hasPrefix(prefix) {
            r = String(r.dropFirst(prefix.count))
        }
        while r.hasSuffix("/") { r.removeLast() }
        self.repo = r
        self.revision = revision
        self.endpoint = endpoint
    }

    /// Exactly `owner/name`, both non-empty.
    public var isValid: Bool {
        let parts = repo.split(separator: "/", omittingEmptySubsequences: false)
        return parts.count == 2 && parts.allSatisfy { !$0.isEmpty && !$0.contains(" ") }
    }

    public var pageURL: URL { endpoint.appendingPathComponent(repo) }
    public var manifestURL: URL { url(for: ModelBundleManifest.fileName) }

    /// The file's own repo and commit when it has an `origin`, else this bundle.
    public func url(for file: ModelBundleManifest.File) -> URL {
        guard let o = file.origin else { return url(for: file.path) }
        return ModelBundleSource(repo: o.repo, revision: o.revision, endpoint: endpoint).url(for: o.path)
    }

    /// `<endpoint>/<repo>/resolve/<revision>/<path>`, each segment percent-encoded.
    public func url(for path: String) -> URL {
        path.split(separator: "/").reduce(endpoint.appendingPathComponent(repo).appendingPathComponent("resolve").appendingPathComponent(revision)) {
            $0.appendingPathComponent(String($1))
        }
    }
}
