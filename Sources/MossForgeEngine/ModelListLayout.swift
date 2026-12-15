import Foundation
import MossForgeCore

/// The Models screen's search. Words are separated by spaces and must all match, each in any of a file's
/// name, folder, family, Turbo recipe, summary (precision, rank) or notes. A word matches anywhere in the
/// text, ignoring case and accents; `*` stands for any run of characters and `?` for exactly one.
public struct ModelSearch: Sendable, Equatable {
    private let patterns: [String]

    public init(_ text: String = "") {
        patterns = text.split(whereSeparator: \.isWhitespace).map {
            NSRegularExpression.escapedPattern(for: Self.fold(String($0)))
                .replacingOccurrences(of: "\\*", with: ".*").replacingOccurrences(of: "\\?", with: ".")
        }
    }

    public var isEmpty: Bool { patterns.isEmpty }

    public func matches(_ item: ModelItem) -> Bool {
        guard !isEmpty else { return true }
        var fields = [item.name, item.folder, item.summary] + item.sidecar.families.map(\.displayName)
        if let d = item.sidecar.distill { fields.append("Turbo \(d.steps)") }
        if let notes = item.sidecar.notes { fields.append(notes.replacingOccurrences(of: "\n", with: " ")) }
        let folded = fields.map(Self.fold)
        return patterns.allSatisfy { p in folded.contains { $0.range(of: p, options: .regularExpression) != nil } }
    }

    private static func fold(_ s: String) -> String { s.folding(options: [.caseInsensitive, .diacriticInsensitive], locale: nil) }
}

/// One line of the Models list: a folder's header, or a file.
public enum ModelListRow: Identifiable, Sendable, Equatable {
    public struct Folder: Sendable, Equatable {
        /// Path under the kind's root, e.g. `styles` or `styles/film`.
        public var name: String
        /// Files that match the search, of all the files in the folder.
        public var matching: Int
        public var total: Int
        public var isCollapsed: Bool
    }

    case folder(Folder)
    case item(ModelItem)

    /// A trailing slash keeps folder ids apart from file ids.
    public var id: String {
        switch self {
        case .folder(let f): f.name + "/"
        case .item(let i): i.id
        }
    }
}

/// How the Models list is arranged: which folders are collapsed, and the order they were dragged into.
/// Display only — nothing moves on disk.
public struct ModelListLayout: Codable, Sendable, Equatable {
    /// Stands for a kind's whole section in `toggle` / `isCollapsed`.
    public static let wholeKind = ""

    /// Collapsed folders as `<kind>/<folder>` (`<kind>/` for the whole section).
    public var collapsed: Set<String> = []
    /// Folder names per kind (`dit`, `lora`), in display order. Folders not listed follow in name order.
    public var folderOrder: [String: [String]] = [:]

    public init(collapsed: Set<String> = [], folderOrder: [String: [String]] = [:]) {
        self.collapsed = collapsed
        self.folderOrder = folderOrder
    }

    /// Stored form (preferences); unreadable data gives the default layout.
    public init(data: Data) { self = (try? JSONDecoder().decode(Self.self, from: data)) ?? Self() }
    public var data: Data { (try? JSONEncoder().encode(self)) ?? Data() }

    // MARK: collapsing

    public static func key(_ folder: String, _ kind: ModelItem.Kind) -> String { kind.rawValue + "/" + folder }

    public func isCollapsed(_ folder: String, kind: ModelItem.Kind) -> Bool { collapsed.contains(Self.key(folder, kind)) }

    public mutating func toggle(_ folder: String, kind: ModelItem.Kind) { collapsed.formSymmetricDifference([Self.key(folder, kind)]) }

    /// Open whatever hides the file at `relativePath` (an id from `ModelItem`).
    public mutating func reveal(_ relativePath: String) {
        let parts = relativePath.split(separator: "/")
        guard let root = parts.first else { return }
        let kind: ModelItem.Kind = root == ModelLibrary.ditFolder ? .dit : .lora
        collapsed.remove(Self.key(Self.wholeKind, kind))
        collapsed.remove(Self.key(parts.dropFirst().dropLast().joined(separator: "/"), kind))
    }

    // MARK: rows

    /// The folders that hold `items`, in display order.
    public func folders(_ items: [ModelItem], kind: ModelItem.Kind) -> [String] {
        let present = Set(items.map(\.folder)).subtracting([""])
        let saved = (folderOrder[kind.rawValue] ?? []).filter(present.contains)
        return saved + present.subtracting(saved).sorted { $0.localizedStandardCompare($1) == .orderedAscending }
    }

    /// The list for one kind: files outside any folder, then each folder's header and files. A search keeps
    /// only matching files and their folders, and opens them all except those in `closedInSearch`.
    public func rows(
        _ items: [ModelItem], kind: ModelItem.Kind, search: ModelSearch = ModelSearch(), closedInSearch: Set<String> = []
    ) -> [ModelListRow] {
        let closed = search.isEmpty ? collapsed : closedInSearch
        guard !closed.contains(Self.key(Self.wholeKind, kind)) else { return [] }
        let byFolder = Dictionary(grouping: items, by: \.folder)
        var out = (byFolder[""] ?? []).filter(search.matches).map(ModelListRow.item)
        for name in folders(items, kind: kind) {
            let all = byFolder[name] ?? []
            let matching = all.filter(search.matches)
            guard !matching.isEmpty else { continue }
            let isCollapsed = closed.contains(Self.key(name, kind))
            out.append(.folder(.init(name: name, matching: matching.count, total: all.count, isCollapsed: isCollapsed)))
            if !isCollapsed { out += matching.map(ModelListRow.item) }
        }
        return out
    }

    // MARK: reordering

    /// Where `folder` lands when dropped on `target`: after it when dragged down the list, before it when
    /// dragged up. `nil` when the drop does nothing.
    public func landsAfter(_ folder: String, onto target: String, items: [ModelItem], kind: ModelItem.Kind) -> Bool? {
        let order = folders(items, kind: kind)
        guard folder != target, let from = order.firstIndex(of: folder), let to = order.firstIndex(of: target) else { return nil }
        return from < to
    }

    /// Drop `folder` on `target` (its header or any of its files): it takes that folder's place.
    public mutating func move(_ folder: String, onto target: String, items: [ModelItem], kind: ModelItem.Kind) {
        guard landsAfter(folder, onto: target, items: items, kind: kind) != nil else { return }
        var order = folders(items, kind: kind)
        let to = order.firstIndex(of: target)!
        order.removeAll { $0 == folder }
        order.insert(folder, at: to)
        folderOrder[kind.rawValue] = order
    }

    /// Move a folder one place up (−1) or down (+1).
    public mutating func step(_ folder: String, by delta: Int, items: [ModelItem], kind: ModelItem.Kind) {
        var order = folders(items, kind: kind)
        guard let i = order.firstIndex(of: folder), order.indices.contains(i + delta) else { return }
        order.swapAt(i, i + delta)
        folderOrder[kind.rawValue] = order
    }
}
