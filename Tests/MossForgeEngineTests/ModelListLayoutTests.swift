import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

/// The Models screen's list: files grouped by folder, folders collapsed and reordered, and a wildcard search.
@Suite("ModelListLayout — folders, order, search")
struct ModelListLayoutTests {
    private func lora(_ path: String, steps: Int? = nil, notes: String? = nil) -> ModelItem {
        ModelItem(
            url: URL(fileURLWithPath: "/m/lora/\(path).safetensors"), relativePath: "lora/\(path).safetensors", kind: .lora,
            sidecar: ModelSidecar(families: [.sft], distill: steps.map { DistillInfo(steps: $0, route: .flow) }, notes: notes),
            hasSavedSidecar: false, sizeBytes: 1, summary: "LoRA · rank 128")
    }

    private var items: [ModelItem] {
        [
            lora("akhaliq/akhaliq-4step-sft", steps: 4), lora("kijai/debanding", notes: "Removes stripes\nin skies"), lora("loose"),
            lora("styles/GrokStyle"), lora("styles/LexiVision-M-Style"), lora("turbovariants/Turbo-4Steps-SFT-Merge", steps: 4),
        ]
    }

    /// Rows as text: `>folder matching/total`, or the item's name.
    private func text(_ rows: [ModelListRow]) -> [String] {
        rows.map {
            switch $0 {
            case .folder(let f): ">\(f.name) \(f.matching)/\(f.total)"
            case .item(let i): i.name
            }
        }
    }

    private func folders(_ layout: ModelListLayout, _ search: String = "") -> [String] {
        layout.rows(items, kind: .lora, search: ModelSearch(search)).compactMap { if case .folder(let f) = $0 { f.name } else { nil } }
    }

    private func found(_ search: String) -> [String] { items.filter(ModelSearch(search).matches).map(\.name) }

    // MARK: folders

    @Test func looseFilesComeFirstThenFoldersInNameOrder() {
        #expect(text(ModelListLayout().rows(items, kind: .lora)) == [
            "loose", ">akhaliq 1/1", "akhaliq-4step-sft", ">kijai 1/1", "debanding",
            ">styles 2/2", "GrokStyle", "LexiVision-M-Style", ">turbovariants 1/1", "Turbo-4Steps-SFT-Merge",
        ])
    }

    @Test func collapsedFolderHidesItsFilesButKeepsItsHeader() {
        var layout = ModelListLayout()
        layout.toggle("styles", kind: .lora)
        #expect(layout.isCollapsed("styles", kind: .lora))
        #expect(!layout.isCollapsed("styles", kind: .dit))
        let rows = text(layout.rows(items, kind: .lora))
        #expect(rows.contains(">styles 2/2"))
        #expect(!rows.contains("GrokStyle"))
        layout.toggle("styles", kind: .lora)
        #expect(text(layout.rows(items, kind: .lora)).contains("GrokStyle"))
    }

    @Test func collapsingTheWholeKindHidesEverything() {
        var layout = ModelListLayout()
        layout.toggle(ModelListLayout.wholeKind, kind: .lora)
        #expect(layout.rows(items, kind: .lora).isEmpty)
    }

    @Test func revealOpensTheFolderAndTheKind() {
        var layout = ModelListLayout()
        layout.toggle(ModelListLayout.wholeKind, kind: .lora)
        layout.toggle("styles", kind: .lora)
        layout.toggle("kijai", kind: .lora)
        layout.reveal("lora/styles/GrokStyle.safetensors")
        #expect(!layout.isCollapsed(ModelListLayout.wholeKind, kind: .lora))
        #expect(!layout.isCollapsed("styles", kind: .lora))
        #expect(layout.isCollapsed("kijai", kind: .lora))
    }

    // MARK: order

    /// Dragged up, a folder lands before the one it's dropped on; dragged down, after it — so every place is reachable.
    @Test func droppingAFolderOnAnotherTakesItsPlace() {
        var layout = ModelListLayout()
        #expect(layout.landsAfter("turbovariants", onto: "akhaliq", items: items, kind: .lora) == false)
        layout.move("turbovariants", onto: "akhaliq", items: items, kind: .lora)
        #expect(folders(layout) == ["turbovariants", "akhaliq", "kijai", "styles"])
        #expect(layout.landsAfter("turbovariants", onto: "styles", items: items, kind: .lora) == true)
        layout.move("turbovariants", onto: "styles", items: items, kind: .lora)
        #expect(folders(layout) == ["akhaliq", "kijai", "styles", "turbovariants"])
        layout.move("akhaliq", onto: "kijai", items: items, kind: .lora)
        #expect(folders(layout) == ["kijai", "akhaliq", "styles", "turbovariants"])
    }

    @Test func droppingOnItselfOrOnNoFolderDoesNothing() {
        var layout = ModelListLayout()
        for (name, target) in [("kijai", "kijai"), ("kijai", ""), ("kijai", "gone"), ("gone", "kijai")] {
            #expect(layout.landsAfter(name, onto: target, items: items, kind: .lora) == nil)
            layout.move(name, onto: target, items: items, kind: .lora)
        }
        #expect(layout == ModelListLayout())
    }

    @Test func stepMovesOneFolderAndStopsAtTheEnds() {
        var layout = ModelListLayout()
        layout.step("styles", by: -1, items: items, kind: .lora)
        #expect(folders(layout) == ["akhaliq", "styles", "kijai", "turbovariants"])
        layout.step("akhaliq", by: -1, items: items, kind: .lora)
        layout.step("turbovariants", by: 1, items: items, kind: .lora)
        #expect(folders(layout) == ["akhaliq", "styles", "kijai", "turbovariants"])
    }

    @Test func newFoldersGoLastAndRemovedOnesAreIgnored() {
        var layout = ModelListLayout()
        layout.folderOrder["lora"] = ["styles", "gone", "akhaliq"]
        #expect(folders(layout) == ["styles", "akhaliq", "kijai", "turbovariants"])
    }

    @Test func survivesARoundTripAndUnreadableData() throws {
        var layout = ModelListLayout()
        layout.toggle("styles", kind: .lora)
        layout.step("styles", by: -1, items: items, kind: .lora)
        #expect(ModelListLayout(data: layout.data) == layout)
        #expect(ModelListLayout(data: Data()) == ModelListLayout())
    }

    // MARK: search

    @Test func plainTextMatchesAnywhereIgnoringCase() {
        #expect(found("STYLE") == ["GrokStyle", "LexiVision-M-Style"])
        #expect(found("  ") == items.map(\.name))
        #expect(found("nothing-here").isEmpty)
    }

    @Test func starAndQuestionMarkAreWildcards() {
        #expect(found("turbo*merge") == ["Turbo-4Steps-SFT-Merge"])
        #expect(found("lexi*style") == ["LexiVision-M-Style"])
        #expect(found("?step-sft") == ["akhaliq-4step-sft"])
        #expect(found("*") == items.map(\.name))
    }

    @Test func otherPunctuationIsLiteral() {
        #expect(found(".").isEmpty)
        #expect(found("[a-z]").isEmpty)
        #expect(found("(").isEmpty)
    }

    @Test func everyWordMustMatchButInAnyField() {
        #expect(found("styles grok") == ["GrokStyle"])
        #expect(found("turbovariants sft") == ["Turbo-4Steps-SFT-Merge"])
        #expect(found("styles akhaliq").isEmpty)
    }

    @Test func folderNameBadgesAndNotesAreSearched() {
        #expect(found("kijai") == ["debanding"])
        #expect(found("stripes*skies") == ["debanding"])
        #expect(found("rank") == items.map(\.name))
    }

    @Test func searchShowsOnlyMatchingFoldersWithCounts() {
        #expect(text(ModelListLayout().rows(items, kind: .lora, search: ModelSearch("grok"))) == [">styles 1/2", "GrokStyle"])
    }

    /// Results inside a collapsed folder still show; closing one during a search is temporary (`closed`).
    @Test func searchOpensCollapsedFoldersUnlessClosedDuringIt() {
        var layout = ModelListLayout()
        layout.toggle("styles", kind: .lora)
        layout.toggle(ModelListLayout.wholeKind, kind: .lora)
        let search = ModelSearch("grok")
        #expect(text(layout.rows(items, kind: .lora, search: search)) == [">styles 1/2", "GrokStyle"])
        var during = ModelListLayout(folderOrder: layout.folderOrder)
        during.toggle("styles", kind: .lora)
        #expect(text(layout.rows(items, kind: .lora, search: search, closedInSearch: during.collapsed)) == [">styles 1/2"])
    }
}
