import Foundation

/// One of the Merge page's fixed test images. The same prompts, sizes and seeds every time, so any difference
/// comes from the model. (Same suite as the Python benchmark's: don't edit
/// these, or old runs stop comparing; add new ones instead.)
public struct MergeTestPrompt: Sendable, Identifiable, Equatable {
    public var id: String
    public var title: String
    public var prompt: String
    /// Text that must be readable in the picture.
    public var expected: [String]
    public var seed: UInt64
    public var width = 896
    public var height = 1152
    /// What each piece of text should look like and where it goes.
    public var targets: [TextTarget] = []
    /// Added later, to separate models that all do well on the first four.
    public var hard = false

    public static let suite: [MergeTestPrompt] = [cover, coverProse, skin, candid, poster, menu, bottles, people]

    // One constant per image, prompts without `+`: as a single array literal, Swift 6.2 gave up type-checking it.
    private static let cover = MergeTestPrompt(id: "cover_layout", title: "Cover, placed text", prompt: coverLayout, expected: coverText.map(\.text), seed: 42)

    private static let coverProse = MergeTestPrompt(
        id: "cover_prose", title: "Cover, described text",
        prompt: """
        A photograph of a men's fashion magazine cover. The masthead reads "MERIDIAN" in large black serif letters across \
        the top. Under it, small capitals read "THE CRAFT ISSUE". On the left, a cover line reads "Hands That Build" and \
        below it "12 Makers to Watch". At the bottom right, small text reads "OCTOBER 2026". The cover portrait is a \
        seventy-year-old Black man with a short grey beard, deep wrinkles, visible pores and catchlights in his eyes, wearing \
        a navy work jacket against a pale grey studio background. Sharp editorial photography, 85mm lens.
        """,
        expected: ["MERIDIAN", "THE CRAFT ISSUE", "Hands That Build", "12 Makers to Watch", "OCTOBER 2026"], seed: 43)

    private static let skin = MergeTestPrompt(
        id: "skin", title: "Skin close-up",
        prompt: """
        Extreme close-up beauty photograph of a young woman's face with no makeup, natural skin texture with visible \
        pores, tiny blemishes, peach fuzz and light freckles, slightly chapped lips, individual eyelashes in focus, soft \
        daylight from the left, 100mm macro lens, unretouched.
        """,
        expected: [], seed: 44)

    private static let candid = MergeTestPrompt(
        id: "candid", title: "Street scene",
        prompt: """
        Candid full-body street photograph of two friends in their sixties laughing outside a shop, one holding a paper \
        coffee cup with both hands, the other pointing. The shop sign above the door reads "BAKERY" and a small sign in \
        the window reads "OPEN". Overcast light, 35mm documentary photography, natural colours, realistic hands.
        """,
        expected: ["BAKERY", "OPEN"], seed: 45)

    private static let poster: MergeTestPrompt = hard("poster", "Poster, placed type", posterLayout, posterText.map(posterTarget), seed: 46)

    private static let menu: MergeTestPrompt = hard("menu", "Chalkboard menu",
        """
        Straight-on photograph of a cafe chalkboard menu that fills the frame. At the top centre, large yellow hand-drawn block \
        capitals read "TODAY'S SPECIALS". Down the left side, in white chalk handwriting, three dishes one under another: \
        "Smoked Trout Toast", "Wild Mushroom Soup" and "Pear & Almond Tart". Down the right side, level with each dish, \
        its price in pink chalk numerals: "$18.50", "$12.25" and "$9.75". At the bottom centre, small light blue slanted \
        script reads "Ask about our oat milk". Nothing else is written on the board.
        """,
        [
            TextTarget("TODAY'S SPECIALS", in: .init(x: 0.25, y: 0, w: 0.5, h: 0.3), colour: .yellow, style: "large hand-drawn block capitals"),
            TextTarget("Smoked Trout Toast", in: .init(x: 0, y: 0.2, w: 0.55, h: 0.3), colour: .white, style: "chalk handwriting"),
            TextTarget("Wild Mushroom Soup", in: .init(x: 0, y: 0.35, w: 0.55, h: 0.3), colour: .white, style: "chalk handwriting"),
            TextTarget("Pear & Almond Tart", in: .init(x: 0, y: 0.5, w: 0.55, h: 0.3), colour: .white, style: "chalk handwriting"),
            TextTarget("$18.50", in: .init(x: 0.6, y: 0.2, w: 0.4, h: 0.3), colour: .pink, style: "chalk numerals"),
            TextTarget("$12.25", in: .init(x: 0.6, y: 0.35, w: 0.4, h: 0.3), colour: .pink, style: "chalk numerals"),
            TextTarget("$9.75", in: .init(x: 0.6, y: 0.5, w: 0.4, h: 0.3), colour: .pink, style: "chalk numerals"),
            TextTarget("Ask about our oat milk", in: .init(x: 0.25, y: 0.75, w: 0.5, h: 0.25), colour: .lightBlue, style: "small slanted script"),
        ], seed: 47)

    private static let bottles: MergeTestPrompt = hard("bottles", "Three labels",
        """
        Studio product photograph of three glass bottles standing in a row on a pale stone shelf, evenly spaced, soft daylight. The \
        left bottle is dark green, printed with "SAGE" in thin white sans-serif capitals and "No. 08" below it in small white \
        numerals. The middle bottle is amber with a cream paper label reading "Honey & Smoke" in black italic serif letters. The \
        right bottle is cobalt blue, printed with "TIDE" in bold yellow stencil capitals and "250 ml" below it in small white \
        sans-serif letters. No other text.
        """,
        [
            TextTarget("SAGE", in: .init(x: 0, y: 0.2, w: 0.36, h: 0.7), colour: .white, style: "thin sans-serif capitals"),
            TextTarget("No. 08", in: .init(x: 0, y: 0.2, w: 0.36, h: 0.75), colour: .white, style: "small numerals under SAGE"),
            TextTarget("Honey & Smoke", in: .init(x: 0.33, y: 0.2, w: 0.34, h: 0.7), colour: .black, style: "italic serif on a cream label"),
            TextTarget("TIDE", in: .init(x: 0.64, y: 0.2, w: 0.36, h: 0.7), colour: .yellow, style: "bold stencil capitals"),
            TextTarget("250 ml", in: .init(x: 0.64, y: 0.2, w: 0.36, h: 0.75), colour: .white, style: "small sans-serif under TIDE"),
        ], seed: 48)

    // Ages and ethnicities are named: models learn them from captions, so a prompt that leaves them out tests nothing.
    private static let people: MergeTestPrompt = hard("people", "Four named people",
        """
        Photograph of four friends posing together in a garden, everyone's face clearly visible. Seated at the front left is a \
        75-year-old Japanese man in a grey cardigan. Seated at the front right is a 30-year-old Nigerian woman in a yellow dress. \
        Standing behind them on the left is a 50-year-old Samoan man in a white shirt. Standing behind them on the right is a \
        20-year-old Irish woman with long red hair in a green jumper. Soft overcast light, natural skin texture, 50mm lens.
        """,
        [], seed: 49)

    private static func hard(_ id: String, _ title: String, _ prompt: String, _ targets: [TextTarget], seed: UInt64) -> MergeTestPrompt {
        MergeTestPrompt(id: id, title: title, prompt: prompt, expected: targets.map(\.text), seed: seed, targets: targets, hard: true)
    }

    private static let posterText: [(text: String, x: Int, y: Int, w: Int, h: Int, colour: NamedColour, style: String)] = [
        ("MIDNIGHT", 48, 48, 800, 150, .red, "huge heavy condensed sans-serif capitals"),
        ("JAZZ SOCIETY", 48, 210, 520, 60, .navy, "wide thin art deco capitals"),
        ("Live in Concert", 500, 285, 348, 80, .green, "flowing brush script"),
        ("The Elena Marsh Quartet", 48, 800, 540, 52, .navy, "bold italic serif"),
        ("with special guest Theo Okafor", 48, 858, 520, 34, .black, "light italic serif"),
        ("FRIDAY 14 NOVEMBER", 48, 940, 460, 44, .red, "bold sans-serif capitals"),
        ("Doors 7:30 PM", 48, 994, 300, 34, .black, "monospaced typewriter letters"),
        ("£24.50", 640, 930, 208, 90, .green, "heavy slab serif numerals"),
        ("BOOK AT LANTERNHALL.COM", 200, 1080, 496, 32, .navy, "small widely spaced sans-serif capitals"),
    ]

    private static func posterTarget(_ t: (text: String, x: Int, y: Int, w: Int, h: Int, colour: NamedColour, style: String)) -> TextTarget {
        let place = TextTarget.Box(x: Double(t.x) / 896, y: Double(t.y) / 1152, w: Double(t.w) / 896, h: Double(t.h) / 1152)
        return TextTarget(t.text, in: place, colour: t.colour, style: t.style)
    }

    private static let posterLayout: String = {
        let canvas = Dimensions(width: 896, height: 1152)
        func box(_ x: Int, _ y: Int, _ w: Int, _ h: Int) -> [Int] { LayoutBox.fromTopLeft(x: x, y: y, width: w, height: h, canvas: canvas).yxyx }
        let player = LayoutPrompt.Item(label: .character, caption: "screen-printed illustration of a trumpet player in a navy suit", bbox: box(190, 380, 516, 400))
        let layout = LayoutPrompt(
            summary: .init(
                meta: ["concert poster", "graphic design"], canvas: "single",
                caption: "A flat, screen-printed concert poster on plain cream paper with a trumpet player in the middle. The lettering mixes "
                    + "several typefaces and four ink colours: red, navy, green and black."),
            items: [player] + posterText.map {
                .init(label: .text, caption: "\($0.colour.rawValue) \($0.style)", text: $0.text, bbox: box($0.x, $0.y, $0.w, $0.h))
            })
        return (try? layout.jsonString()) ?? ""
    }()

    private static let coverText: [(text: String, x: Int, y: Int, w: Int, h: Int, style: String)] = [
        ("VELOUR", 60, 40, 776, 170, "huge elegant white high-contrast serif masthead across the top"),
        ("WINTER ISSUE", 330, 215, 236, 34, "small spaced white sans-serif capitals, centred under the masthead"),
        ("THE NEW\nNATURAL", 50, 560, 270, 130, "bold white serif cover line, left aligned"),
        ("Real skin, no filter", 50, 700, 270, 36, "thin white sans-serif subtitle, left aligned"),
        ("48 COATS\nTO LOVE", 620, 600, 230, 120, "bold white serif cover line, right aligned"),
        ("PARIS AFTER DARK", 200, 1040, 496, 56, "large white serif cover line, centred at the bottom"),
    ]

    private static let coverLayout: String = {
        let canvas = Dimensions(width: 896, height: 1152)
        func box(_ x: Int, _ y: Int, _ w: Int, _ h: Int) -> [Int] { LayoutBox.fromTopLeft(x: x, y: y, width: w, height: h, canvas: canvas).yxyx }
        let person = LayoutPrompt.Item(
            label: .character, caption: "woman in her forties, natural freckled skin with visible pores, looking at the camera", bbox: box(180, 200, 540, 950))
        let layout = LayoutPrompt(
            summary: .init(
                meta: ["magazine cover", "fashion photography"], canvas: "single",
                caption: "A luxury fashion magazine cover. Studio beauty photograph of a woman in her forties with freckles, fine lines and "
                    + "visible skin pores, auburn hair, camel wool coat, soft window light, deep green backdrop, with crisp, consistently "
                    + "styled white cover typography."),
            items: [person] + coverText.map { .init(label: .text, caption: $0.style, text: $0.text, bbox: box($0.x, $0.y, $0.w, $0.h)) })
        return (try? layout.jsonString()) ?? ""
    }()
}

/// How much of the wanted text a picture really shows, from the lines OCR read back.
public enum TextAccuracy {
    /// 100 = every expected line is there letter for letter; nil when nothing was expected.
    public static func score(expected: [String], found: [String]) -> Double? {
        guard !expected.isEmpty else { return nil }
        let lines = found.map(normalised).filter { !$0.isEmpty }
        // A cover line may be read back as two or three stacked lines.
        var pool = lines
        for a in lines { for b in lines { pool.append(a + " " + b); if lines.count <= 14 { for c in lines { pool.append(a + " " + b + " " + c) } } } }
        let scores = expected.map { e in pool.map { similarity(normalised(e), $0) }.max() ?? 0 }
        return 100 * scores.reduce(0, +) / Double(scores.count)
    }

    /// Words in the picture that nobody asked for: a model can spell every cover line right and still add gibberish.
    public static func strayWords(expected: [String], found: [String]) -> [String] {
        func words(_ lines: [String]) -> [String] { lines.flatMap { normalised($0).split(separator: " ").map(String.init) } }
        let wanted = words(expected)
        return words(found).filter { w in w.count > 1 && !wanted.contains { similarity(w, $0) >= 0.6 } }
    }

    static func normalised(_ s: String) -> String {
        s.uppercased().replacingOccurrences(of: "\n", with: " ").filter { $0.isLetter || $0.isNumber || $0 == " " }
            .trimmingCharacters(in: .whitespaces)
    }

    /// 1 − edit distance ÷ the longer length.
    static func similarity(_ a: String, _ b: String) -> Double {
        let a = Array(a), b = Array(b)
        guard !a.isEmpty, !b.isEmpty else { return a.isEmpty && b.isEmpty ? 1 : 0 }
        if abs(a.count - b.count) * 2 > max(a.count, b.count) { return 0 }
        var row = Array(0...b.count)
        for i in 1...a.count {
            var diagonal = row[0]
            row[0] = i
            for j in 1...b.count {
                let next = min(row[j] + 1, row[j - 1] + 1, diagonal + (a[i - 1] == b[j - 1] ? 0 : 1))
                (diagonal, row[j]) = (row[j], next)
            }
        }
        return 1 - Double(row[b.count]) / Double(max(a.count, b.count))
    }
}
