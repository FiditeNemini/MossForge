import Foundation

public struct RGB: Sendable, Equatable, Codable {
    public var r: Double, g: Double, b: Double
    public init(_ r: Double, _ g: Double, _ b: Double) { (self.r, self.g, self.b) = (r, g, b) }

    /// CIELAB (D65), where distance is roughly how different two colours look.
    var lab: (l: Double, a: Double, b: Double) {
        func linear(_ v: Double) -> Double { let c = v / 255; return c <= 0.04045 ? c / 12.92 : pow((c + 0.055) / 1.055, 2.4) }
        func f(_ t: Double) -> Double { t > 0.008856 ? cbrt(t) : 7.787 * t + 16 / 116 }
        let (lr, lg, lb) = (linear(r), linear(g), linear(b))
        let x = f((0.4124 * lr + 0.3576 * lg + 0.1805 * lb) / 0.95047), y = f(0.2126 * lr + 0.7152 * lg + 0.0722 * lb)
        let z = f((0.0193 * lr + 0.1192 * lg + 0.9505 * lb) / 1.08883)
        return (116 * y - 16, 500 * (x - y), 200 * (y - z))
    }
    func distance(_ o: RGB) -> Double {
        let (p, q) = (lab, o.lab)
        return ((p.l - q.l) * (p.l - q.l) + (p.a - q.a) * (p.a - q.a) + (p.b - q.b) * (p.b - q.b)).squareRoot()
    }
}

/// One piece of text a test prompt asks for. Boxes are fractions of the picture, from the top left.
public struct TextTarget: Sendable, Equatable {
    public struct Box: Sendable, Equatable, Codable {
        public var x: Double, y: Double, w: Double, h: Double
        public init(x: Double, y: Double, w: Double, h: Double) { (self.x, self.y, self.w, self.h) = (x, y, w, h) }
        func union(_ o: Box) -> Box {
            let (l, t) = (min(x, o.x), min(y, o.y))
            return Box(x: l, y: t, w: max(x + w, o.x + o.w) - l, h: max(y + h, o.y + o.h) - t)
        }
    }

    public var text: String
    /// Where its centre should be; nil = anywhere.
    public var box: Box?
    public var colour: NamedColour?
    /// Font as asked for. Shown beside the picture: nothing here can score it reliably.
    public var style: String

    public init(_ text: String, in box: Box? = nil, colour: NamedColour? = nil, style: String = "") {
        (self.text, self.box, self.colour, self.style) = (text, box, colour, style)
    }
}

public enum NamedColour: String, Sendable, Codable {
    case white, black, red, navy, green, yellow, pink
    case lightBlue = "light blue"
    var rgb: RGB {
        switch self {
        case .white: RGB(245, 245, 242)
        case .black: RGB(22, 22, 24)
        case .red: RGB(208, 34, 38)
        case .navy: RGB(24, 38, 88)
        case .green: RGB(18, 110, 72)
        case .yellow: RGB(244, 206, 60)
        case .pink: RGB(240, 140, 170)
        case .lightBlue: RGB(150, 200, 232)
        }
    }
}

/// A line OCR read, word by word: a price often comes back on the same line as its dish.
public struct ReadLine: Sendable, Equatable {
    public struct Word: Sendable, Equatable {
        public var text: String
        public var box: TextTarget.Box
        public init(text: String, box: TextTarget.Box) { (self.text, self.box) = (text, box) }
    }
    public var words: [Word]
    public init(words: [Word]) { self.words = words }
    public var text: String { words.map(\.text).joined(separator: " ") }
}

/// How one target came out, 0…100 each; nil = not asked for.
public struct TextCheck: Sendable, Equatable, Codable {
    public var wanted: String
    public var text: Double
    public var place: Double?
    public var colour: Double?
    /// The lines it was read from, for the colour.
    public var boxes: [TextTarget.Box] = []
}

public enum TextAdherence {
    /// Below this the best match is some other text.
    static let found = 0.6

    /// Text and placement. Colour needs the pixels: `colour` is 0 for text that isn't there and nil otherwise.
    public static func check(_ targets: [TextTarget], lines: [ReadLine]) -> [TextCheck] {
        typealias Candidate = (text: String, boxes: [TextTarget.Box])
        func joined(_ w: ArraySlice<ReadLine.Word>) -> Candidate {
            (w.map(\.text).joined(separator: " "), [w.dropFirst().reduce(w.first!.box) { $0.union($1.box) }])
        }
        var pool: [Candidate] = []
        let whole = lines.filter { !$0.words.isEmpty }
        let parts = whole.map { l in l.words.indices.flatMap { i in (i..<l.words.count).map { joined(l.words[i...$0]) } } }
        pool = parts.flatMap { $0 }
        // Stacked lines read as one target; close together, or they'd be two targets.
        let rows = whole.map { joined($0.words[...]) }
        func below(_ a: TextTarget.Box, _ b: TextTarget.Box) -> Bool { b.y > a.y && b.y - (a.y + a.h) < 2 * max(a.h, b.h) }
        for (i, a) in rows.enumerated() { for (j, b) in rows.enumerated() where below(a.boxes[0], b.boxes[0]) {
            // Any run of words over any run below it: a wrapped line can have something else beside it.
            for p in parts[i] { for q in parts[j] { pool.append((p.text + " " + q.text, p.boxes + q.boxes)) } }
            for c in rows where below(b.boxes[0], c.boxes[0]) { pool.append((a.text + " " + b.text + " " + c.text, a.boxes + b.boxes + c.boxes)) }
        } }
        let readable = pool.map { (c: $0, text: TextAccuracy.normalised($0.text)) }
        return targets.map { t in
            let want = TextAccuracy.normalised(t.text)
            func distance(_ c: Candidate) -> Double {
                guard let box = t.box else { return 0 }
                let b = c.boxes.dropFirst().reduce(c.boxes[0]) { $0.union($1) }
                let (cx, cy) = (b.x + b.w / 2, b.y + b.h / 2)
                let dx = max(0, box.x - cx, cx - box.x - box.w), dy = max(0, box.y - cy, cy - box.y - box.h)
                return (dx * dx + dy * dy).squareRoot()
            }
            // Best spelling first; the nearer of two equal ones.
            let best = readable.map { (c: $0.c, s: TextAccuracy.similarity(want, $0.text), d: distance($0.c)) }
                .max { ($0.s, -$0.d) < ($1.s, -$1.d) }
            guard let best, best.s >= found else {
                return TextCheck(wanted: t.text, text: 0, place: t.box == nil ? nil : 0, colour: t.colour == nil ? nil : 0)
            }
            // Full marks inside the asked-for area, none a quarter of the picture away from it.
            return TextCheck(wanted: t.text, text: 100 * best.s, place: t.box == nil ? nil : 100 * max(0, 1 - best.d / 0.25), boxes: best.c.boxes)
        }
    }

    /// Words nobody asked for, as `TextAccuracy.strayWords`.
    public static func strayWords(_ targets: [TextTarget], lines: [ReadLine]) -> [String] {
        TextAccuracy.strayWords(expected: targets.map(\.text), found: lines.map(\.text))
    }
}

public enum TextColour {
    /// The letters' colour in a tight crop around a line: two groups of pixels, minus the one that fills the edge.
    public static func letters(pixels: [RGB], width: Int) -> RGB? {
        guard width > 2, pixels.count >= width * 3 else { return nil }
        let height = pixels.count / width
        func light(_ p: RGB) -> Double { 0.3 * p.r + 0.6 * p.g + 0.1 * p.b }
        var c = [pixels.min { light($0) < light($1) }!, pixels.max { light($0) < light($1) }!]
        guard c[0].distance(c[1]) > 12 else { return nil }  // one flat colour: nothing to read
        func nearer(_ p: RGB) -> Int {
            func d(_ q: RGB) -> Double { (p.r - q.r) * (p.r - q.r) + (p.g - q.g) * (p.g - q.g) + (p.b - q.b) * (p.b - q.b) }
            return d(c[0]) <= d(c[1]) ? 0 : 1
        }
        var group = [Int]()
        for _ in 0..<8 {
            group = pixels.map(nearer)
            for k in 0..<2 {
                var (s, n) = (RGB(0, 0, 0), 0.0)
                for (p, g) in zip(pixels, group) where g == k { s.r += p.r; s.g += p.g; s.b += p.b; n += 1 }
                if n > 0 { c[k] = RGB(s.r / n, s.g / n, s.b / n) }
            }
        }
        var edge = [0, 0]
        for i in 0..<(width * height) where i % width == 0 || i % width == width - 1 || i < width || i >= width * (height - 1) { edge[group[i]] += 1 }
        let ink = edge[0] <= edge[1] ? 0 : 1
        // Blurred letter edges pull the average towards the background, so use the half furthest from it.
        let own = zip(pixels, group).filter { $0.1 == ink }.map { ($0.0, $0.0.distance(c[1 - ink])) }.sorted { $0.1 > $1.1 }.map(\.0)
        let core = own.prefix(max(1, own.count / 2)), n = Double(core.count)
        guard !own.isEmpty else { return nil }
        return RGB(core.reduce(0) { $0 + $1.r } / n, core.reduce(0) { $0 + $1.g } / n, core.reduce(0) { $0 + $1.b } / n)
    }

    /// Full marks for a shade anyone would give the same name; none for a different colour.
    public static func score(_ got: RGB, wanted: RGB) -> Double { 100 * min(1, max(0, (60 - got.distance(wanted)) / 40)) }
    public static func score(_ got: RGB, wanted: NamedColour) -> Double { score(got, wanted: wanted.rgb) }
}
