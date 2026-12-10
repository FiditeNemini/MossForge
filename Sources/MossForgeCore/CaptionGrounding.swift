import Foundation

/// A box on the grounding model's 0–1000 scale of the image's width and height (left, top, right, bottom).
public struct GroundingBox: Sendable, Equatable, Codable, Hashable {
    public var x1: Int
    public var y1: Int
    public var x2: Int
    public var y2: Int

    public init(x1: Int, y1: Int, x2: Int, y2: Int) {
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
    }

    /// `[x1, y1, x2, y2]` in pixels, scaled like the model card (`x · width // 1000`).
    public func pixelRect(width: Int, height: Int) -> [Int] {
        [x1 * width / 1000, y1 * height / 1000, x2 * width / 1000, y2 * height / 1000]
    }

    var area: Int { max(0, x2 - x1) * max(0, y2 - y1) }
    var centreX: Double { Double(x1 + x2) / 2 }
    var centreY: Double { Double(y1 + y2) / 2 }
}

/// One phrase of the caption the model found in the image: words `first…last` (inclusive) and one box
/// per instance.
public struct GroundedPhrase: Sendable, Equatable, Codable {
    public var first: Int
    public var last: Int
    public var text: String
    public var boxes: [GroundingBox]

    public init(first: Int, last: Int, text: String, boxes: [GroundingBox]) {
        self.first = first
        self.last = last
        self.text = text
        self.boxes = boxes
    }
}

/// ostris/caption_grounding_2B (a Qwen3.5-2B fine-tune, Apache-2.0): the image and its caption with each
/// whitespace-split word numbered from 0 go in; one line per phrase, `first last x1 y1 x2 y2 [x1 y1 x2 y2 …]`
/// on a 0–1000 scale, comes out. No system prompt, no thinking. Everything here is pure: the prompt, a
/// lenient parser, and picking the region an edit should touch (phrase, spatial hint, token mask).
public enum CaptionGrounding {
    public static let imagePad = "<|image_pad|>"
    /// `generation_config.json` eos: `<|im_end|>`, `<|endoftext|>`.
    public static let stopTokens = ["<|im_end|>", "<|endoftext|>"]
    /// The processor's pixel budget (`longest_edge` 1048576 = 1024²).
    public static let maxPixels = 1024 * 1024

    public static func words(_ caption: String) -> [String] {
        caption.split(whereSeparator: \.isWhitespace).map(String.init)
    }

    /// `0:two 1:tiny 2:egyptian …`
    public static func numbered(_ caption: String) -> String {
        words(caption).enumerated().map { "\($0.offset):\($0.element)" }.joined(separator: " ")
    }

    /// The chat-templated prompt (`add_generation_prompt`, thinking off) with `imageTokens` pads.
    public static func chat(imageTokens: Int, caption: String) -> String {
        "<|im_start|>user\n<|vision_start|>" + String(repeating: imagePad, count: imageTokens) + "<|vision_end|>"
            + numbered(caption) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    }

    /// Parse the model's answer. Never throws: lines without a valid word range or a whole box are
    /// skipped, a trailing partial box is dropped, coordinates clamp to 0…1000 and corners are ordered.
    public static func parse(_ answer: String, caption: String) -> [GroundedPhrase] {
        let words = words(caption)
        var out: [GroundedPhrase] = []
        for line in answer.split(whereSeparator: \.isNewline) {
            let numbers = line.split(whereSeparator: { !$0.isNumber }).compactMap { Int($0) }
            guard numbers.count >= 6 else { continue }
            let (first, last) = (numbers[0], numbers[1])
            guard first <= last, last < words.count else { continue }
            let coords = Array(numbers[2...])
            var boxes: [GroundingBox] = []
            for i in stride(from: 0, to: coords.count - 3, by: 4) {
                let c = coords[i..<(i + 4)].map { min(max($0, 0), 1000) }
                boxes.append(GroundingBox(x1: min(c[0], c[2]), y1: min(c[1], c[3]), x2: max(c[0], c[2]), y2: max(c[1], c[3])))
            }
            guard !boxes.isEmpty else { continue }
            out.append(GroundedPhrase(first: first, last: last, text: words[first...last].joined(separator: " "), boxes: boxes))
        }
        return out
    }

    // MARK: - Picking the region

    private static let stopWords: Set<String> = ["a", "an", "the", "of", "on", "in", "at", "to", "and", "with", "one", "ones"]
    private static let spatialWords = ["left", "right", "top", "upper", "bottom", "lower", "big", "large", "small", "middle", "centre", "center"]

    static func tokens(_ text: String) -> [String] {
        text.lowercased().split(whereSeparator: { !$0.isLetter && !$0.isNumber }).map(String.init)
    }

    /// The phrase sharing the most content words with `target` (punctuation, case, articles and
    /// spatial words ignored; plurals match singulars). Empty target → the first phrase; no overlap → nil.
    public static func pick(_ phrases: [GroundedPhrase], target: String) -> GroundedPhrase? {
        let wanted = Set(tokens(target).filter { w in !stopWords.contains(w) && !spatialWords.contains { w.hasPrefix($0) } }.map(stem))
        guard !wanted.isEmpty else { return phrases.first }
        var best: (score: Int, phrase: GroundedPhrase)?
        for p in phrases {
            let score = Set(tokens(p.text).map(stem)).intersection(wanted).count
            if score > 0, score > (best?.score ?? 0) { best = (score, p) }
        }
        return best?.phrase
    }

    private static func stem(_ w: String) -> String {
        w.count > 3 && w.hasSuffix("s") && !w.hasSuffix("ss") ? String(w.dropLast()) : w
    }

    /// Spatial words in `hint` (left / right / top / bottom / biggest / smallest / middle) choose one of
    /// several instances; without one, all are kept.
    public static func select(_ boxes: [GroundingBox], hint: String) -> [GroundingBox] {
        guard boxes.count > 1 else { return boxes }
        let words = tokens(hint)
        func has(_ prefixes: String...) -> Bool { words.contains { w in prefixes.contains { w.hasPrefix($0) } } }
        let chosen: GroundingBox?
        if has("left") {
            chosen = boxes.min { $0.centreX < $1.centreX }
        } else if has("right") {
            chosen = boxes.max { $0.centreX < $1.centreX }
        } else if has("top", "upper") {
            chosen = boxes.min { $0.centreY < $1.centreY }
        } else if has("bottom", "lower") {
            chosen = boxes.max { $0.centreY < $1.centreY }
        } else if has("big", "large") {
            chosen = boxes.max { $0.area < $1.area }
        } else if has("small") {
            chosen = boxes.min { $0.area < $1.area }
        } else if has("middle", "centre", "center") {
            chosen = boxes.min { abs($0.centreX - 500) < abs($1.centreX - 500) }
        } else {
            chosen = nil
        }
        return chosen.map { [$0] } ?? boxes
    }

    /// An edit instruction → the thing it changes ("remove the left cat" → "the left cat"), because the
    /// grounding model grounds caption phrases, not instructions. Text without an edit verb is returned as is.
    public static func target(fromInstruction instruction: String) -> String {
        let words = words(instruction.trimmingCharacters(in: .punctuationCharacters.union(.whitespaces)))
        guard let verb = words.first?.lowercased() else { return "" }
        let lower = words.map { $0.lowercased() }
        func upTo(_ stops: Set<String>, from start: Int) -> [String] {
            let end = lower[start...].firstIndex(where: stops.contains) ?? words.count
            return Array(words[start..<end])
        }
        var result: [String]
        switch verb {
        case "remove", "delete", "erase", "replace", "swap", "turn", "transform", "convert", "move", "recolor", "recolour", "edit", "fix":
            result = upTo(["with", "into", "to", "from", "for", "by"], from: 1)
        case "change":
            var start = 1
            if let of = lower.firstIndex(of: "of"), of <= 4 { start = of + 1 }  // change the colour of X to Y
            result = upTo(["to", "into", "with", "for"], from: start)
        case "make":
            result = upTo(["look", "into", "more", "less", "a", "an"], from: 1)
            if result.count >= 3 { result.removeLast() }  // make the sky purple → the sky
        case "put", "add", "place", "draw":
            let preps: Set<String> = ["on", "onto", "to", "in", "into", "over", "above", "behind", "under", "beside", "near"]
            if let p = lower.lastIndex(where: preps.contains), p + 1 < words.count {
                result = Array(words[(p + 1)...])
            } else {
                result = Array(words.dropFirst())
            }
        case "give":
            result = upTo(["a", "an", "some"], from: 1)
        default:
            return words.joined(separator: " ")
        }
        return result.joined(separator: " ").trimmingCharacters(in: .punctuationCharacters)
    }

    /// Boxes → the DiT's token mask (16 px cells) for a `width`×`height` image, grown by `margin` cells.
    public static func tokenMask(boxes: [GroundingBox], width: Int, height: Int, margin: Int = 1) -> EditMask {
        let (w, h) = (max(1, width / 16), max(1, height / 16))
        var values = [Float](repeating: 0, count: w * h)
        for b in boxes {
            let c0 = max(0, b.x1 * w / 1000 - margin), c1 = min(w, (b.x2 * w + 999) / 1000 + margin)
            let r0 = max(0, b.y1 * h / 1000 - margin), r1 = min(h, (b.y2 * h + 999) / 1000 + margin)
            guard r0 < r1, c0 < c1 else { continue }
            for r in r0..<r1 { for c in c0..<c1 { values[r * w + c] = 1 } }
        }
        return EditMask(width: w, height: h, values: values)
    }
}

// MARK: - Requests

/// Ground the phrases of `caption` in `image` (the grounding model call).
public struct GroundingRequest: Sendable, Equatable {
    public var image: URL
    public var caption: String
    /// Pixel budget for the vision tower (the model card's 1024²).
    public var maxPixels: Int

    public init(image: URL, caption: String, maxPixels: Int = CaptionGrounding.maxPixels) {
        self.image = image
        self.caption = caption
        self.maxPixels = maxPixels
    }
}

public struct GroundingResult: Sendable, Equatable, Codable {
    /// The source image's size in pixels.
    public var width: Int
    public var height: Int
    public var caption: String
    public var phrases: [GroundedPhrase]
    /// The model's answer as written.
    public var answer: String

    public init(width: Int, height: Int, caption: String, phrases: [GroundedPhrase], answer: String) {
        self.width = width
        self.height = height
        self.caption = caption
        self.phrases = phrases
        self.answer = answer
    }
}

/// Refine boxes into masks (the segmentation model call).
public struct SegmentationRequest: Sendable, Equatable {
    public var image: URL
    public var boxes: [GroundingBox]
    /// What the boxes contain (the segmenter's referring phrase).
    public var phrase: String

    public init(image: URL, boxes: [GroundingBox], phrase: String) {
        self.image = image
        self.boxes = boxes
        self.phrase = phrase
    }
}

public struct SegmentationResult: Sendable, Equatable {
    public var width: Int
    public var height: Int
    /// One probability map per box, `width`×`height` row-major, 1 = the object.
    public var masks: [[Float]]

    public init(width: Int, height: Int, masks: [[Float]]) {
        self.width = width
        self.height = height
        self.masks = masks
    }

    /// Every mask together (per-pixel max).
    public var union: [Float] {
        guard var out = masks.first else { return [] }
        for m in masks.dropFirst() { for i in out.indices { out[i] = max(out[i], m[i]) } }
        return out
    }
}

/// Edit → Find region: an instruction or phrase ("remove the left cat") → the region to redraw.
public struct RegionRequest: Sendable, Equatable {
    public var image: URL
    /// An edit instruction or a phrase naming the thing to change.
    public var instruction: String
    /// Text the grounding model reads; `nil` = the target phrase itself.
    public var caption: String?
    /// Refine the box into the object's outline with the segmenter (when the backend has one).
    public var segment: Bool
    /// Token cells the mask is grown by, so the edit blends in.
    public var margin: Int

    public init(image: URL, instruction: String, caption: String? = nil, segment: Bool = true, margin: Int = 1) {
        self.image = image
        self.instruction = instruction
        self.caption = caption
        self.segment = segment
        self.margin = margin
    }
}

public struct RegionResult: Sendable, Equatable {
    /// The phrase looked for (the instruction without its edit verb).
    public var target: String
    public var grounding: GroundingResult
    public var phrase: GroundedPhrase
    /// The instance(s) chosen (a spatial word picks one).
    public var boxes: [GroundingBox]
    /// The Edit mask on the image's 16 px token grid (1 = redraw).
    public var mask: EditMask
    /// True when the segmenter shaped the mask; false = boxes.
    public var segmented: Bool

    public init(target: String, grounding: GroundingResult, phrase: GroundedPhrase, boxes: [GroundingBox], mask: EditMask, segmented: Bool) {
        self.target = target
        self.grounding = grounding
        self.phrase = phrase
        self.boxes = boxes
        self.mask = mask
        self.segmented = segmented
    }
}
