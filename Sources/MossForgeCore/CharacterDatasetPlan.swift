import Foundation

// Sizes are MOSS ratio strings + pixel budgets (`MossDimensions.fit`).

/// A framing for one row of the Character Studio: how much of the character is in shot.
/// The rows run from close-up to full body so a character LoRA learns the face *and* the
/// build, rather than only the head-and-shoulders crop most reference photos give.
public enum CharacterShot: String, Sendable, Codable, CaseIterable, Identifiable {
    case closeUp
    case headAndShoulders
    case halfBody
    case kneeUp
    case fullBody
    case fullBodyAction

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .closeUp: "Close-up"
        case .headAndShoulders: "Head & shoulders"
        case .halfBody: "Waist up"
        case .kneeUp: "Knee up"
        case .fullBody: "Full body"
        case .fullBodyAction: "Full body, action"
        }
    }

    /// The phrase that pins the framing in the prompt.
    public var framing: String {
        switch self {
        case .closeUp: "close-up portrait"
        case .headAndShoulders: "head-and-shoulders portrait"
        case .halfBody: "waist-up shot"
        case .kneeUp: "knee-up shot"
        case .fullBody: "full-body shot"
        case .fullBodyAction: "full-body action shot"
        }
    }

    /// Close shots square, body shots tall (`w:h`). The action row is tall too: at 3:2 nearly every test image
    /// lost the top of the head, whatever the prompt said; at 2:3 it stayed in frame (2026-12-21).
    public var ratio: String {
        switch self {
        case .closeUp, .headAndShoulders: "1:1"
        case .halfBody, .kneeUp, .fullBody, .fullBodyAction: "2:3"
        }
    }

    public func dimensions(pixels: Int) -> Dimensions {
        MossDimensions.fit(pixels: pixels, ratio: ratio)
    }

    /// Fewest Turbo steps for shots that show the body: at 4, a standing full-body shot had a third leg on 3 of 4
    /// seeds; at 6 and at 8, none did (2026-12-26, SFT + akhaliq 4-step + chinoll).
    public static let bodyTurboSteps = 6

    /// The steps for this shot with a Turbo whose recipe is `recipe` steps.
    public func turboSteps(recipe: Int) -> Int { ratio == "2:3" ? max(recipe, Self.bodyTurboSteps) : recipe }
}

/// Which of the character's two optional reference photos an image is made from.
public enum CharacterReferenceSlot: String, Sendable, Codable, CaseIterable, Identifiable {
    case face
    case body

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .face: "Face photo"
        case .body: "Body photo"
        }
    }
}

extension CharacterShot {
    /// The photo that shows what this framing needs: a close-up has the pixels for the face, a body photo
    /// the build and proportions a close-up can't show.
    public var preferredReference: CharacterReferenceSlot {
        switch self {
        case .closeUp, .headAndShoulders, .halfBody: .face
        case .kneeUp, .fullBody, .fullBodyAction: .body
        }
    }

    /// The edit LoRA's strength unless the user sets one, measured on three people (Moss-Image-Edit, 4-step Turbo,
    /// 2026-12-21). Below about 0.9 the face and hair are someone else's; at 1.0 they hold, and angle, clothes and
    /// scene still follow the prompt when the photo is plain. In motion 1.0 can leave a ghost of the photo's arms.
    public var defaultReferenceStrength: Double { self == .fullBodyAction ? 0.9 : 1.0 }
}

/// The photo one image restages.
public struct CharacterReferenceChoice: Sendable, Equatable {
    public var slot: CharacterReferenceSlot
    public var url: URL

    public init(slot: CharacterReferenceSlot, url: URL) {
        self.slot = slot
        self.url = url
    }
}

/// The character's reference photos, both optional. An image uses one of them, never a blend: the photo
/// that suits its framing, or the only one there is.
public struct CharacterReferencePhotos: Sendable, Equatable {
    public var face: URL?
    public var body: URL?

    public init(face: URL? = nil, body: URL? = nil) {
        self.face = face
        self.body = body
    }

    public var isEmpty: Bool { face == nil && body == nil }

    public subscript(slot: CharacterReferenceSlot) -> URL? {
        get {
            switch slot {
            case .face: face
            case .body: body
            }
        }
        set {
            switch slot {
            case .face: face = newValue
            case .body: body = newValue
            }
        }
    }

    public func choice(for shot: CharacterShot) -> CharacterReferenceChoice? { choice(preferring: shot.preferredReference) }

    /// What Describe from Photo reads: the face photo shows eyes, skin and marks best.
    public var describing: CharacterReferenceChoice? { choice(preferring: .face) }

    private func choice(preferring slot: CharacterReferenceSlot) -> CharacterReferenceChoice? {
        let order = [slot] + CharacterReferenceSlot.allCases.filter { $0 != slot }
        return order.lazy.compactMap { s in self[s].map { CharacterReferenceChoice(slot: s, url: $0) } }.first
    }
}

/// One seed-prompt row: a framing plus the scenario to put the character in.
public struct CharacterSeed: Sendable, Codable, Equatable, Hashable, Identifiable {
    public var id = UUID()
    public var shot: CharacterShot
    public var prompt: String

    public init(shot: CharacterShot, prompt: String) {
        self.shot = shot
        self.prompt = prompt
    }
}

/// One image to make: the text handed to the prompt enhancer, plus its framing and seed.
public struct CharacterJob: Sendable, Equatable {
    public var shot: CharacterShot
    public var seedIndex: Int
    public var variation: Int
    public var enhanceInput: String
    public var seed: UInt64
}

/// Plans a character-LoRA dataset: each seed prompt is enhanced several times — each time
/// asking for a different camera angle, so the enhancer (greedy, so the same input gives the
/// same output) returns distinct prompts — and each prompt renders with its own seed.
///
/// Count: community guidance for a character LoRA (Flux / Qwen-Image class models) is about
/// 20–25 curated images, 15 at the least, with angle and framing variety mattering more than
/// volume. The default 6 rows × 5 variations = 30 gives a pool to cull down to that.
public enum CharacterDatasetPlan {
    public static let recommendedKeep = 20...25
    public static let defaultVariations = 5
    public static let variationRange = 1...8

    /// Rows that name clothes and a place of their own: "studio backdrop" repeated a studio reference photo, pose and
    /// all, and an action row without clothes could keep the photo's arms beside the running ones (2026-12-21).
    public static let defaultSeeds: [CharacterSeed] = [
        CharacterSeed(shot: .closeUp, prompt: "neutral expression, soft window light, plain background"),
        CharacterSeed(shot: .headAndShoulders, prompt: "smiling, outdoors in a park, natural daylight"),
        CharacterSeed(shot: .halfBody, prompt: "casual clothes, sitting in a cosy café"),
        CharacterSeed(shot: .kneeUp, prompt: "smart outfit, walking down a city street at dusk"),
        CharacterSeed(shot: .fullBody, prompt: "summer clothes, standing in a garden, soft daylight"),
        CharacterSeed(shot: .fullBodyAction, prompt: "running clothes, mid-stride, dynamic pose, on a windy beach"),
    ]

    /// A form saved before 2026-12-21 holds the old default rows; those exact ones become today's, edited rows stay.
    public static func upgradingOldDefaults(_ seeds: [CharacterSeed]) -> [CharacterSeed] {
        let old: [CharacterShot: String] = [
            .fullBody: "standing relaxed, whole outfit visible, studio backdrop, even light",
            .fullBodyAction: "mid-stride, dynamic pose, on a windy beach",
        ]
        return seeds.map { seed in
            guard seed.prompt == old[seed.shot], let new = defaultSeeds.first(where: { $0.shot == seed.shot }) else { return seed }
            var s = seed
            s.prompt = new.prompt
            return s
        }
    }

    /// The old default strength (0.7) becomes Auto (nil); any other choice stays.
    public static func upgradingOldDefault(strength: Double?) -> Double? {
        guard let strength, abs(strength - 0.7) > 0.001 else { return nil }
        return strength
    }

    /// The camera angle each variation asks for, in order.
    public static let angles = [
        "front view, looking at the camera",
        "three-quarter view from the left",
        "three-quarter view from the right",
        "side profile",
        "seen from a slightly low angle",
        "seen from slightly above",
        "looking away from the camera, candid",
        "turned away, looking back over the shoulder",
    ]

    public static func jobs(
        character: String, seeds: [CharacterSeed], variations: Int, baseSeed: UInt64
    ) -> [CharacterJob] {
        let n = min(max(variations, variationRange.lowerBound), variationRange.upperBound)
        let who = character.trimmingCharacters(in: .whitespacesAndNewlines)
        var out: [CharacterJob] = []
        for (row, seed) in seeds.enumerated() {
            let scene = seed.prompt.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !scene.isEmpty else { continue }
            for v in 0..<n {
                let parts = [seed.shot.framing + (who.isEmpty ? "" : " of \(who)"), scene, angles[v]]
                out.append(CharacterJob(
                    shot: seed.shot, seedIndex: row, variation: v,
                    enhanceInput: parts.joined(separator: ", "),
                    seed: jobSeed(base: baseSeed, index: out.count)))
            }
        }
        return out
    }

    /// A 32-bit seed (what other tools reproduce), never 0. An odd multiplier is a bijection
    /// mod 2³², so seeds stay distinct and far from their neighbours.
    static func jobSeed(base: UInt64, index: Int) -> UInt64 {
        let s = UInt32(truncatingIfNeeded: base) &+ UInt32(truncatingIfNeeded: index) &* 0x9E37_79B9
        return UInt64(s == 0 ? 1 : s)
    }

    /// Rules added to the enhancer's system prompt for dataset prompts (Settings → Prompts can edit them).
    /// The description is the identity: a paraphrase ("a redhead") drifts the hair or eyes between images,
    /// and a LoRA can only learn what stays the same.
    public static let enhancerRules = """
        This prompt is one image of a character-LoRA dataset: the same person in many photographs. Keep the \
        character description that follows "of" word for word, once, near the start. Never add, change or \
        contradict physical traits — face, eye colour, hair colour, skin, freckles or marks, build, age; don't \
        name a hairstyle or hair length unless the request does. From the scene given, invent specific, ordinary \
        clothing, setting, light, pose and expression, varied and realistic. Keep the framing and the camera angle \
        given. When the person is only "the person in picture 1", you can't see them: call them "the person" or \
        "they", and never write a gender, age, hair, eyes, skin, freckles or build. One person only, the whole head in frame, natural photographic realism, no visible text, logos or \
        watermarks. Two to four sentences.
        """

    /// Describe from Photo: the captioner's instruction swapped for this one (same JSON schema, so the
    /// recaption parser reads it); `caption.short` becomes the Description.
    public static let describePrompt = """
        You describe a person for a character-LoRA dataset: what stays the same in every photograph of them. \
        Return exactly one JSON object with this schema:
        {
          "caption": {
            "long": "every lasting physical trait you can see, in detail",
            "medium": "the lasting traits in two or three sentences",
            "short": "one line: a [man/woman/person] in their [age range] with [hair colour and texture], [eye colour] eyes, [skin tone and marks] and a [build] build, plus any distinctive feature"
          },
          "watermark": [],
          "borders": ["none"]
        }

        Rules:
        - Describe only lasting traits: apparent age range, gender presentation, skin tone, freckles, moles, \
        scars or tattoos, face shape, eye colour, eyebrows, nose, lips, hair colour and texture, facial hair, build.
        - Leave out what changes between photos: clothing, accessories, makeup, expression, pose, background, \
        lighting, camera and image style. Leave out hair length and hairstyle unless they are very distinctive.
        - Name colours precisely (copper red, ash blonde, dark brown, hazel, grey-blue). If something isn't clearly \
        visible, leave it out rather than guess.
        - No names, no ethnicity labels, no opinions about attractiveness.
        - caption.short starts with "a" and has no full stop.
        - Return only the JSON object, without Markdown or explanations.
        """

    /// The prompt to render: the enhanced text, with the framing, the character description and the camera
    /// angle re-added when the enhancer dropped them. A greedy enhancer rewrites "full-body shot" away (which
    /// crops the dataset), paraphrases the person ("a redhead", which drifts the identity) and can fold
    /// "three-quarter view from the left/right" into one prompt.
    public static func finalPrompt(enhanced: String, shot: CharacterShot, angle: String? = nil, description: String = "") -> String {
        var text = enhanced.trimmingCharacters(in: .whitespacesAndNewlines)
        let who = description.trimmingCharacters(in: .whitespacesAndNewlines)
        if who == photoSubject { text = withoutInventedTraits(text) }
        let named = descriptionRange(in: text, description: who) != nil || (who == photoSubject && photoSubjectRange(in: text) != nil)
        if !who.isEmpty, !named {
            text = "\(shot.framing) of \(who), \(text)"
        } else if !text.lowercased().contains(shot.framing) {
            text = "\(shot.framing), \(text)"
        }
        // Each part of the angle ("front view", "looking at the camera") once: the enhancer often keeps one.
        let missing = (angle ?? "").split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty && !text.lowercased().contains($0.lowercased()) }
        if !missing.isEmpty {
            let trimmed = text.hasSuffix(".") ? String(text.dropLast()) : text
            text = "\(trimmed), \(missing.joined(separator: ", "))."
        }
        return text
    }

    /// With a reference photo (an edit LoRA sees it as picture 1): restage the same person in the
    /// row's shot and keep their identity. Tested 2026-10-27: a Moss-Image-Edit-layout LoRA restages
    /// (portrait → full-body in a park); an ai-toolkit one keeps the reference's framing.
    /// Names no traits: "freckles" in the old wording put freckles on people without any (every seed tried, 2026-12-26).
    public static func referencePrompt(_ prompt: String) -> String {
        let p = prompt.trimmingCharacters(in: .whitespacesAndNewlines)
        let body = p.hasSuffix(".") ? String(p.dropLast()) : p
        return "Show the person from picture 1 in a new photograph: \(body). "
            + "Keep their face and hair the same."
    }

    /// Who the prompts are about when there is a photo but no description. Left empty, the enhancer invents an
    /// age, hair and eyes, and the edit LoRA follows those words over the photo.
    static let photoSubject = "the person in picture 1"
    /// Neither photo nor description: nothing makes the images the same person, but the prompt still has one.
    static let anySubject = "a person"

    /// "the person in picture 1", or the enhancer's rewording of it ("the woman from Picture 1").
    static func photoSubjectRange(in text: String) -> Range<String.Index>? {
        text.range(of: #"(\b(the|this|that)\s+)?(\bsame\s+)?\b[\w-]+\s+((shown|seen|pictured)\s+)?(in|from|of)\s+picture 1\b('s)?"#,
                   options: [.regularExpression, .caseInsensitive])
    }

    /// The character as the prompts name them: the description, else the person in the reference photo.
    public static func subject(description: String, photos: CharacterReferencePhotos) -> String {
        let who = description.trimmingCharacters(in: .whitespacesAndNewlines)
        return who.isEmpty ? (photos.isEmpty ? anySubject : photoSubject) : who
    }

    /// A prompt about the person in the photo without looks the enhancer made up (it can't see the photo, and the
    /// words beat the photo: a blue-haired character came out brown-haired). "a young woman with blue eyes," and
    /// "with short brown hair, green eyes, and fair skin" go; a later sentence still naming a trait goes whole.
    static func withoutInventedTraits(_ prompt: String) -> String {
        let colour = "(brown|blonde?|black|red|auburn|gr[ae]y|white|silver|copper|chestnut|blue|green|hazel|dark|light|fair|golden|ginger|amber)"
        let look = "(\\w+-)?(haired|eyed|skinned|hair|eyes|skin|freckles|freckled|complexion|beard|moustache|stubble|build)"
        // Up to three describing words, then the feature: "short wavy brown hair", "a slim build".
        let feature = "((a|an|the|her|his|their)\\s+)?([\\w-]+\\s+){0,4}\(look)"
        let list = "\(feature)(,?\\s+and\\s+\(feature)|,\\s+\(feature))*"
        let noun = "(woman|man|girl|boy|lady|gentleman)"
        let age = "\\s+in\\s+(her|his|their)\\s+(early\\s+|mid-?\\s*|late\\s+)?(teens|twenties|thirties|forties|fifties|sixties|seventies)"
        var text = prompt
        for pattern in [
            ",\\s+(a|an)\\s+([\\w-]+\\s+){0,3}\(noun)(\(age))?(\\s+with\\s+\(list))?(?=[,.])",
            "\(age)\\b", "\\s+with\\s+\(list)\\b",
        ] {
            text = text.replacingOccurrences(of: pattern, with: "", options: [.regularExpression, .caseInsensitive])
        }
        let trait = "\\b(\(colour)(\\s+\\w+)?[\\s-]+(hair|haired|eyes|eyed|skin|skinned)|freckle\\w*|(her|his|their|the)\\s+(\\w+\\s+)?(skin|complexion)|texture of \\w+ skin)\\b"
        let sentences = text.replacingOccurrences(of: ". ", with: ".\n").split(separator: "\n").map(String.init)
        let kept = sentences.enumerated().filter { i, s in
            i == 0 || s.range(of: trait, options: [.regularExpression, .caseInsensitive]) == nil
        }
        return kept.map(\.element).joined(separator: " ")
    }

    /// A prompt written for a photo that has since been removed: "the person in picture 1" becomes the
    /// description, or "a person".
    public static func promptWithoutPhoto(_ prompt: String, description: String) -> String {
        guard let r = photoSubjectRange(in: prompt) else { return prompt }
        let who = description.trimmingCharacters(in: .whitespacesAndNewlines)
        return prompt.replacingCharacters(in: r, with: who.isEmpty ? "a person" : who)
    }

    /// The caption to train on: the prompt with the character description taken out, so the trigger word
    /// (which the export prefixes) carries the look instead of the words — "close-up portrait of a woman with
    /// red hair, smiling" → "close-up portrait, smiling". Unchanged when the description isn't in it.
    public static func trainingCaption(prompt: String, description: String) -> String {
        let who = description.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let r = descriptionRange(in: prompt, description: who) ?? photoSubjectRange(in: prompt)
            ?? (who.isEmpty ? descriptionRange(in: prompt, description: anySubject) : nil)
        else { return prompt }
        var before = String(prompt[..<r.lowerBound])
        for joiner in [" of ", " featuring ", " showing "] where before.lowercased().hasSuffix(joiner) {
            before = String(before.dropLast(joiner.count))
        }
        before = before.trimmingCharacters(in: .whitespaces)
        let after = String(prompt[r.upperBound...])
        let joined = (before + after).replacingOccurrences(of: "  ", with: " ")
        return joined.trimmingCharacters(in: .whitespaces)
    }

    /// Where the description sits in `text`, matched word by word — case, punctuation and "and" are ignored,
    /// because the enhancer keeps the words but turns "fair skin and a slightly oval face" into "fair skin,
    /// a slightly oval face". `nil` when it isn't there.
    public static func descriptionRange(in text: String, description: String) -> Range<String.Index>? {
        func words(_ s: String) -> [(word: String, range: Range<String.Index>)] {
            var out: [(String, Range<String.Index>)] = []
            var i = s.startIndex
            while i < s.endIndex {
                guard s[i].isLetter || s[i].isNumber else { i = s.index(after: i); continue }
                var j = i
                while j < s.endIndex, s[j].isLetter || s[j].isNumber || s[j] == "-" || s[j] == "'" { j = s.index(after: j) }
                let w = s[i..<j].lowercased()
                if w != "and" { out.append((w, i..<j)) }
                i = j
            }
            return out
        }
        let want = words(description).map(\.word)
        let have = words(text)
        guard !want.isEmpty, have.count >= want.count else { return nil }
        for start in 0...(have.count - want.count) where have[start].word == want[0] {
            if (0..<want.count).allSatisfy({ have[start + $0].word == want[$0] }) {
                return have[start].range.lowerBound..<have[start + want.count - 1].range.upperBound
            }
        }
        return nil
    }

    /// A training caption: the trigger word first, then the image's prompt.
    public static func caption(trigger: String, prompt: String) -> String {
        let t = trigger.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? prompt : "\(t), \(prompt)"
    }
}
