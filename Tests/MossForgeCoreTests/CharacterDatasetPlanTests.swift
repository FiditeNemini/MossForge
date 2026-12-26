import Foundation
import Testing

@testable import MossForgeCore

// Sizes are MOSS ratios.
@Suite("Character Studio dataset plan")
struct CharacterDatasetPlanTests {
    @Test("default seeds span close-up to full body, one per shot")
    func defaultSeedsCoverFraming() {
        let shots = CharacterDatasetPlan.defaultSeeds.map(\.shot)
        #expect(shots == CharacterShot.allCases)
        #expect(shots.first == .closeUp)
        #expect(shots.contains(.fullBody))
        #expect(CharacterDatasetPlan.defaultSeeds.allSatisfy { !$0.prompt.isEmpty })
    }

    @Test("default pool is larger than the recommended keep range, so there's room to cull")
    func defaultPoolExceedsKeep() {
        let total = CharacterDatasetPlan.defaultSeeds.count * CharacterDatasetPlan.defaultVariations
        #expect(total > CharacterDatasetPlan.recommendedKeep.upperBound)
    }

    @Test("jobs = non-empty seeds × variations, every seed distinct")
    func jobsCountAndSeeds() {
        var seeds = CharacterDatasetPlan.defaultSeeds
        seeds[2].prompt = "   "  // blank rows are skipped
        let jobs = CharacterDatasetPlan.jobs(
            character: "a red-haired woman with freckles", seeds: seeds, variations: 5, baseSeed: 42)
        #expect(jobs.count == (seeds.count - 1) * 5)
        #expect(Set(jobs.map(\.seed)).count == jobs.count)
        #expect(!jobs.contains { $0.shot == seeds[2].shot })
    }

    @Test("each variation of a seed asks the enhancer for a different view")
    func enhanceInputsDistinct() {
        let jobs = CharacterDatasetPlan.jobs(
            character: "a red-haired woman with freckles", seeds: CharacterDatasetPlan.defaultSeeds,
            variations: 5, baseSeed: 1)
        for shot in CharacterShot.allCases {
            let inputs = jobs.filter { $0.shot == shot }.map(\.enhanceInput)
            #expect(Set(inputs).count == inputs.count)
        }
        for job in jobs {
            #expect(job.enhanceInput.contains("a red-haired woman with freckles"))
            #expect(job.enhanceInput.contains(job.shot.framing))
        }
    }

    @Test("variations clamp to the supported range")
    func variationsClamp() {
        let seeds = [CharacterSeed(shot: .closeUp, prompt: "smiling")]
        #expect(CharacterDatasetPlan.jobs(character: "x", seeds: seeds, variations: 0, baseSeed: 1).count == 1)
        #expect(
            CharacterDatasetPlan.jobs(character: "x", seeds: seeds, variations: 99, baseSeed: 1).count
                == CharacterDatasetPlan.variationRange.upperBound)
    }

    @Test("the final prompt always carries the shot framing, even if the enhancer drops it")
    func finalPromptKeepsFraming() {
        let p = CharacterDatasetPlan.finalPrompt(enhanced: "A woman on a beach at sunset.", shot: .fullBody)
        #expect(p.contains(CharacterShot.fullBody.framing))
        let already = CharacterDatasetPlan.finalPrompt(
            enhanced: "A \(CharacterShot.fullBody.framing) of a woman.", shot: .fullBody)
        #expect(already == "A \(CharacterShot.fullBody.framing) of a woman.")
    }

    @Test("the angle is re-added when the enhancer drops it, so left/right variations differ")
    func finalPromptKeepsAngle() {
        // Seen in a real run: both three-quarter variations came back as the same text.
        let same = "A close-up portrait of a woman, captured in three-quarter view under window light."
        let left = CharacterDatasetPlan.finalPrompt(enhanced: same, shot: .closeUp, angle: CharacterDatasetPlan.angles[1])
        let right = CharacterDatasetPlan.finalPrompt(enhanced: same, shot: .closeUp, angle: CharacterDatasetPlan.angles[2])
        #expect(left != right)
        #expect(left.contains(CharacterDatasetPlan.angles[1]))
    }

    @Test("seeds stay in the 32-bit range other tools reproduce, and are never 0 (= random)")
    func seedsAre32Bit() {
        let jobs = CharacterDatasetPlan.jobs(
            character: "x", seeds: CharacterDatasetPlan.defaultSeeds, variations: 8, baseSeed: UInt64(UInt32.max) - 3)
        #expect(jobs.allSatisfy { $0.seed > 0 && $0.seed <= UInt64(UInt32.max) })
        #expect(Set(jobs.map(\.seed)).count == jobs.count)
    }

    @Test("captions lead with the trigger word")
    func captionTrigger() {
        #expect(CharacterDatasetPlan.caption(trigger: "zxq woman", prompt: "standing in rain") == "zxq woman, standing in rain")
        #expect(CharacterDatasetPlan.caption(trigger: "  ", prompt: "standing in rain") == "standing in rain")
    }

    @Test("close shots are square-ish, full-body shots are tall")
    func shotAspect() {
        #expect(CharacterShot.closeUp.ratio == "1:1")
        #expect(CharacterShot.fullBody.ratio == "2:3")
        let d = CharacterShot.fullBody.dimensions(pixels: 1_048_576)
        #expect(d.height > d.width)
    }
}

/// The photo sets the look: a trait named in the instruction gets painted on ("freckles" put freckles on a
/// clear-skinned reference on SFT, Base and a merge, 2026-12-26).
@Test func theReferenceInstructionNamesNoTraits() {
    let p = CharacterDatasetPlan.referencePrompt("A close-up portrait.").lowercased()
    for trait in ["freckle", "skin", "eye", "colour"] { #expect(!p.contains(trait)) }
    #expect(p.contains("picture 1"))
}

/// Character Studio's reference photo: each row restages picture 1 (an edit LoRA's reference).
@Suite struct CharacterReferencePromptTests {
    @Test func wrapsTheRowPromptAroundPicture1() {
        let p = CharacterDatasetPlan.referencePrompt(" full-body shot, standing in a park. ")
        #expect(p.hasPrefix("Show the person from picture 1 in a new photograph: full-body shot, standing in a park. Keep their face"))
        #expect(!p.contains(".."))
    }

    static let who = "a woman in her thirties with copper-red hair, green eyes and freckles"

    @Test("the enhanced prompt keeps the description word for word")
    func finalPromptKeepsTheDescription() {
        // The enhancer paraphrased the person away: the description goes back in after the framing.
        let p = CharacterDatasetPlan.finalPrompt(
            enhanced: "A close-up portrait of a redhead smiling by a window.", shot: .closeUp, angle: "side profile", description: Self.who)
        #expect(p.hasPrefix("close-up portrait of \(Self.who), A close-up portrait"))
        #expect(p.hasSuffix("side profile."))
        // Kept verbatim: nothing added.
        let kept = "close-up portrait of \(Self.who), smiling by a window, side profile."
        #expect(CharacterDatasetPlan.finalPrompt(enhanced: kept, shot: .closeUp, angle: "side profile", description: Self.who) == kept)
    }

    @Test("training captions leave the description out so the trigger learns the look")
    func trainingCaptionDropsTheDescription() {
        let prompt = "close-up portrait of \(Self.who), smiling by a window, soft light, side profile."
        #expect(CharacterDatasetPlan.trainingCaption(prompt: prompt, description: Self.who)
            == "close-up portrait, smiling by a window, soft light, side profile.")
        let mid = "A waist-up shot of \(Self.who) sitting in a café."
        #expect(CharacterDatasetPlan.trainingCaption(prompt: mid, description: Self.who) == "A waist-up shot sitting in a café.")
        #expect(CharacterDatasetPlan.trainingCaption(prompt: "no person named", description: Self.who) == "no person named")
        #expect(CharacterDatasetPlan.trainingCaption(prompt: prompt, description: "  ") == prompt)
    }

    @Test("a near-verbatim description (commas for \"and\") still counts, in prompts and captions")
    func descriptionMatchToleratesCommasAndAnd() {
        let who = "a middle-aged woman with fair skin and a slightly oval face, hazel eyes, and a straight nose"
        let enhanced = "A full-body action shot captures a middle-aged woman with fair skin, a slightly oval face, hazel eyes, "
            + "and a straight nose, mid-stride on a windy beach."
        let p = CharacterDatasetPlan.finalPrompt(enhanced: enhanced, shot: .fullBodyAction, description: who)
        #expect(p == enhanced)  // framing and description both already there: nothing added
        #expect(CharacterDatasetPlan.trainingCaption(prompt: enhanced, description: who)
            == "A full-body action shot captures, mid-stride on a windy beach.")
    }

    @Test("an angle the enhancer half-wrote isn't appended again")
    func angleNotDoubled() {
        let p = CharacterDatasetPlan.finalPrompt(
            enhanced: "close-up portrait of her, captured from a front view.", shot: .closeUp, angle: "front view, looking at the camera")
        #expect(!p.contains("front view, front view"))
        #expect(p.hasSuffix("looking at the camera."))
    }
}

/// Two optional reference photos: each framing uses the one that shows what it needs, never both.
@Suite struct CharacterReferencePhotosTests {
    static let face = URL(fileURLWithPath: "/photos/face.png")
    static let body = URL(fileURLWithPath: "/photos/body.png")

    @Test("with both photos, head shots use the face and body shots use the body", arguments: [
        (CharacterShot.closeUp, CharacterReferenceSlot.face), (.headAndShoulders, .face), (.halfBody, .face),
        (.kneeUp, .body), (.fullBody, .body), (.fullBodyAction, .body),
    ])
    func matchesTheFraming(shot: CharacterShot, slot: CharacterReferenceSlot) {
        let choice = CharacterReferencePhotos(face: Self.face, body: Self.body).choice(for: shot)
        #expect(choice == CharacterReferenceChoice(slot: slot, url: slot == .face ? Self.face : Self.body))
    }

    @Test("a single photo serves every framing, and is recorded as what it is", arguments: CharacterShot.allCases)
    func onePhotoServesAll(shot: CharacterShot) {
        #expect(CharacterReferencePhotos(face: Self.face).choice(for: shot) == .init(slot: .face, url: Self.face))
        #expect(CharacterReferencePhotos(body: Self.body).choice(for: shot) == .init(slot: .body, url: Self.body))
    }

    @Test("measured strengths: still shots at full strength, action a little lower", arguments: CharacterShot.allCases)
    func defaultReferenceStrength(shot: CharacterShot) {
        #expect(shot.defaultReferenceStrength == (shot == .fullBodyAction ? 0.9 : 1.0))
    }

    @Test("a saved form's old default rows and strength move to the measured ones; anything edited stays")
    func upgradesOldDefaults() {
        let old = [
            CharacterSeed(shot: .fullBody, prompt: "standing relaxed, whole outfit visible, studio backdrop, even light"),
            CharacterSeed(shot: .fullBodyAction, prompt: "mid-stride, dynamic pose, on a windy beach"),
            CharacterSeed(shot: .fullBody, prompt: "in a red coat"),
        ]
        let new = CharacterDatasetPlan.upgradingOldDefaults(old)
        #expect(new.map(\.prompt) == [CharacterDatasetPlan.defaultSeeds[4].prompt, CharacterDatasetPlan.defaultSeeds[5].prompt, "in a red coat"])
        #expect(new.map(\.id) == old.map(\.id))
        #expect(CharacterDatasetPlan.upgradingOldDefault(strength: 0.7000000000000001) == nil)
        #expect(CharacterDatasetPlan.upgradingOldDefault(strength: 0.85) == 0.85)
    }

    @Test("an action shot is tall: a wide canvas cuts the head off")
    func actionShotIsTall() {
        let d = CharacterShot.fullBodyAction.dimensions(pixels: 1_048_576)
        #expect(d.height > d.width)
    }

    @Test("no photo, no reference", arguments: CharacterShot.allCases)
    func none(shot: CharacterShot) {
        #expect(CharacterReferencePhotos().choice(for: shot) == nil)
        #expect(CharacterReferencePhotos().isEmpty)
    }

    @Test("Describe from Photo reads the face photo, else the body photo")
    func describes() {
        #expect(CharacterReferencePhotos(face: Self.face, body: Self.body).describing?.slot == .face)
        #expect(CharacterReferencePhotos(body: Self.body).describing?.slot == .body)
        #expect(CharacterReferencePhotos().describing == nil)
    }
}

/// A photo with an empty Description: the prompts name the person in the photo, so the enhancer has no gap to
/// fill with invented traits (it wrote "young woman, blue eyes", and the edit LoRA followed it over the photo).
@Suite struct CharacterPhotoSubjectTests {
    static let photos = CharacterReferencePhotos(face: URL(fileURLWithPath: "/photos/face.png"))
    static let neutral = "the person in picture 1"

    @Test("only a photo without a description gets the neutral subject")
    func subject() {
        #expect(CharacterDatasetPlan.subject(description: " \n", photos: Self.photos) == Self.neutral)
        #expect(CharacterDatasetPlan.subject(description: " a tall man ", photos: Self.photos) == "a tall man")
        #expect(CharacterDatasetPlan.subject(description: "", photos: .init()) == "a person")
    }

    @Test("the neutral subject never reaches a training caption, whatever the description says by then")
    func caption() {
        let prompt = "A close-up portrait of the person in picture 1, smiling by a window."
        for description in ["", "a tall man"] {
            #expect(CharacterDatasetPlan.trainingCaption(prompt: prompt, description: description) == "A close-up portrait, smiling by a window.")
        }
    }

    @Test("however the enhancer words it, picture 1 stays out of captions", arguments: [
        "A close-up portrait of the woman from picture 1, smiling.", "A close-up portrait of the same person shown in Picture 1, smiling.",
        "A close-up portrait of the person in picture 1's likeness, smiling.",
    ])
    func paraphrase(prompt: String) {
        let caption = CharacterDatasetPlan.trainingCaption(prompt: prompt, description: "")
        #expect(!caption.lowercased().contains("picture 1") && caption.hasPrefix("A close-up portrait") && caption.hasSuffix("smiling."))
        // Already about the photo: the fallback adds the framing at most, not a second subject.
        let p = CharacterDatasetPlan.finalPrompt(enhanced: prompt, shot: .closeUp, description: Self.neutral)
        #expect(p.lowercased().components(separatedBy: "picture 1").count == 2)
    }

    @Test("the enhancer's request and the fallback prompt name the photo, never traits")
    func noInvention() {
        let who = CharacterDatasetPlan.subject(description: "", photos: Self.photos)
        let job = CharacterDatasetPlan.jobs(
            character: who, seeds: [.init(shot: .closeUp, prompt: "smiling")], variations: 1, baseSeed: 1)[0]
        #expect(job.enhanceInput.hasPrefix("close-up portrait of the person in picture 1, smiling"))
        #expect(CharacterDatasetPlan.finalPrompt(enhanced: "Soft light.", shot: .closeUp, description: who)
            == "close-up portrait of the person in picture 1, Soft light.")
    }

    @Test("traits the enhancer invents about a person it can't see are taken out")
    func inventedTraits() {
        // Real output for a character with blue hair.
        let p = CharacterDatasetPlan.finalPrompt(
            enhanced: "A knee-up shot captures the person with short brown hair, green eyes, and fair skin walking down a city street at dusk. "
                + "She wears a tailored navy blazer over a white blouse, her expression focused. "
                + "The light casts gentle shadows, highlighting the natural texture of her skin and the subtle freckles on her nose. "
                + "The composition frames her from the knees up.",
            shot: .kneeUp, description: Self.neutral)
        #expect(p == "knee-up shot of the person in picture 1, A knee-up shot captures the person walking down a city street at dusk. "
            + "She wears a tailored navy blazer over a white blouse, her expression focused. The composition frames her from the knees up.")
        for (raw, clean) in [
            ("A waist-up shot of the person in picture 1, a young woman with blue eyes, sitting in a café.",
             "A waist-up shot of the person in picture 1, sitting in a café."),
            ("A close-up portrait of the person in picture 1, a man in his thirties with a short beard, smiling.",
             "A close-up portrait of the person in picture 1, smiling."),
            // Clothes, setting and movement are the enhancer's to invent.
            ("A waist-up shot of the person in picture 1 in a brown coat with dark green buttons, their hair blowing in the wind.",
             "A waist-up shot of the person in picture 1 in a brown coat with dark green buttons, their hair blowing in the wind."),
        ] {
            #expect(CharacterDatasetPlan.withoutInventedTraits(raw) == clean)
        }
        // A description the user wrote is theirs to keep.
        let who = "a woman with short red hair"
        let kept = "close-up portrait of \(who), smiling."
        #expect(CharacterDatasetPlan.finalPrompt(enhanced: kept, shot: .closeUp, description: who) == kept)
    }

    @Test("no description and no photo: a person, not named in the caption")
    func nothingSet() {
        let p = CharacterDatasetPlan.finalPrompt(
            enhanced: "A waist-up shot of a person sitting in a café.", shot: .halfBody,
            description: CharacterDatasetPlan.subject(description: "", photos: .init()))
        #expect(p == "A waist-up shot of a person sitting in a café.")
        #expect(CharacterDatasetPlan.trainingCaption(prompt: p, description: "") == "A waist-up shot sitting in a café.")
        #expect(CharacterDatasetPlan.caption(trigger: "zxq woman", prompt: CharacterDatasetPlan.trainingCaption(prompt: p, description: ""))
            == "zxq woman, A waist-up shot sitting in a café.")
    }

    @Test("a photo removed after the prompts were written leaves no dangling picture 1")
    func photoRemoved() {
        let prompt = "A close-up portrait of the person in picture 1, smiling."
        #expect(CharacterDatasetPlan.promptWithoutPhoto(prompt, description: "") == "A close-up portrait of a person, smiling.")
        #expect(CharacterDatasetPlan.promptWithoutPhoto(prompt, description: "a tall man") == "A close-up portrait of a tall man, smiling.")
        #expect(CharacterDatasetPlan.promptWithoutPhoto("a man smiling", description: "") == "a man smiling")
    }

    /// 2026-12-26: a standing full-body shot had a third leg on 3 of 4 seeds at 4 steps, 0 of 4 at 6 or 8.
    @Test func bodyShotsGetAtLeastSixTurboSteps() {
        #expect(CharacterShot.fullBody.turboSteps(recipe: 4) == 6)
        #expect(CharacterShot.halfBody.turboSteps(recipe: 4) == 6)
        #expect(CharacterShot.fullBodyAction.turboSteps(recipe: 8) == 8)
        #expect(CharacterShot.closeUp.turboSteps(recipe: 4) == 4)
    }
}
