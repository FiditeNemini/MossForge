import Foundation
import MossForgeCore
import Testing

@testable import MossForgeEngine

/// Generate's Remove stripes switch and High quality (15 passes) profile over HTTP: the app's rules (stock SFT only, no
/// edits, the LoRA must be installed), but a request that breaks one is refused instead of quietly running without it.
@Suite("Server — Remove stripes and High quality")
struct StockSFTAddOnServerTests {
    let models = FileManager.default.temporaryDirectory.appendingPathComponent("mf-addons-\(UUID().uuidString)")
    static let sft = "diffusion_models/moss_image_sft_bf16.safetensors"
    static let everything = [sft, StockSFT.destripePath, StockSFT.studentPath, "lora/edit.safetensors", "lora/kijai/debanding.safetensors"]

    func install(_ files: [String] = everything) throws {
        for f in files {
            let url = models.appendingPathComponent(f)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: url.path, contents: Data())
        }
    }

    func request(_ json: String) throws -> GenerationRequest {
        try MossGenerationBody(json: Data(json.utf8)).makeRequest(modelsDirectory: models)
    }

    func refusal(_ json: String) -> String? {
        do { _ = try request(json); return nil } catch EngineError.invalidRequest(let m) { return m } catch { return "other: \(error)" }
    }

    func send(_ method: String, _ path: String, _ body: String = "") async throws -> (Int, [String: Any]) {
        let r = await MossServerRouter(engine: MossEngine(), modelsDirectory: models)
            .handle(HTTPRequest(method: method, path: path, body: Data(body.utf8)))
        return (r.status, (try? JSONSerialization.jsonObject(with: r.body) as? [String: Any]) ?? [:])
    }

    @Test func bothAreOffUnlessAsked() throws {
        try install()
        for json in [#"{"prompt":"x"}"#, #"{"prompt":"x","remove_stripes":false,"profile":null}"#] {
            let r = try request(json)
            #expect(r.loras.isEmpty && r.hybrid == nil && r.steps == 50)
        }
    }

    @Test func removeStripesAddsDestripeAtTheStrengthForTheSize() throws {
        try install()
        let r = try request(#"{"prompt":"x","variant":"turbo","remove_stripes":true}"#)
        #expect(r.loras == [LoRASpec(url: models.appendingPathComponent(StockSFT.destripePath), strength: 1.5)] && r.steps == 4)
        #expect(try request(#"{"prompt":"x","size":"512x512","remove_stripes":true}"#).loras.map(\.strength) == [1])
        // A debanding LoRA in the request already makes the same correction.
        let own = try request(#"{"prompt":"x","remove_stripes":true,"loras":[{"path":"kijai/debanding.safetensors"}]}"#)
        #expect(own.loras.map(\.url.lastPathComponent) == ["debanding.safetensors"])
    }

    @Test func highQualityRunsTheFixedRecipe() throws {
        try install()
        let r = try request(#"{"prompt":"x","profile":"high","remove_stripes":true,"seed":7}"#)
        #expect(r.hybrid?.student == LoRASpec(url: models.appendingPathComponent(StockSFT.studentPath)))
        #expect(r.variant == .sft && r.steps == 10 && r.cfg == 3 && r.seed == 7)
        #expect(r.negativePrompt == MossNegativePrompt.recommended)
        #expect(r.loras.map(\.url.lastPathComponent) == ["nynxz-destripe-sft.safetensors"])
        #expect(try request(#"{"prompt":"x","profile":"high","variant":"sft"}"#).hybrid != nil)
    }

    @Test func badCombinationsAreRefusedWithAReason() throws {
        try install()
        for (json, word) in [
            (#"{"prompt":"x","profile":"best"}"#, "unknown profile"),
            (#"{"prompt":"x","profile":3}"#, "wrong type"),
            (#"{"prompt":"x","remove_stripes":"yes"}"#, "true or false"),
            (#"{"prompt":"x","remove_stripes":1}"#, "true or false"),
            (#"{"prompt":"x","profile":"high","variant":"turbo"}"#, "'variant'"),
            (#"{"prompt":"x","profile":"high","variant":"base"}"#, "'variant'"),
            (#"{"prompt":"x","profile":"high","steps":15}"#, "'steps'"),
            (#"{"prompt":"x","profile":"high","guidance_scale":4}"#, "'guidance_scale'"),
            (#"{"prompt":"x","profile":"high","cfg":4}"#, "'guidance_scale'"),
            (#"{"prompt":"x","profile":"high","shift":3}"#, "'shift'"),
            (#"{"prompt":"x","profile":"high","slg":"off"}"#, "'slg'"),
            (#"{"prompt":"x","variant":"base","remove_stripes":true}"#, "standard SFT"),
        ] { #expect(refusal(json)?.contains(word) == true, "\(json) → \(refusal(json) ?? "accepted")") }
    }

    @Test func aMissingFileIsNamedWithHowToGetIt() throws {
        try install([Self.sft])
        let stripes = try #require(refusal(#"{"prompt":"x","remove_stripes":true}"#))
        #expect(stripes.contains(StockSFT.destripePath) && stripes.contains("Get Models") && stripes.contains("--groups destripe"))
        let high = try #require(refusal(#"{"prompt":"x","profile":"high"}"#))
        #expect(high.contains(StockSFT.studentPath) && high.contains("--groups high-quality"))
    }

    @Test func withoutTheStandardModelBothAreRefused() throws {
        try install([StockSFT.destripePath, StockSFT.studentPath, "diffusion_models/MossForge-Plus_bf16.safetensors"])
        #expect(refusal(#"{"prompt":"x","remove_stripes":true}"#)?.contains("standard SFT") == true)
        #expect(refusal(#"{"prompt":"x","profile":"high"}"#)?.contains("standard SFT") == true)
    }

    @Test func editsRefuseBoth() async throws {
        try install()
        let png = MossServerUpscaleRouteTests.png(width: 64, height: 64).base64EncodedString()
        for extra in [#""profile":"high""#, #""remove_stripes":true"#] {
            let (status, body) = try await send(
                "POST", "/v1/moss/edit", #"{"prompt":"x","image":"\#(png)","loras":[{"path":"edit.safetensors"}],\#(extra)}"#)
            #expect(status == 400)
            #expect(((body["error"] as? [String: Any])?["message"] as? String)?.contains("edit") == true)
        }
    }

    @Test func aHighQualityJobReportsItsOwnSteps() async throws {
        try install()
        let router = MossServerRouter(engine: MossEngine(), modelsDirectory: models)
        let r = await router.handle(HTTPRequest(
            method: "POST", path: "/v1/moss/jobs", body: Data(#"{"prompt":"x","size":"256x256","profile":"high"}"#.utf8)))
        #expect(r.status == 202)
        #expect(await router.jobs.recent().first?.summary()["total_steps"] as? Int == 10)
    }

    @Test func optionsSayWhatIsAvailableAndWhyNot() async throws {
        func generate() async throws -> ([String: Any], [String: Any]) {
            let g = try #require(try await send("GET", "/v1/moss/options").1["generate"] as? [String: Any])
            return (try #require(g["remove_stripes"] as? [String: Any]), try #require((g["profiles"] as? [[String: Any]])?.first))
        }
        try install([Self.sft, StockSFT.studentPath])
        var (stripes, high) = try await generate()
        #expect(stripes["default"] as? Bool == false && stripes["available"] as? Bool == false)
        #expect((stripes["unavailable_reason"] as? String)?.contains(StockSFT.destripePath) == true)
        #expect(high["id"] as? String == "high" && high["available"] as? Bool == true && high["passes"] as? Int == 15)
        #expect(high["steps"] as? Int == 10 && high["unavailable_reason"] == nil)
        try install([StockSFT.destripePath])
        (stripes, high) = try await generate()
        #expect(stripes["available"] as? Bool == true && stripes["unavailable_reason"] == nil)
    }
}
