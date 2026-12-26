import Foundation
import Testing

@testable import MossForgeCore
@testable import MossForgeEngine

/// A new user's app has no models (or only some). It must say so, never return the stub's placeholder images.
@Suite("MissingModelsBackend — no models yet")
struct MissingModelsBackendTests {
    private let engine = MossEngine(backend: MissingModelsBackend(missing: ["a diffusion model", "FLUX.2 VAE"]))

    @Test func refusesEverythingThatNeedsWeights() async throws {
        #expect(engine.capabilities == .modelInspection)
        #expect(engine.backendName != StubBackend().name)
        await #expect(throws: EngineError.self) { try await engine.generate(GenerationRequest(prompt: "a cat")) }
        await #expect(throws: EngineError.self) { try await engine.enhancePrompt(PromptEnhanceRequest(prompt: "a cat")) }
        await #expect(throws: EngineError.self) { try await engine.caption(CaptionRequest(image: URL(fileURLWithPath: "/x.png"))) }
        await #expect(throws: EngineError.self) { try await engine.upscale(UpscaleRequest(image: URL(fileURLWithPath: "/x.png"))) }
    }

    @Test func theErrorNamesWhatIsMissingAndWhereToGetIt() async {
        do {
            _ = try await engine.enhancePrompt(PromptEnhanceRequest(prompt: "a cat"))
            Issue.record("expected an error")
        } catch {
            let text = "\(error)"
            #expect(text.contains("a diffusion model") && text.contains("FLUX.2 VAE") && text.contains("Get Models"))
        }
    }
}
