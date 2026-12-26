import Foundation
import MossForgeCore

/// The app's backend while the models aren't there: everything that needs weights says what is missing.
/// (`StubBackend` returns placeholder images and captions, which a new user would take for real ones.)
public struct MissingModelsBackend: EngineBackend {
    /// What is missing, in words: "a diffusion model", "FLUX.2 VAE".
    public let missing: [String]

    public init(missing: [String]) { self.missing = missing }

    public var name: String { "no models" }
    public var capabilities: EngineCapabilities { .modelInspection }

    private var error: EngineError {
        .modelsMissing("Models missing: \(missing.joined(separator: ", ")). Use Get Models on the Models page, or choose your models folder in Settings.")
    }

    public func generate(_ request: GenerationRequest, progress: ProgressHandler?) async throws -> GenerationResult { throw error }
    public func enhancePrompt(_ request: PromptEnhanceRequest, progress: ProgressHandler?) async throws -> String { throw error }
    public func upscale(_ request: UpscaleRequest, progress: ProgressHandler?) async throws -> UpscaleResult { throw error }
    public func caption(_ request: CaptionRequest, progress: ProgressHandler?) async throws -> MossCaption { throw error }
    public func runModelTool(_ request: ModelToolRequest, progress: ProgressHandler?) async throws -> ModelToolResult { throw error }
    public func trainLoRA(_ request: TrainingRequest, samples: [TrainingSample], progress: ProgressHandler?) async throws -> TrainingResult { throw error }
    public func chat(_ request: ChatRequest, progress: ProgressHandler?, onText: TextStreamHandler?) async throws -> String { throw error }
}
