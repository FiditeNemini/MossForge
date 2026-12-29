import Foundation
import Testing

@testable import MossForgeCore

/// Remove stripes (Destripe) and the 15-pass "High quality" recipe are for OpenMOSS's own SFT weights only: a merge
/// may already have a debanding LoRA built in, and the student LoRA was trained on stock SFT.
@Suite("StockSFT — Remove stripes and the High quality recipe")
struct StockSFTTests {
    @Test func recognisesStockSFTByName() {
        for name in [
            "moss_image_sft_bf16.safetensors", "moss_image_sft_fp32.safetensors", "moss_image_sft_int8_convrot.safetensors",
            "moss_image_sft_akhaliq-4step-sft_int8_convrot.safetensors",
        ] { #expect(StockSFT.matches(fileName: name), "\(name)") }
        for name in [
            "moss_image_base_bf16.safetensors", "MyMerge_bf16.safetensors", "SNOFS-V1.1-BF16-25Steps-SFT.safetensors",
            "moss_image_sft_mymerge_bf16.safetensors", "moss_image_sft_canny_control_lora.safetensors",
        ] { #expect(!StockSFT.matches(fileName: name), "\(name)") }
    }

    @Test func destripeIsAddedOnceAndNeverOnTopOfADebandingLoRA() {
        let destripe = URL(fileURLWithPath: "/m/lora/nynxz/nynxz-destripe-sft.safetensors")
        let style = LoRASpec(url: URL(fileURLWithPath: "/m/lora/styles/film.safetensors"))
        let added = StockSFT.removingStripes(from: [style], destripe: destripe)
        #expect(added == [style, LoRASpec(url: destripe, strength: 1.5)])
        #expect(StockSFT.removingStripes(from: added, destripe: destripe) == added)
        let kijai = LoRASpec(url: URL(fileURLWithPath: "/m/lora/kijai/moss_image_sft_debanding.safetensors"), strength: -0.5)
        #expect(StockSFT.removingStripes(from: [kijai], destripe: destripe) == [kijai])
    }

    /// `hybridStudent` is a new optional key, not a new `route`: older versions skip it and still read the file.
    @Test func sidecarMarksAStudentAndOldSidecarsStillRead() throws {
        let old = try JSONDecoder().decode(ModelSidecar.self, from: Data(#"{"families": ["sft"], "strength": 0.15}"#.utf8))
        #expect(!old.isHybridStudent)
        let new = try JSONDecoder().decode(ModelSidecar.self, from: Data(#"{"families": ["sft"], "hybridStudent": true}"#.utf8))
        #expect(new.isHybridStudent && new.distill == nil)
        #expect(try JSONDecoder().decode(ModelSidecar.self, from: JSONEncoder().encode(new)) == new)
    }

    @Test func highQualityProfileSitsBetweenFastAndFull() throws {
        let ids = GenerationProfile.builtIn.map(\.id)
        let p = try #require(GenerationProfile.builtIn.first { $0.id == "high" })
        #expect(p.turbo == StockSFT.studentPath && p.model == "diffusion_models/moss_image_sft_bf16.safetensors" && p.steps == nil)
        #expect(ids.firstIndex(of: "fast")! < ids.firstIndex(of: "high")! && ids.firstIndex(of: "high")! < ids.firstIndex(of: "full")!)
    }
}
