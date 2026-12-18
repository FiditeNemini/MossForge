import Foundation
import Testing

@testable import MossForgeCore

/// ControlNet-style LoRAs (thedeoxen's MOSS-Image Control collection): ai-toolkit edit LoRAs that
/// take a control map as Picture 1. Which kind a LoRA is, and the Canny map the canny one was
/// trained on (comfyui_controlnet_aux `CannyEdgePreprocessor` → OpenCV `cv2.Canny`).
@Suite struct ControlMapTests {
    static let aiToolkit = ["software": #"{"name": "ai-toolkit", "version": "0.13.41"}"#, "ss_base_model_version": "moss_image"]

    @Test func controlLoRAsAreEditLoRAs() {
        var meta = Self.aiToolkit
        meta["name"] = "moss_edit_canny_lora_v1"
        let canny = MossEditLoRAInfo(metadata: meta, filename: "moss_image_sft_canny_control_lora.safetensors")
        #expect(canny.isEdit && canny.layout == .aiToolkit && canny.control == .canny)

        // The filename alone tells too (a renamed or re-saved file without the metadata name).
        let pose = MossEditLoRAInfo(metadata: Self.aiToolkit, filename: "moss_image_sft_pose_control_lora.safetensors")
        #expect(pose.isEdit && pose.control == .pose)

        // Ordinary ai-toolkit LoRAs stay non-edit, with no control kind.
        let style = MossEditLoRAInfo(metadata: Self.aiToolkit, filename: "armV5.safetensors")
        #expect(!style.isEdit && style.control == nil)
    }

    @Test func controlKindsParseFromLoRANames() {
        #expect(MossControlKind(loraName: "moss_edit_depth_lora_v1") == .depth)
        #expect(MossControlKind(loraName: "moss_image_sft_lineart_control_lora") == .lineart)
        #expect(MossControlKind(loraName: "MOSS_Image_SFT_Scribble_Control_LoRA") == .scribble)
        #expect(MossControlKind(loraName: "moss_edit_normal_lora_v1") == .normal)
        #expect(MossControlKind(loraName: "akhaliq-edit-sft-armv5") == nil)
        #expect(MossControlKind(loraName: "candy_style") == nil)  // "canny" must be a whole word
    }

    /// OpenCV's L1 Canny on a vertical step: one thin line on the step's bright side, nothing in flat areas.
    @Test func cannyFindsAThinLineOnAStep() {
        let w = 16, h = 8
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h { for x in 8..<w { for c in 0..<3 { rgb[(y * w + x) * 3 + c] = 200 } } }
        let edges = CannyEdges.detect(rgb: rgb, width: w, height: h, low: 100, high: 200)
        #expect(edges.count == w * h)
        for y in 0..<h {
            let row = (0..<w).filter { edges[y * w + $0] == 255 }
            #expect(row.count == 1, "row \(y): \(row)")
            #expect(row.first.map { $0 == 7 || $0 == 8 } ?? false)
        }
        #expect(Set(edges).isSubset(of: [0, 255]))
    }

    /// Hysteresis: a weak edge (between the thresholds) survives only when connected to a strong one.
    @Test func cannyHysteresisDropsIsolatedWeakEdges() {
        let w = 16, h = 8
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        // Left half: a faint step (|grad| ≈ 4·30 = 120 per channel: weak). Right: none.
        for y in 0..<h { for x in 4..<w { for c in 0..<3 { rgb[(y * w + x) * 3 + c] = 30 } } }
        let weakOnly = CannyEdges.detect(rgb: rgb, width: w, height: h, low: 100, high: 200)
        #expect(!weakOnly.contains(255))
        let lowered = CannyEdges.detect(rgb: rgb, width: w, height: h, low: 50, high: 100)
        #expect(lowered.contains(255))
    }

    /// The preprocessor's output size: the short side scaled to `resolution` (controlnet_aux
    /// `resize_image_with_pad` pads to a multiple of 64 for the detector, then crops the pad off).
    @Test func cannyWorkingSizeScalesTheShortSide() {
        #expect(CannyEdges.workingSize(width: 2000, height: 1000, resolution: 1024) == (2048, 1024))
        #expect(CannyEdges.workingSize(width: 768, height: 1024, resolution: 1024) == (1024, 1365))
        #expect(CannyEdges.workingSize(width: 512, height: 512, resolution: 1024) == (1024, 1024))
    }
}

/// The learned and drawn maps' pure parts: normals from depth, HED's safe step, the detector's
/// pad-to-64 / crop, and the OpenPose drawing tables (comfyui_controlnet_aux `util.draw_bodypose` / `draw_handpose`).
@Suite struct ControlMapMathTests {
    /// A ramp rising to the right (nearer on the right) faces left (R < 128); flat depth faces the camera.
    @Test func normalsFromDepthFollowTheSlope() {
        let w = 8, h = 8
        let flat = NormalFromDepth.rgb(depth: [Float](repeating: 0.5, count: w * h), width: w, height: h)
        #expect(flat.count == w * h * 3)
        #expect(Array(flat[0..<3]) == [128, 128, 255])
        let ramp = (0..<(w * h)).map { Float($0 % w) / Float(w) }
        let n = NormalFromDepth.rgb(depth: ramp, width: w, height: h)
        let mid = (4 * w + 4) * 3
        #expect(n[mid] < 128 && abs(Int(n[mid + 1]) - 128) <= 1 && n[mid + 2] > 128)
        // Rising toward the top of the picture (nearer at the top) faces down: G < 128.
        let up = (0..<(w * h)).map { Float(h - $0 / w) / Float(h) }
        let m = NormalFromDepth.rgb(depth: up, width: w, height: h)
        #expect(m[mid + 1] < 128 && abs(Int(m[mid]) - 128) <= 1)
    }

    /// controlnet_aux `safe_step(x, step=2)`: floor(x·3) / 2.
    @Test func safeStepQuantises() {
        #expect(ControlMapMath.safeStep(0.2) == 0)
        #expect(ControlMapMath.safeStep(0.4) == 0.5)
        #expect(ControlMapMath.safeStep(0.7) == 1)
        #expect(ControlMapMath.safeStep(1.0) == 1.5)
    }

    @Test func padsToMultiplesOf64ByEdgeAndCropsBack() {
        let w = 3, h = 2
        let rgb: [UInt8] = (0..<(w * h * 3)).map { UInt8($0) }
        let (padded, pw, ph) = ControlMapMath.padEdge(rgb: rgb, width: w, height: h, multiple: 4)
        #expect((pw, ph) == (4, 4))
        #expect(Array(padded[(0 * pw + 3) * 3..<(0 * pw + 3) * 3 + 3]) == Array(rgb[(0 * w + 2) * 3..<(0 * w + 2) * 3 + 3]))  // right edge repeats
        #expect(Array(padded[(3 * pw + 0) * 3..<(3 * pw + 0) * 3 + 3]) == Array(rgb[(1 * w + 0) * 3..<(1 * w + 0) * 3 + 3]))  // bottom repeats
        let gray = (0..<(pw * ph)).map { Float($0) }
        #expect(ControlMapMath.crop(gray, width: pw, toWidth: w, height: h) == [0, 1, 2, 4, 5, 6])
    }

    /// Half-pixel bilinear (cv2.INTER_LINEAR): a 2×1 → 4×1 upsample.
    @Test func bilinearMatchesOpenCV() {
        let r = ControlMapMath.resize([0, 1], width: 2, height: 1, toWidth: 4, toHeight: 1)
        #expect(r == [0, 0.25, 0.75, 1])
    }

    @Test func openPoseTablesMatchControlnetAux() {
        #expect(OpenPose.limbs.count == 19 && OpenPose.drawnLimbs == 17)
        #expect(OpenPose.limbs[0] == (1, 2) && OpenPose.limbs[12] == (1, 0))  // neck→right shoulder; neck→nose
        #expect(OpenPose.colors.count == 18 && OpenPose.colors[0] == [255, 0, 0] && OpenPose.colors[17] == [255, 0, 85])
        #expect(OpenPose.handEdges.count == 20)
        #expect(OpenPose.handColor(0) == [255, 0, 0])
        #expect(OpenPose.handColor(10) == [0, 255, 255])  // hue 0.5
    }
}
