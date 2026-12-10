import Foundation

/// tencent/WeVisOne-VL-4B (Apache-2.0) as Find region's segmenter: a Qwen3-VL-4B fine-tune that writes
/// `<ref>phrase</ref><box><x1><y1><x2><y2><OBJ></box>` and a 9.6M-parameter decoder that turns each `<OBJ>`
/// token's last hidden state, its box and the ViT features into a full-resolution alpha matte.
///
/// MossForge already has the boxes (caption grounding), so it doesn't generate: it **teacher-forces** the
/// reply with those boxes (`wevisone_vl/engine.py::decode_masks`) and runs one forward pass. Prompt wording
/// from `wevisone_vl/prompts.py` (task "segmentation"), reply format from `training/README.md`.
public enum WeVisOneSegmentation {
    public static let system = "You are a helpful assistant."
    public static let imagePad = "<|image_pad|>"
    public static let objToken = "<OBJ>"
    /// The engine's processor budget: `min_pixels` 16·32², `max_pixels` 2025·32².
    public static let minPixels = 16 * 32 * 32
    public static let maxPixels = 2025 * 32 * 32
    /// The decoder's RGB canvas: the photo bicubic-resized (anisotropically) to 1024², values in [0, 1].
    public static let canvas = 1024
    /// Pre-merge ViT blocks the decoder reads (DeepStack merger inputs 5/11/17 and the final merger's 23).
    public static let featureBlocks = [5, 11, 17, 23]

    /// `build_prompt("segmentation", phrase)`: the phrase ends with `.`, `?` or `!`.
    public static func prompt(_ phrase: String) -> String {
        var p = phrase.trimmingCharacters(in: .whitespacesAndNewlines)
        if let last = p.last, !".?!".contains(last) { p += "." }
        return "Locate the instances that match the following description and provide the alpha mattes: " + p
    }

    /// The assistant turn: every box (0–1000 grid) followed by `<OBJ>`, comma-joined in one `<box>`.
    public static func reply(phrase: String, boxes: [GroundingBox]) -> String {
        func bin(_ v: Int) -> String { "<\(min(1000, max(0, v)))>" }
        let body = boxes.map { bin($0.x1) + bin($0.y1) + bin($0.x2) + bin($0.y2) + objToken }.joined(separator: ",")
        return "<ref>\(phrase.trimmingCharacters(in: .whitespacesAndNewlines))</ref><box>\(body)</box>"
    }

    /// The whole teacher-forced chat (`apply_chat_template(..., add_generation_prompt=False)`).
    public static func chat(imageTokens: Int, phrase: String, boxes: [GroundingBox]) -> String {
        "<|im_start|>system\n\(system)<|im_end|>\n<|im_start|>user\n<|vision_start|>"
            + String(repeating: imagePad, count: imageTokens) + "<|vision_end|>" + prompt(phrase) + "<|im_end|>\n"
            + "<|im_start|>assistant\n" + reply(phrase: phrase, boxes: boxes) + "<|im_end|>\n"
    }

    /// The decoder's `boxes01`: xyxy in [0, 1] (bins / 1000, as `parse_seg_boxes`).
    public static func unitBox(_ box: GroundingBox) -> [Float] {
        [box.x1, box.y1, box.x2, box.y2].map { Float(min(1000, max(0, $0))) / 1000 }
    }
}
