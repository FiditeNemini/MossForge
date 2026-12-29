# NOTES — provenance & licences

## Licences

| Thing | Licence | Notes |
|---|---|---|
| MossForge source (this repo) | Apache-2.0 | `LICENSE` |
| MOSS-Image **code** ([OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)) | Apache-2.0 | incl. the ComfyUI node (`comfyui/moss-image/LICENSE`, Apache-2.0) |
| MOSS-Image **weights** (OpenMOSS-Team/MOSS-Image-Base, -SFT; Comfy-Org repacks) | Apache-2.0 | Commercial use, redistribution and fine-tunes are permitted under Apache-2.0 terms (keep the licence + NOTICE, state changes). Never committed here — size, not licence. |
| Qwen3.5-9B text encoder | Apache-2.0 (Qwen) | verify on the HF card before bundling |
| FLUX.2 VAE (`models/vae/flux2-vae.safetensors`) | **Apache-2.0** | BFL's `flux2` README, section "FLUX.2 autoencoder": *released under Apache 2.0* at `black-forest-labs/FLUX.2-dev/ae.safetensors`. The autoencoder's licence is separate from the [dev] transformer's non-commercial licence; [klein] 4B (Apache-2.0) also ships it. Bundle with the Apache-2.0 notice. |
| Community: lodestones DMD, toxicdog INT8 Turbo, akhaliq turbo | Apache-2.0 | see `docs/dev/technical-reference.md` |
| Community: VisualInference/MOSS-Image-SFT-Turbo-MLX (student LoRA), nynxz/MOSS-Image (Destripe LoRA) | Apache-2.0 | Sampler in `Sources/MossForgeCore/HybridTurbo.swift` adapted from felix-ab/moss-image-mlx `turbo.py` (Apache-2.0), 2026-12-29 |
| Community: Kijai/MOSS-image_experimental LoRAs | no licence tag | treat as all-rights-reserved until clarified |

## Reference code (read-only, not a build dependency)

- [OpenMOSS/MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) — clone it to `Reference/MOSS-Image` to
  read alongside the port. Used for: DiT forward (`comfyui/moss-image/model.py`), config derivation
  (`loaders.py`), prompt template (`text_encoder.py`), size presets (`gradio_presets.py`), inference
  defaults + layout schema (`USERGUIDE.md`).

## Adapted from the reference (independent Swift)

| MossForge file | Adapted from | What |
|---|---|---|
| `MossForgeEngine/MossDiTConfig.swift` | `comfyui/moss-image/loaders.py::model_config` | header → config derivation |
| `MossForgeEngine/MossRoPEIndex.swift` | `comfyui/moss-image/model.py::_RoPE` | 4D coordinates + bands; `angles` = the `_rotate` table |
| `MossForgeMLX/.../MossDiT.swift`, `Scripts/dit_ref.py` | `comfyui/moss-image/model.py` (Apache-2.0) | DiT forward; the torch ref is a near-verbatim transcription with plain torch ops |
| `MossForgeCore/MossDimensions.swift` | `gradio_presets.py::fit_size` | pixel-budget sizing |
| `MossForgeCore/MossVariant.swift` (`MossPromptTemplate`) | `comfyui/moss-image/text_encoder.py` | chat template, 4096 cap |
| `MossForgeCore/MossSchedule.swift` | Technical report App. J | shifted σ grid |
| `MossForgeCore/LayoutPrompt.swift` | `USERGUIDE.md` "Layout Prompts" | JSON schema |
| `MossForgeCore/MossPromptCompiler.swift` (+ tests) | `skills/moss-image-prompt-enhancer/scripts/compile_prompt.py` (+ `test_compile_prompt.py`) | port; golden outputs from the Python reference |
| `MossForgeCore/MossEnhancerPrompt.swift` | `skills/moss-image-prompt-enhancer/SKILL.md`, `references/layout.md` | condensed into the system prompt |

## Ported models (independent Swift/MLX)

- **Upscalers:** VOSR2 ([cswry/VOSR](https://github.com/cswry/VOSR), Apache-2.0) with DINOv2-L
  (Apache-2.0) and the Qwen-Image / Wan VAE (Apache-2.0); Real-ESRGAN and SPAN architectures (verified against
  [spandrel](https://github.com/chaiNNer-org/spandrel) outputs). PIL bicubic and OpenCV filters are written
  from the published algorithms.
- **Captioner / vision tower:** Qwen3.5-9B's vision model and interleaved M-RoPE, transcribed from
  transformers 5.8 (`Qwen3_5VisionModel`, `Qwen3_5Model.get_rope_index`, `apply_interleaved_mrope`;
  Apache-2.0, read for semantics). The recaption prompt is quoted verbatim from the MOSS-Image `USERGUIDE.md`
  (Apache-2.0).
- **Concept Sliders:** the training objective from Gandikota et al., "Concept Sliders: LoRA Adaptors for
  Precise Control in Diffusion Models" (2023), on MOSS's flow sampler.
- **LoKr / LoHa:** the LyCORIS adapter formats (Kronecker and Hadamard products).
- **Find region — grounding:** ostris/caption_grounding_2B (Qwen3.5-2B) runs on the captioner's Qwen3.5 stack;
  its prompt format and output grammar come from the model card (`Scripts/grounding_ref.py` is the torch reference).
- **Find region — segmentation:** WeVisOne-VL-4B (`MossSegmenter`, `WeVisOneDecoder`, `Qwen3VLText`, Core
  `WeVisOneSegmentation`, Engine `WeVisOneMath`, `Scripts/segment_ref.py`) is an independent transcription of
  [Tencent/WeVisOne-VL](https://github.com/Tencent/WeVisOne-VL) @ 80ecbdd (Apache-2.0; `engine.py`, `prompts.py`,
  `feature_bridge.py`, `mask_decoder.py`, `msda.py` read for semantics) and of transformers' `qwen3_vl`
  (Apache-2.0) for the Qwen3-VL-4B text stack and DeepStack mergers. `grid_sample` is a 4-corner bilinear gather.

## Algorithm references (no code copied)

| MossForge file | Reference | Notes |
|---|---|---|
| `MossForgeMLX/.../FluxVAE.swift`, `Sources/MossForgeEngine/MossLatentFormat.swift`, `Scripts/vae_ref.py` | ComfyUI `comfy/ldm/modules/diffusionmodules/model.py` (LDM Encoder/Decoder, originally CompVis latent-diffusion, MIT) and `comfy/ldm/models/autoencoder.py` (`batch_norm_latent`) | ComfyUI is **GPL-3.0**: it was read for the algorithm and constants only (eps 1e-4, `(c pi pj)` order, posterior mean, pad (0,1,0,1)); the Swift and the torch reference are independent implementations. Keep it that way — don't paste ComfyUI code here. |
| `MossForgeMLX/.../Qwen35Encoder.swift`, `Sources/MossForgeEngine/Qwen35TextConfig.swift`, `Scripts/encoder_ref.py` | ComfyUI `comfy/text_encoders/qwen35.py` + `llama.py`, `comfy/sd1_clip.py`; Qwen/Qwen3.5-9B `config.json` | Read for semantics only (GPL-3.0): (1+w) RMSNorms, gated q, partial split-half RoPE θ 1e7, chunked delta rule (torch ref), `layer="last"` = final-norm output, no BOS/padding. Independent implementations. |
| `MossForgeMLX/.../MossLoRAExtractor.swift`, `Sources/MossForgeEngine/MossLoRAExtraction.swift` | Halko, Martinsson & Tropp 2011, "Finding structure with randomness" (randomized range finder + power iterations); kohya-ss `networks/extract_lora_from_models.py` for the idea of LoRA-from-diff (alpha = rank, √σ split is our choice) | Algorithm only. Independent Swift/MLX. |


### Community methods (algorithm only, no code copied)

- **Edit LoRAs / reference tokens** — the clean-reference-tokens-on-the-unused-RoPE-axis, timestep-0 method as
  described by Ostris (AI Toolkit MOSS edit training; `ostris/ComfyUI-MOSS-Image-Ostris-Edit`, MIT, README only) and
  `thearkorbit/moss-image-edit-lora-poc` (Apache-2.0, model card). Dataset layout = AI Toolkit's (`control/`).
  Implemented independently in `MossDiT.references`, `MossRoPEIndex.referencePositions`, `EditDatasetScanner`.
- **Edit layouts** (2026-10-27) — ComfyUI PR #17296 "Support MOSS-Image edit LoRAs" (`comfy/ldm/moss_image/model.py`,
  `comfy_extras/nodes_moss_image.py`; ComfyUI is **GPL-3.0**, so read for semantics only, nothing copied): the four
  `EDIT_FORMATS`, isolated references with per-block cached K/V, the `f_offset` shift, "Picture N:" + ≤ 384² vision
  prompt. Written independently as `MossEditLayout`, `MossDiT.isolatedReferenceKV`, `MossRoPEIndex.referenceSequence`,
  `MossPipeline.referencePictures`. chinoll/Moss-Image-Edit (no licence stated for the weights; its project code is
  GPLv3 and was not used) and akhaliq/MOSS-Image-Edit-HQ (labelled Apache-2.0, but trained on from chinoll's weights) model cards for formats and settings.
- **LyCORIS LoHa** — `ΔW = (w1_a·w1_b) ⊙ (w2_a·w2_b)·α/r` from the LyCORIS format (comfyanonymous's hires LoRA
  headers), in `MossLoRAKeyMap` (`.hadamard`) and `MossDiT.attachLoRA` / `MossModelTools.fuseLoRA`.
- **Gradient checkpointing** — MLX Python's `mx.checkpoint` idea (custom function whose VJP recomputes), written
  against mlx-swift's `CustomFunction`/`vjp`.

## Copied from MIT-licensed code

| MossForge file | Source | Licence |
|---|---|---|
| `MossForgeMLX/Sources/MossForgeMLX/GatedDelta.swift` (Metal kernel body) | mlx-lm `mlx_lm/models/gated_delta.py` `_make_gated_delta_kernel` (scalar gate, no mask) | MIT, Copyright © 2025 Apple Inc. — keep the attribution comment |


## Downloaded (gitignored, under `models/`)

- `models/lora/kijai/moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors` from
  https://huggingface.co/Kijai/MOSS-image_experimental (2026-10-18). **No licence tag — local testing only;
  never bundle or redistribute** until Kijai clarifies.

- `models/lora/lodestones-dmd/{time_embedding,dataspace}.safetensors, README.md` from
  https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd (2026-10-18), **Apache-2.0**.
  `Scripts/turbo_ref.py` followed that README + the demo Space's sampler loop (algorithm only). The SFT
  data-space files, `turbo_ref.py` and `turbo-parity` were removed 2026-10-31 (Turbo = akhaliq 4-step); the
  SFT repo's `lora_latest.safetensors` stays as `lora/lodestones/lodestones-8step-sft-latest.safetensors`.

- `models/text_encoders/qwen3.5-9b-tokenizer/{tokenizer.json,tokenizer_config.json,config.json,LICENSE}` from
  https://huggingface.co/Qwen/Qwen3.5-9B (2026-10-18). Licence: **Apache-2.0** (LICENSE file checked).

- `models/grounding/caption_grounding_2B/` from https://huggingface.co/ostris/caption_grounding_2B (2026-12-11),
  **Apache-2.0** (model card; base Qwen/Qwen3.5-2B, Apache-2.0).

- `models/segmentation/WeVisOne-VL-4B/` from https://huggingface.co/tencent/WeVisOne-VL-4B (2026-12-11),
  **Apache-2.0** (LICENSE file). `mask_decoder.safetensors` is generated once from `mask_decoder.pt` by
  `Scripts/segment_ref.py` (MLX can't read pickles). Both are in the model bundle's *Find region* group.

- `models/vosr/{VOSR2,dinov2-large,qwen_image_vae.safetensors}` and `models/esrgan/`: VOSR2 (hf CSWRY/VOSR), DINOv2-L (facebook/dinov2-large) and the
  Qwen-Image VAE are **Apache-2.0**; RealESRGAN ×2plus is **BSD-3-Clause**; other ESRGAN/SPAN files
  (UltraSharp, Remacri, ClearReality) carry their authors' licences — check before bundling.


## Canny edge map (2026-12-18)

`Sources/MossForgeCore/ControlMap.swift` `CannyEdges` is an independent Swift implementation of OpenCV's
`cv::Canny` (Apache-2.0) as comfyui_controlnet_aux's `CannyEdgePreprocessor` calls it on an RGB image — written
from the algorithm's description (Sobel, L1 magnitude, OpenCV's NMS tie rule, hysteresis), no code copied. The
control LoRAs it feeds are thedeoxen's MOSS-Image Control collection (Apache-2.0, user-downloaded, not bundled).

## Control-map extractors (2026-12-18)

Ported from comfyui_controlnet_aux (Apache-2.0) by reading its code, no code copied: `LineartNet`
(informative-drawings generator, MIT — `lllyasviel/Annotators` `sk_model2.pth`), `HEDNet` (ControlNetHED_Apache2 —
`ControlNetHED.pth`), the DWPose `draw_pose` drawing tables (`OpenPose`), HED's `safe_step`, `resize_image_with_pad`.
Depth runs Apple's Core ML Depth Anything V2 Small (apple/coreml-depth-anything-v2-small, Apache-2.0). Pose uses Apple
Vision. All weights are user-downloaded under `models/controlnet/` and not bundled (the Annotators repo is
licence "other": don't add those two files to the public model bundle without checking).

## Smart merge (2026-12-25)

`SmartMerge.swift`, `MossSmartMerge.swift` and the Merge page are original work, developed from the Python
`moss_automerge.py` (not a dependency).

"Simple" step spacing and "Euler a" (2026-12-25): `MossScheduleKind.simple` is ComfyUI's Simple on the shifted flow
schedule; `MossGuidance.ancestral` is the rectified-flow ancestral step ComfyUI and Forge use, derived here from its
two conditions (signal 1 − σ, noise variance σ²). No code copied. Seeds don't match Forge's: the noise differs.
