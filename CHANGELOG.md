# Changelog

Signed, notarised releases of MossForge. Per-change detail is in the commit bodies (`git log`).

## 0.2.30 — 2027-01-02

- **Remove stripes and High quality over the server and MCP.** Send `"remove_stripes": true` or `"profile": "high"`
  (15 passes), or use the same arguments of the MCP tool `generate_image`. As in the app, they need the standard SFT model
  and their optional downloads, and they can't be used for edits; a request that can't run is refused with the reason.
- **Both are off by default on the server,** so existing scripts get the same images as before.
- **`GET /v1/moss/options` shows whether each one is available** on your Mac, and if not, why.

## 0.2.29 — 2026-12-31

- **Draft profile download (experimental).** Get Models offers akhaliq's 2-step LoRA (1.2 GB, not ticked by default) for the
  *Draft — fastest* profile. It needs this version or later; older ones run it with the wrong settings.
- **Turbo recipes include the scheduler and shift.** Set them under Models → a Turbo LoRA → Turbo recipe. Two-step Turbos need
  Simple and shift 10. A Turbo LoRA exported from the Merge page now keeps its scheduler too.

## 0.2.28 — 2026-12-29

- **Remove stripes.** MOSS-Image SFT leaves faint vertical stripes in skies, walls and backdrops. A 2 MB optional
  download (Destripe, by nynxz) clears most of them with no extra time. Once installed it is on by default for the
  standard SFT models, and never applied to merges.
- **High quality profile, 15 passes.** Between the 4-step Turbo and the full 50 steps: close to the 50-step picture in
  about a fifth of the time. An optional 0.6 GB download (a student LoRA by VisualInference) for the standard SFT model.
  It can't edit images.

## 0.2.27 — 2026-12-26

- **Get Models includes an edit LoRA.** Character Studio's reference photos and Generate's Edit section need one. It is
  ticked by default (297 MB) and comes from its author's own page, chinoll/Moss-Image-Edit, which states no licence for it.
- **Character Studio finds your edit LoRA** in any folder under `models/lora`, whether it's marked Base or SFT, and looks
  again when you come back to the app.
- **Faces keep their proportions.** Each shot uses a copy of the reference photo cropped to its own shape. A square photo
  used to make faces in 2:3 images about 8% too long.
- **Fewer extra limbs.** Waist-up and wider shots use at least 6 Turbo steps, unless you set a number on Generate.
- **No more invented freckles** in images made from a reference photo.
- **Character Studio shows its recipe:** the model, Turbo, steps and LoRAs it takes from Generate.
- **Merges of Base and SFT count as both,** so LoRAs for either are offered with them.
- **Missing models are reported.** With none installed, the app could return a placeholder picture as if it were real.
- **Training starts from the measured learning rate** (3e-4), and slider training from its own defaults.
- **Smaller fixes:** theme colors on every page, and Generate is off while a layout is empty.

## 0.2.26 — 2026-12-25

- **Export any merge you've tested.** Each merge's row of test images has its own Export button, which saves that merge
  with the ratios and Turbo mix it was rendered with, even after you've moved the sliders. Merges rendered in 0.2.25
  need rendering once more first.

## 0.2.25 — 2026-12-25

- **Merge page.** Add finetuned models, give each a strength, and MossForge works out the ratios from the weights: it
  finds how much of Base and SFT each model already contains and what it learned itself, so shared parts aren't added
  twice. Ratios can also be set by hand.
- **Export the merge** as a full model (fp32 down to 4-bit), as a LoRA for stock Base and SFT, or both. The LoRA is an
  approximation; the report says how much of the merge it kept.
- **Test images before exporting.** The merge is built in memory and rendered on fixed prompts and seeds, next to
  earlier merges or a stock model. Click a picture to enlarge it and step between models.
- **Text is scored.** Harder prompts ask for exact words, places and colors, and each line shows how it came out.
- **Turbo mix.** Combine several Turbo LoRAs with their own weights, sampler and steps, and save the mix as one LoRA.
- **Simple step spacing and Euler a** for Turbo mixes.
- **Changing a server setting restarts the server reliably.** The restart could fail because the port was still being let go.

## 0.2.24 — 2026-12-24

- **Faster Turbo images (optional).** Settings → Speed can merge the Turbo LoRA into the model as it loads: about 12% less
  time per 1024×1024 image. Off by default, because the same seed gives slightly different details.
- **One GPU job at a time, always.** A prompt enhanced through the server or MCP could run beside a generation, sharing
  its models. The engine itself now takes jobs in turn, and never unloads models under a running one.
- **Changed memory or model settings reach a running server.** It kept using the old engine, and idle unload then never
  freed the new one's models.
- **A cancelled job leaves the queue at once** instead of starting when its turn came.
- **The server is stricter about who may use it.** With network access on, other devices need the access token on the
  Server page. **Clients on other devices stop working until they send it.** This Mac needs none, but websites are refused.

## 0.2.23 — 2026-12-22

- **Memory stays level while generating.** Freed memory kept for reuse is now capped (4 GB; 2 GB under 64 GB of memory,
  1 GB under 32 GB), and files read for models and LoRAs are released at once. Batches — Character Studio builds above
  all — could grow until macOS ran out of memory. The same seed gives the same image.
- **Large images need less memory.** A 1536×1024 edit peaks at 38 GB instead of 50 GB: the reference takes half the room
  and is released before the picture is decoded, and decoding works block by block.
- **Character Studio: two reference photos.** An optional face photo for close-up to waist-up shots and an optional body
  photo for knee-up, full-body and action shots; each image uses the one that suits it. With only one set, every shot
  uses it. Describe from Photo reads the face photo first, and each image's sidecar records the photo it used.
  With a photo and no Description, the prompts name "the person in picture 1" instead of inventing traits that
  overrode the photo.
- **Character Studio: reference strength is Auto.** Measured settings replace the old 0.7, which made images of someone
  else: 1.0, and 0.9 for action shots. The slider still sets one strength for every shot. Action shots are now tall
  (2:3), because a wide canvas cut the head off. The default
  full-body and action rows name clothes and a place, so they no longer repeat the reference photo. A saved form
  still on the old defaults moves to these once; anything you changed stays.
- **Photos are read the right way up.** Portrait photos a camera stores sideways are turned before editing, Character
  Studio and training use them, and very large ones are opened at the size needed instead of in full.
- **Docs and Help: how to take reference photos**, with an example pair.

## 0.2.22

- **Train**: two new built-in presets from measured runs — *Fast concept (512²)* (attention only, rank 16, LR 4e-4,
  ~10 steps per image) and *Fast style (512²)* (rank 32, LR 3e-4, ~15 steps per image) — each about 10 minutes on a
  20-image set. Picking a built-in also sets its LoRA type, and the Concept and Style types now use these recipes.
- **Train**: *Fast character* lowers its learning rate to 3e-4 — the likeness still arrives by step 100 and stays clean
  to the end, without the loss creeping up.

## 0.2.21 — 2026-12-21

- **Character Studio → Describe from Photo.** Qwen3.5 reads the reference photo and writes the Description from
  lasting traits only — eye and hair colour, skin, freckles, build, age — leaving out clothes, setting, expression and
  hairstyle, which change from shot to shot.
- **Steadier character prompts.** The prompt writer keeps the description word for word and invents the clothes and
  setting itself, so hair and eyes no longer drift between images; no more doubled camera angles.
- **Better training captions.** Exported captions leave the description out (`trigger, close-up portrait, smiling…`),
  so the trigger word learns the look.
- Settings → Prompts: the Character Studio prompt rules and the describe instruction are editable, with Try it.

## 0.2.20 — 2026-12-21

- **Training test images look like real use.** They now render on the SFT model + the Turbo (4 steps, CFG 1) with the
  LoRA as trained so far — about 4 s each instead of 23 s. The old Base + CFG 3 previews made a healthy LoRA look
  burned. (Without the Turbo installed they fall back to the old way.)
- **Fast character is faster:** on Macs with 64 GB or more the preset turns Save memory off.
- The Preset menu lists just the names; the summary shows under it.
- Training logs name the sampler the test images used.

## 0.2.19 — 2026-12-20

- **Fast character training is the default.** The Train page now starts on the built-in **Fast character (512²)**
  preset — 512², learning rate 4e-4, about 25 steps per image — which learned a 12-image character in about 9 minutes
  on an M2 Ultra, where the old 1024² settings showed no likeness after half an hour. The **Character** type uses the
  same recipe. LoRAs trained this way render sharp at 1024².
- **One Preset menu:** built-in presets and your preset files in one place; the old Quick test / Standard / Detailed
  presets are gone. More measured built-ins (Concept, Style, LoKr) will follow.

## 0.2.18 — 2026-12-20

- **Fixed: training could close MossForge without a message.** MLX kept every step's freed buffers (~43 GB a step
  at 1024²), so memory grew until macOS ended the app. Training now caps that cache: memory stays flat (~23 GB
  footprint at 1024²) and losses are unchanged. If a run is ever cut off, the Train page says so next launch.
- **Training logs (opt-in):** Settings → Diagnostics & feedback → **Write training logs** writes a plain-text log per
  run beside its checkpoints — settings, every step's loss, time and memory, and any error; never captions or
  prompts. Saved line by line, so it survives a crash. `moss-mlx train --log` on the command line.
- **Training preset files:** Train → **Preset Files** saves the page's settings as a small JSON file, imports
  presets someone sent you, and lists the ones in `<models>/presets/training/` — new tested settings no longer need
  a new build.
- **Faster training on big Macs:** measured times per step for each resolution and Save memory setting are in Help →
  Training; turning Save memory off is now ~25% faster when memory allows (it no longer fills up).

## 0.2.17 — 2026-12-18

- **Control LoRAs (ControlNet-style):** thedeoxen's MOSS-Image Control LoRAs — canny, depth, pose, lineart, scribble
  and normal — are recognised in `models/lora/`. Generate → Edit → **Control** picks one (it joins the stack at 1.0);
  drop a photo into Picture 1 and **Make Map** builds the control map, or drop a ready-made map. Works with Turbo.
- **Map extractors on this Mac:** Canny (with Low / High thresholds), pose (Apple Vision, drawn as an OpenPose
  skeleton), depth (Depth Anything V2 Small, Core ML), normal (from depth), lineart and scribble (MLX). Depth,
  lineart and scribble need small models in `models/controlnet/` — see Help → Editing → Control LoRAs.
- **Command line:** `mossforge control-map` and `moss-mlx control-map`.

## 0.2.16 — 2026-12-16

- **Models page folders:** models and LoRAs are grouped by the folder they're in. Click a folder to collapse or expand
  it, and drag folders into the order you like; both are remembered. Nothing moves on disk.
- **Models page search:** a search box (⌘F) filters the list by name, folder, family, precision or notes, with `*` and
  `?` wildcards. Folders with matches open by themselves.
- **Polish:** Generate's edit button reads **Redraw Changes**.

## 0.2.15 — 2026-12-11

- **Find region (Edit):** in the Edit mask sheet, type what to change — “the left cat” or “remove the red car” — and
  **Find** draws the mask for you. ostris' caption_grounding_2B (Qwen3.5-2B) finds the box, then the
  WeVisOne-VL-4B segmenter traces the object's outline inside it. Both run on this Mac; their weights live under
  `models/grounding/` and `models/segmentation/`.
- **Text boxes behave the same everywhere:** every box you write sentences in takes Return as a new line and has a
  grip underneath to drag its height (remembered; double-click resets). Boxes repeated in lists grow with their text.
- **Menus and shortcuts:** MossForge → Settings… (⌘,), every screen in the View menu (⌘1–⌘8), Help → MossForge Help
  (⌘?). Esc closes every sheet.
- **One layout rule:** each screen's main action is the prominent button at the bottom right and answers ⌘↩
  (Character Studio's Build and Server's Start moved there); Models (Get Models…, Import…, Rescan) and Character
  Studio (Open Gallery, Export Dataset…) actions are in the window toolbar, like Gallery's.
- **Polish:** buttons use title-style capitalisation; the Server page lists all main endpoints; directions that
  pointed to a non-existent “Settings → Privacy” now point to Settings → General → Network & server; Help's Ask and
  Stop buttons have VoiceOver names.

## 0.2.14 — 2026-11-20

- **Server request log:** the log on the Server page now stays inside the window and scrolls. Requests run oldest
  to newest and the view follows the newest one as it arrives; scroll up to see earlier ones (the last 500 are
  kept). Lines can be selected and copied, and a **Clear** button beside the heading empties the log.

## 0.2.13 — 2026-11-01

- **Settings → Prompts:** Settings now has General and Prompts tabs. Prompts shows the instructions MossForge gives
  the on-device Qwen3.5 model — the prompt enhancer's rules and its caption and layout answer formats, the
  captioner and the slider designer — and lets you edit them, with an *edited* mark, Reset per prompt and Reset all.
  Edits save as you type and apply in the app (the server and CLIs keep the built-ins); a prompt you never touched
  picks up later improvements.
- **Try it:** each prompt has an editable Test input and a Try it button that runs the prompt, as edited, and shows
  the answer, how long it took and a Copy button — tune a prompt without leaving Settings. The captioner's test
  uses the newest gallery image (or one you choose) and an optional existing caption.

## 0.2.12 — 2026-10-31

- **Turbo is now akhaliq 4-step:** after a side-by-side comparison on stock SFT and finetunes, the SFT Turbo is SFT +
  akhaliq's 4-step LoRA (4 steps, CFG 1) everywhere — the app's default, `moss-mlx generate --variant turbo`, the
  server and MCP `"turbo"`. It spelled text correctly, kept blacks clean and upscaled best. lodestones' SFT
  data-space Turbo is retired (it washed images out and added stray text); lodestones `lora_latest` at 0.7 remains
  as the **8 steps — lodestones** profile. Base keeps lodestones' Base 8-step Turbo.
- **Get Models is much faster and resumable:** big files download in 32 MB pieces over 8 connections at once
  (14 → 54 MB/s on our test line), the progress line shows speed and time left, and **Cancel**, a dropped
  connection or quitting keeps what's downloaded — the button then reads **Resume**. Each piece is retried
  before giving up.
- **New model bundle:** Essentials now contains SFT with the akhaliq 4-step Turbo built in (5.4 GB, stock sampler);
  the optional groups are SFT, Base, the akhaliq and lodestones `lora_latest` LoRAs, and the Base Turbo.
- **Settings → Memory** (Automatic / Keep models loaded / Save memory): on Macs with enough memory the text encoder
  and the other models stay loaded between jobs — images come ~2.5 s faster on a 192 GB Mac, and Enhance,
  Caption, Help and VOSR2 no longer unload the image model. 64 GB Macs keep the memory-saving behaviour.
- **One shared Qwen3.5:** the text encoder, the enhancer, the captioner and Help now share one copy of the model
  instead of loading their own (about 30 GB less with everything loaded), so Layout from prompt → Generate loads
  nothing again.
- **Fix:** Layout from prompt no longer fails when the model leaves an optional field blank or labels a box with
  an unexpected category.

## 0.2.11 — 2026-10-30

- **Extract LoRA:** Models → Tools → **Extract LoRA…** turns a finetune or merge into a LoRA against its parent
  (Base or SFT, picked from the model's family and changeable), at a chosen rank or an energy/threshold cutoff. The
  LoRA lands in `lora/extracted/` and applies to the parent like any other LoRA — a few hundred MB instead of a
  10 GB model. It's an approximation: on DirtyMoss a rank-64 LoRA keeps the style and layout but not every detail,
  so compare before deleting a finetune. Also `moss-mlx extract-lora`.

## 0.2.10 — 2026-10-30

- **LoRA strength range:** each LoRA can have its own strength range, set in Models → **Slider range** (−2 to 2
  unless changed). Generate's strength slider spans it, so LoRAs made for big weights (e.g. −10 to 10) are usable;
  sliders trained in MossForge bring their recommended range with them. Type in the box beside the slider to go
  past either end.
- **Fix:** a LoRA's **Default strength** from the Models screen is now used when you add it in Generate (it always
  started at 1.0).

## 0.2.9 — 2026-10-28

- **Internal:** the app's own padding, frames, fonts and the sidebar column width are declared on its
  Tweakbench tags. Release builds lay out exactly as before; developer builds
  can now override those values directly.

## 0.2.8 — 2026-10-28

- **Fix:** diffusion models saved by Forge's checkpoint merger (every tensor under `model.diffusion_model.`) load
  and convert/fuse/merge like any DiT, instead of failing with "not a MOSS-Image DiT".

## 0.2.7 — 2026-10-28

- **Character Studio:** the reference photo now restages through chinoll's Moss-Image-Edit LoRA at a new
  **Strength** slider (default 0.7), so rows no longer copy the reference pose. The model library now recognises
  bare `lora_A`, LoHa and LoKr edit LoRAs (they were hidden as "unknown").
- **MCP:** `edit_image` takes `edit_layout` (`auto`, `mossForge`, `ai-toolkit`, `ai-toolkit (kv_cache off)`,
  `Moss-Image-Edit`), like the HTTP edit route.

## 0.2.6 — 2026-10-27

- **Edit LoRAs:** community edit LoRAs work — chinoll/Moss-Image-Edit and akhaliq/MOSS-Image-Edit-HQ (armV5) —
  with ComfyUI's four reference layouts, read from the LoRA (or picked in Generate → Edit → Layout).
- **Generate → Edit:** up to four drag-and-drop reference wells ("Picture 1…4"); **Mask…** paints where Picture 1
  may change and keeps everything else exactly. With Turbo on, edits run its LoRA on flow Euler, CFG 1.
- **Character Studio:** an optional reference photo, restaged in every image through an edit LoRA.
- **LoHa LoRAs** load (comfyanonymous's 4 MP hires LoRA); 2048² images no longer crash while decoding.
- **Get Models:** download the model bundle (default FiditeNemini/MossForge, set in Settings → Folders) from
  Models or Generate's first-run banner; `mossforge models list | download`.
- Seed shown as a plain number; Share and Save are labelled buttons.

## 0.2.5 — 2026-10-27

- **Fix:** a fused Turbo's `…-dataspace.safetensors` adapter is no longer listed as a diffusion model
  (picking it failed with "not a MOSS-Image DiT").

## 0.2.4 — 2026-10-27

- **Generate → Turbo:** new choice *None — model is already 8-step, CFG 1* for a few-step model
  without a recipe file: 8 steps, CFG 1, no Turbo LoRA.

## 0.2.3 — 2026-10-27

- **Fix:** `moss-mlx convert | fuse | merge` now go through the engine like the app, so a Turbo LoRA
  fused on the command line keeps its settings file and data-space file and runs as an 8-step
  Turbo model with `generate --model`.
- Themed sidebar hover re-checked in the Xcode-built app (no change needed).

## 0.2.2 — 2026-10-25

- Help, Feedback and the theme layer reworked; the Help composer buttons no longer stack in Tweakbench builds.
