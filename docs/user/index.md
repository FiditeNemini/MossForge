# MossForge — user guide

> MossForge runs MOSS-Image on Apple silicon (MLX): the app, `moss-mlx` and the local server. The root
> `mossforge` CLI uses a placeholder backend (no weights needed). Which settings to use and why:
> [settings-guide.md](settings-guide.md). Sharing images, the Help assistant and private feedback:
> [help-and-feedback.md](help-and-feedback.md). Training: [training.md](training.md). Editing: [editing.md](editing.md).

## Models

**Get Models** (Models screen, or Generate's first-run banner) downloads them for you from the model bundle, a
Hugging Face repo laid out as `models/` with a checksummed manifest (default
[FiditeNemini/MossForge](https://huggingface.co/FiditeNemini/MossForge); change it in Settings → Folders → Model
bundle). **Essentials** (15.5 GB: the 4-step Turbo SFT model — SFT with akhaliq's 4-step LoRA built in, int8·convrot —
plus the Qwen3.5 encoder + tokenizer and FLUX.2 VAE) is enough to generate. The **Edit LoRA** (297 MB, also ticked by
default) is what reference photos in Character Studio and Generate → Edit run through; it comes straight from its
author's page, [chinoll/Moss-Image-Edit](https://huggingface.co/chinoll/Moss-Image-Edit), which states no licence for
it, so check with the author before using it commercially. A copy already anywhere under `models/lora` counts as installed. SFT bf16, Base bf16, the akhaliq
4-step, akhaliq 2-step (*Draft profile*, experimental) and lodestones 8-step (`lora_latest`) LoRAs for SFT, and lodestones' Base Turbo are optional groups. Downloads need network access
(Settings → General → Network & server), skip files already there and verify every SHA-256. Big files come down in 32 MB pieces over
8 connections at once (several times faster than one stream on most connections), and the progress line shows
the speed and time left. **Cancel** — or a dropped connection, or quitting — keeps every finished piece: the
button then reads **Resume** and carries on from there (each piece is retried a few times before giving up).
From the terminal (also resumable — run it again):

```sh
swift run mossforge models list                          # groups, sizes, what's installed
swift run mossforge models download --groups essentials,sft [--repo owner/name] [--models dir]
```

Or put weights under `models/` yourself (ComfyUI layout):

```
models/diffusion_models/moss_image_{base,sft}_{bf16,int8_convrot}.safetensors
models/text_encoders/qwen3.5_9b_int8_convrot.safetensors
models/vae/flux2-vae.safetensors
models/text_encoders/qwen3.5-9b-tokenizer/{tokenizer.json,tokenizer_config.json}   # from Qwen/Qwen3.5-9B
models/lora/
```

Check what you have:

```sh
swift run mossforge inspect models/diffusion_models/*.safetensors models/text_encoders/* models/vae/*
```

## Recommended settings (from the MOSS-Image user guide)

| | Base / SFT | Turbo (community, 8-step DMD) |
|---|---|---|
| Steps | 50+ | 8 (fewer works) |
| CFG | 3 (3–6; higher for short prompts) | 1 (no negative) |
| Shift | 5 | — (own sampler) |
| Size | 1 / 1.5 / 2 MP, any ratio, multiples of 16 | 1 MP |
| Extras | SLG uncond-skip at block 22 | — |

Recommended negative prompt: `nsfw, worst quality, bad anatomy, watermark, jpeg artifact`.

## Prompts

Natural language (English best; Chinese supported), tag lists, or a **JSON layout**: a summary plus
items with `[y_min, x_min, y_max, x_max]` boxes in pixels **centred on the canvas**. Write visible
text literally and keep line breaks — it renders noticeably better. Try:

```sh
swift run mossforge enhance -p "a summer sale poster" --layout
```

## Generate (MLX)

```sh
cd MossForgeMLX
swift run -c release moss-mlx generate --prompt "a red fox in snow at dawn" --size 1024x1024 --seed 42 --out fox.png
```

Defaults follow the official pipeline: 50 steps, CFG 3, shift 5, block 22 skipped in the negative
branch (`--slg official`), negative prompt = the recommended tags (`--negative ""` for none).
`--slg off` disables skipping; `--slg standard:24@3` adds standard SLG on block 24 at scale 3.
Memory: the Qwen3.5 encoder (16 GB in bf16) is released after encoding; the bf16 DiT (10 GB) and VAE
stay loaded. A 1024² × 50-step image takes **~3.75 min** on an M2 Ultra (225 s, 4.4 s/step; was 311 s /
6.05 s/step before the speed pass): cond and uncond run as one packed forward with fused kernels, and the
DiT computes in fp16 (`--dit-dtype bf16` for bf16 — 5.4 s/step on M1/M2, which lack bf16 hardware;
fp16 is also the more accurate of the two). 512² × 20 steps ≈ 30 s.

![First 1024² image](../assets/first-image-poster-1024.png)

### Turbo — few-step distillation LoRAs

A Turbo LoRA runs a family's DiT in a few steps at CFG 1 (no negative prompt). Two sampling routes:

| LoRA (suggested place) | Family | Steps | Route | Source (Apache-2.0) |
|---|---|---|---|---|
| `lora/lodestones/lodestones-8step-sft-latest` | SFT | 8 | flow Euler, shift 5, strength 0.7 (`lora_latest`) | lodestones/MOSS-Image-SFT-8-steps-dmd |
| `lora/lodestones/lodestones-8step-base` | Base | 8 | data-space DMD (+ its own `-dataspace`, `-time_embedding`); flow Euler also works | lodestones/MOSS-Image-Base-8-steps-dmd |
| `lora/akhaliq/akhaliq-4step-sft` | SFT | 4 | flow Euler, shift 5 — **the Turbo** (`--variant turbo`, server/MCP `"turbo"`) | akhaliq/MOSS-Image-SFT-4-steps (`moss_image_sft_4step_v2.0`) |
| `lora/akhaliq/akhaliq-2step-sft` | SFT | 2 | flow Euler, **Simple, shift 10** (experimental; set both under Models → Turbo recipe) | same repo (`lora_2step` = `moss_image_sft_2step_v0.1`) |

**Two steps** need the Simple scheduler and shift 10. The second step then lands on σ 0.909, a level the 4-step Turbos were
trained on; at shift 5, or with the MOSS scheduler, small text garbles and detail smears. **Models → a Turbo LoRA → Turbo
recipe** sets a LoRA's steps, scheduler and shift, and Generate follows them.

Each LoRA's family, steps, scheduler, shift, route and adapter files live in its `<file>.mfmeta.json` sidecar (edited on the app's
Models screen; without one they're guessed from the name: `sft`/`base`, `<n>step`, `<stem>-dataspace` siblings).

```sh
swift run -c release moss-mlx generate --variant turbo --prompt "…"            # SFT + akhaliq 4-step, flow
swift run -c release moss-mlx generate --variant sft --prompt "…" \
  --distill ../models/lora/lodestones/lodestones-8step-sft-latest.safetensors      # 8 steps, at its sidecar's 0.7
swift run -c release moss-mlx generate --variant base --prompt "…" \
  --distill ../models/lora/lodestones/lodestones-8step-base.safetensors            # Base, 8 steps
```

512²: 6.5 s (4-step) / ~10 s (8-step). `--model file.safetensors` runs a library DiT instead of the default;
`--steps` overrides the recipe. Any other LoRA: `--lora file.safetensors@strength`.

![Turbo 1024²](../assets/turbo-poster-1024.png)

### LoRAs and per-block strength

`--lora path[@strength[:blocks]]`, repeatable. `blocks` is either bare ranges — `21-41` applies the LoRA only
to those DiT blocks — or weights — `0-20=0,21-41=0.5,other=0` (unlisted blocks stay 1; `*=x` sets them,
`other=x` sets embedders/modulation/text adapter/head). Kijai's SFT banding fix (the SFT LoRA's later
blocks at −0.5):

```sh
swift run -c release moss-mlx generate --variant turbo --prompt "…" \
  --lora ../models/lora/kijai/moss_image_sft_lora_blocks_21_to_49_rank_512_bf16.safetensors@-0.5
```

The Models library lists every one of these forms (chinoll's bare `lora_A` files and LoHa / LoKr were missing
before 0.2.7). Accepted formats: kohya/ComfyUI (`lora_down/up/alpha`, `.diff`, `.diff_b`), PEFT (`lora_A/B`, with or without
`.weight`; `moss-edit-lora` alphas from its `adapter_config` metadata), LyCORIS LoKr (`lokr_w1/w2`) and LoHa
(`hada_w1_a/b`, `hada_w2_a/b`); split or fused qkv. LoRAs run unmerged in F32 (distillation deltas survive bf16 base
weights); LoHa has no low-rank form, so it is merged onto a saved copy of each weight (restored when removed).

**High resolution** (4 MP and up): comfyanonymous's
[MOSS_image_MAX_ULTRA_hires_lora_test](https://huggingface.co/comfyanonymous/MOSS_image_MAX_ULTRA_hires_lora_test)
is a LoHa for **Base**. Without it, 2048² repeats small tiles of the scene; with it, the composition holds
(2026-10-27, Base + lodestones 8-step, 2048², 8 steps ≈ 2 min 20 s on this Mac). Pick 4 MP in Size and add it in
LoRAs at 1.0.

## The app

```sh
Scripts/run-app.sh          # builds and launches MossForge (models from ./models)
```

Generate → type a prompt, or switch to **Layout** and draw boxes on the canvas (drag to draw, drag to move,
corner to resize); give text boxes their literal text (new lines become line breaks) and object boxes a
caption. **Profile** sets model + Turbo + steps in one pick — *Draft — fastest* (SFT + akhaliq 2-step),
*Fast — 4 steps* (SFT + akhaliq 4-step; the default), *8 steps — lodestones* (SFT + lodestones `lora_latest`
at 0.7), *High quality — 15 passes* (stock SFT + a student LoRA, an optional download), *Full quality — 50 steps* (SFT, CFG 3), *Base — Turbo*, *Base — full*; profiles whose files are missing are
greyed out; **Save Current as Profile…** adds your own. **Model** picks a library DiT (tagged SFT or Base); **Turbo** lists only the distillation LoRAs marked
for that family (default: the first) — Off gives the full 50-step CFG sampling with shift, negative prompt and SLG.
The LoRA menu likewise offers only LoRAs marked for the model's family. **Remove stripes** (standard SFT models, not
merges) clears the faint vertical stripes SFT leaves in skies and walls; it needs the 2 MB Destripe download and is on
once that is installed. See [Choosing settings](settings-guide.md). Images are
saved with a JSON sidecar to `~/Pictures/MossForge` (Settings → Output) and listed in Gallery. Settings
also chooses the models folder, theme, LAN access, server port, memory (what stays loaded) and idle unload; Server starts the same HTTP
server as `moss-mlx serve`, sharing the app's GPU queue.

**Models** lists your diffusion models (`models/diffusion_models/`) and LoRAs (`models/lora/`, any subfolder),
grouped by folder. Click a folder to collapse or expand it; drag its header onto another folder to take that place
(or right-click → **Move Up** / **Move Down**, **Collapse All Folders**). The arrangement is remembered and is only the
list's: nothing moves on disk. The **search box** (⌘F, Esc clears) shows only matching files and their folders. It
looks in names, folders, families, Turbo steps, precision and notes; every word must match, `*` stands for any text
and `?` for one character (`turbo*sft`). The
inspector edits the selected file's properties — a DiT's family (*Base + SFT* for a blend of the two, which is offered LoRAs made for either); a LoRA's families (SFT / Base / both), whether
it's a Turbo LoRA and its recipe (steps, sampler, adapter files), default strength, slider range, source and notes — saved in a
`.mfmeta.json` sidecar beside it, and renames it, moves it to another subfolder (sidecar and adapters follow),
reveals it or moves it to the Trash. The toolbar has **Get Models…**, **Import…** and **Rescan**; **Import…** takes a DiT, a LoRA (moved by default, or copied), an all-in-one
checkpoint (its DiT is extracted; the baked VAE/text encoder are ignored) or a diffusers `transformer/` folder (its
shards are merged; split q/k/v load as-is). A DiT saved by Forge's checkpoint merger (every tensor under
`model.diffusion_model.`, nothing else in the file) is a plain DiT: drop it in `diffusion_models/` and pick it. The shared VAE, text encoder and tokenizer are set in **Settings →
Shared components** (default: the models folder's standard places).

**Tools** (Models → a DiT): **Convert** re-encodes it (fp32 · bf16 · fp16 · int8·convrot · fp8 E4M3/E5M2 ·
int4·convrot · nvfp4; quantized formats match the Comfy-Org layout — only the 168 block linears, each with
`weight_scale` + a `comfy_quant` blob). **Fuse LoRAs** folds LoRAs into it in fp32, then encodes; a Turbo LoRA
becomes *built in* (the new model's sidecar carries its steps/route, Generate runs it at CFG 1 with no LoRA, a
data-space Turbo's `-dataspace` file is copied beside it). Fusing into an already-quantized DiT is refused — fuse
into bf16/fp32, then pick a quantized output. Measured on lodestones' 8-step: int8·convrot keeps the Turbo best,
fp16 next, **bf16 loses it**. The Fuse tool's **Preset** menu: *Distribute* (SFT + akhaliq 4-step → int8·convrot — one 5.4 GB file on the
stock Euler sampler, the one to share; credit MOSS-Image and akhaliq, both Apache-2.0), *8 steps* (lodestones
`lora_latest` at 0.7 → int8·convrot, stock Euler too), *Archive* (fp32). **Merge** does weighted sum `(1−α)A + αB` or add-difference `A + α(B − C)`.
To combine several finetunes with ratios worked out for you, use the **Merge** page: [merging.md](merging.md).
**Extract LoRA** saves what a finetune or merge changed as a LoRA on its parent, so you can keep a few hundred MB
instead of a 10 GB file. Pick the DiT, then Tools → **Extract LoRA…**: the **Parent** is chosen for you (the
official Base or SFT file of the model's family; change it if the finetune came from something else), **Rank** is
the most each layer keeps (16–256), and **Cutoff** can lower it per layer — *Energy* keeps the smallest rank that
holds that fraction of the layer's change, *Threshold* drops singular values below that fraction of the largest.
Every Linear layer is factorised (truncated SVD); norm and bias changes are small, so they're stored whole. The LoRA
goes to `lora/extracted/` with a sidecar (the parent's family, default strength 1, notes naming source, parent and
rank); add it in Generate on the parent at strength 1. It needs ~6 GB of memory and takes ~15 s at rank 64. The
status line says how much of the difference the rank kept.

How close it gets depends on the finetune. A full finetune changes every weight a little in many directions, so a
LoRA keeps only part of it. Measured on DirtyMoss (a Base finetune) at 512², 8-step Turbo, seed 7: rank 64 (286 MB)
kept 38% of the difference and gave the same style and layout with different details (12.3 dB PSNR against
DirtyMoss; plain Base 8.8 dB); rank 256 (1.1 GB) 47%, 12.5 dB; rank 1024 (4.5 GB, CLI only) 72%, 14.1 dB. Compare a
few images before you delete the finetune.
CLI: `moss-mlx convert|fuse|merge|quant-selftest`, `moss-mlx extract-lora <dit> [--parent …] [--rank 64]
[--cutoff fixed|energy:0.9|threshold:0.02] [--precision bf16|fp16|fp32]`, `moss-mlx extract-selftest` (see
`moss-mlx` usage).

**Collections**: tag images into collections (right-click or the detail pane → Collections; add/remove, never a
toggle); the chips above the grid filter by collection. **Dataset** (above the grid) captions or exports the
visible images (all, or the active collection); the multi-select pane does the same for a selection. Batch
captioning runs the on-device captioner image after image (~15–20 s each; already-captioned images are skipped
unless *Re-caption* is on). **Export** writes `name.png` + `name.txt` (kohya / ai-toolkit), caption length of your
choice (else the prompt), optional trigger word, never overwriting. **Caption a Folder of Images…** writes
`name.txt` beside every image in any folder (training sets for Phase 7), passing an existing `.txt` as the
reference to correct.

**Splitters** behave the same on every screen (Generate form | preview, Gallery grid | detail, Gallery image |
details, Models list | inspector, and the grips under the prompt and the layout canvas): drag to resize, positions
are remembered, double-click a splitter to reset it.

**Layout** is the same on every screen: the screen's main action (Generate, Build, Train, Start) is the
prominent button at the bottom right and answers ⌘↩; buttons for the whole screen (Gallery, Models, Character
Studio) sit in the window toolbar; ⌘1…⌘8 switch screens and ⌘, opens Settings.

**Text boxes** follow one rule. Anything you write in sentences — the prompt, negative prompt, layout caption,
a box's caption and literal text, the character description, model notes, the Settings → Prompts instructions and
their test inputs — is a multi-line box: Return starts a new line, and the grip under it drags its height
(remembered; double-click resets). Boxes repeated in a list (Character Studio seed rows and results, Train test
prompts and slider prompts) grow with their text instead. Names, trigger words, numbers, URLs and file names are
one-line fields. The Help question box is a chat composer: Return sends, ⌥Return adds a line.

**Gallery** selects like Finder: click, ⌘-click to toggle, ⇧-click for a range, ⌘A (or the toolbar) for all.
⌘⌫, the toolbar trash, the detail pane's trash or the right-click menu move the selection — images and their JSON
sidecars — to the Trash after a confirmation. In Gallery, select an image for **Upscale…** (ESRGAN ×2/×3/×4 in seconds, or VOSR2) and **Caption** (on-device
Qwen3.5, long/medium/short; the image's prompt is passed as the reference to correct). Upscaled copies land in the
output folder with a sidecar recording their source; captions are stored in the image's JSON sidecar under `caption`.

![Layout → image in the app](../assets/app-layout-turbo-1024.png)

**Character Studio** (sidebar) builds a character-LoRA dataset in one run. Give the character a name (also the
gallery collection), a trigger word and a description of what never changes — eye and hair colour, skin, freckles,
build, age — and nothing that does (clothes, setting, pose, expression; a description that says "sitting at a café"
puts every image in that café). With a reference photo, **Describe from Photo** has Qwen3.5 read it (the face photo when
there are two) and write just those lasting traits (it leaves out hair length and style too, which can change; ~30 s). The prompt writer keeps the
description word for word in every prompt and invents the clothes and setting from the row. Each **seed
prompt** row is a framing — close-up, head & shoulders, waist up, knee up, full body, full-body action — plus a
scenario; every row is enhanced into *N* prompts (**Variations per row**, 1–8), each asking for a different camera
angle (front, three-quarter left/right, profile, low, high, candid, over the shoulder), then rendered with its own
32-bit seed. Close shots are 1:1, body and action shots 2:3, at the **Size** you pick (1–2 MP; full-body
faces are small, so more pixels keep them sharper). Model, Turbo, sampling and style LoRAs come from Generate.
**Write Prompts** lets you read and edit them first; **Build** (bottom right, ⌘↩) writes and renders in one go. The default 6 × 5 = 30
images is a pool: character LoRAs train best on about 20–25 varied images (15 at the least), so cull the ones that
look least alike — right-click → **Move to Trash** marks the row removed and it is never re-rendered — then
**Export Dataset…** (toolbar, beside **Open Gallery**) writes what's left as `name.png` + `name.txt` (`trigger, prompt`
with the description taken out — e.g. `amelia woman, close-up portrait, smiling by a window` — so the trigger word
learns the look instead of the words), ready for Train → LoRA type
*Character*.

**Reference photos** (Character Studio) keep the character looking like one person. There are two wells under the
description, both optional: a **Face photo** for the close-up, head & shoulders and waist-up shots, and a **Body photo**
for the knee-up, full-body and action shots, which need the build a close-up can't show. Each image uses one photo,
never a blend of the two; with only one set, every shot uses that one. Until an image is made its row says which photo
it will use, and its JSON sidecar records it afterwards (`character.reference`: `face` or `body`, and
`reference_photo`). The photo is restaged through an installed edit LoRA as "picture 1" — chinoll/Moss-Image-Edit (in Get Models) is
preferred because it restages; Edit-HQ mostly returns the photo itself. It can sit in any folder under `models/lora`,
and the page looks again when you open it or come back to the app. An edit LoRA marked SFT is also used with a Base
model (and the other way round); a note under the photos says when they differ.

**Strength** is that LoRA's weight. **Auto** (the default) uses 1.0, and 0.9 for action shots, where 1.0 can leave a
ghost of the photo's arms. Below about 0.9 the face and hair become someone else's. At 1.0 the angle, clothes and scene
still follow the row's prompt when the photo is plain; a busy photo brings its background, clothes and pose along. Moving
the slider sets one strength for every shot; the **Auto** button beside it goes back. The full 30-step model was no
better overall in tests, so the 4-step Turbo is fine for a dataset.

**Leave the Description empty with a good photo.** The prompts then say "the person in picture 1" and the photo sets the
look (that wording is left out of the training captions). A Description competes with the photo: hair grew longer and
ages shifted in tests. Fill one in when a strong feature fades — vivid blue hair came out nearly black in some shots
without it — and check it is right, since a wrong eye colour wins over the photo. Captions stay the row prompts; the edit
instruction is saved beside them as `edit_prompt`. Without a photo, only the description keeps the character consistent.

### Choosing reference photos for Character Studio

![Example reference pair: a head-and-shoulders photo and a head-to-toe photo of the same person on plain grey](../assets/character-reference-example.jpg)

*A generated example, not a real person: the same person, clothes, light and plain background in both.*

Take both photos in one session, with the same soft, even light, a plain light grey or white background and natural colours.

- **Face photo:** head and shoulders, filling most of the frame. Camera at eye level, a slight telephoto (about 85 mm),
  facing the camera, neutral expression, eyes sharp, hair off the face.
- **Body photo:** head to toe, with a little space above and below. Camera at chest height and well back (50–85 mm),
  standing straight, arms slightly away from the body, plain fitted clothes.
- **Avoid:** busy backgrounds, tables, chairs and other people; sunglasses and hats; logos; hard shadows; wide-angle
  close-ups; strong filters. Whatever is in the photo can turn up in the dataset: a café portrait put its table, glass and
  jacket into almost every close shot, and a street behind a body photo replaced the beach the row asked for.
- **Any shape will do.** Each image uses a copy of the photo cropped around the face to that shot's shape (square or 2:3);
  a photo of another shape made faces longer or wider. Leave some space around the head so there is room to crop. Your
  photo isn't changed.
- **Model and steps come from Generate.** Output names the model, Turbo, steps and LoRAs in use. Waist-up and wider shots
  use at least 6 Turbo steps, because 4 often gave a standing figure a third leg; a step count you set on Generate is kept.
- **In the rows, name clothes and a place** ("running clothes, on a windy beach"). Rows that don't tend to repeat the
  photo's outfit and pose, and action shots can then show extra arms: check hands before you export.
- **Only have a busy photo?** Crop it to the head and shoulders first. That removed the café, and the background no
  longer mattered much.
- **Only have one photo?** Use a face photo for a dataset of close shots, or a head-to-toe one if the build matters.

**Image menu**: right-click the Generate result (or a Character Studio image) for the same single-image menu —
Share, Save a Copy, Copy, Edit in Layout, Use as Edit Reference, **Upscale…**, Caption, Show in Gallery, Reveal in
Finder and **Move to Trash**.

**Share / save**: right-click the Generate result or a Gallery image → **Share…**, **Save a Copy…**, **Copy Image**
(see [help-and-feedback.md](help-and-feedback.md)). **Help** (sidebar) → **Ask** answers questions from this
documentation on device; **Feedback** (once enabled in Settings → Diagnostics & feedback) helps write a private,
redacted problem report.

## Upscaling

VOSR2 (generative) or an ESRGAN/SPAN model: `moss-mlx upscale in.png --scale 2`. See [upscaling.md](upscaling.md).

## Captioning

On-device recaptioning with Qwen3.5-9B's vision tower: `moss-mlx caption image.png`. See [captioning.md](captioning.md).

## Resident server + MCP

```sh
cd MossForgeMLX && swift run -c release moss-mlx serve --models ../models    # http://127.0.0.1:7860
curl -s -X POST http://127.0.0.1:7860/v1/moss/generate -d '{"prompt":"a red fox in snow","variant":"turbo"}' -o fox.png
```

Routes: `GET /health`, `/v1/status`, `/v1/models`, `/v1/moss/options`, `/v1/moss/loras`;
`POST /v1/images/generations` (OpenAI shape, `b64_json`), `/v1/moss/generate` (raw PNG), `/v1/moss/jobs`
(→ `202 {"id"}`; poll `GET /v1/moss/jobs/{id}`, fetch `…/image`), `/v1/moss/enhance`,
`/v1/moss/upscale` (raw PNG) and `/v1/moss/upscale/jobs` (see [upscaling](upscaling.md)), `/v1/moss/caption`
(see [captioning](captioning.md)), `/v1/moss/edit` and `/v1/moss/edit/jobs` (an edit-LoRA edit of a base64 image or
an earlier job's; see [editing](editing.md)). Body: `prompt` **or**
`layout` (JSON object), `variant` (sft | turbo | base), `size`/`width`/`height`, `n`, `steps`,
`guidance_scale`, `shift`, `seed`, `slg` (`official` | `off` | object), `loras` (`path`, `strength`,
`blocks`), `remove_stripes`, `profile` (both below). One job at a time; models unload after `--idle-unload` minutes;
`--residency auto|keepLoaded|saveMemory` is Settings → Memory (default `auto`).
`--merge-turbo` (also on `generate`) is Settings → Speed: the Turbo LoRA is merged into the model as it loads.

**Remove stripes and High quality.** Both are off unless a request asks for them, so scripts written for earlier versions
get the same images as before (in the app, Remove stripes is on by default once it's downloaded).

```sh
curl -s -X POST http://127.0.0.1:7860/v1/moss/generate -d '{"prompt":"a lighthouse at dusk","variant":"turbo","remove_stripes":true}' -o a.png
curl -s -X POST http://127.0.0.1:7860/v1/moss/generate -d '{"prompt":"a lighthouse at dusk","profile":"high"}' -o b.png
```

- `"remove_stripes": true` works with `sft`, `turbo` and `"profile": "high"`.
- `"profile": "high"` is the 15-pass recipe. It always runs on SFT with its own steps, so leave out `variant` (or send
  `sft`), `steps`, `guidance_scale`, `shift` and `slg`.
- Both need the standard SFT model and their own download in Get Models, and neither works for edits. A request that
  can't run gets a `400` that says why.
- `GET /v1/moss/options` → `generate` shows what this Mac has: `remove_stripes.available` and `profiles[].available`, with
  `unavailable_reason` when it's `false`.

**Who can use it.** Only this Mac, unless you start it with `--lan` (in the app: Settings → General → Network & server →
Allow network access). Other devices then need the **access token**, sent as `Authorization: Bearer <token>`; in
OpenAI-style apps, paste it as the API key. The app shows it on the Server page, with **Copy Token** and **New Token**
(which locks out devices using the old one). `moss-mlx serve --lan` takes `--token` or the `MOSSFORGE_TOKEN` environment
variable, and otherwise prints a new token at each start. This Mac never needs it, but websites open in a browser here
are refused.

In the app, the **Server** page starts and stops the same server. Its **Request log** scrolls (the last 500 entries,
newest at the bottom, followed as requests arrive); **Clear** empties it.
MCP clients: see `mcp/README.md`.

## CLI

```sh
swift run mossforge capabilities
swift run mossforge schedule --steps 50 --shift 5    # official σ grid; --paper for the paper's
swift run mossforge generate -p "a red fox in snow" --variant sft --size 1024x1024 -o fox.png
```

## Training a LoRA

**Train** (sidebar) or `moss-mlx train`: LoRAs from a folder of captioned images, image-free **sliders**, and
experimental **edit** LoRAs from before/after pairs — with test images at every checkpoint, LoRA or LoKr adapters,
caption dropout and gradient checkpointing. Everything is in [training.md](training.md).

## Editing

**Edit in Layout** (right-click an image → Edit in Layout…) restores an image's settings and redraws only the boxes
you change; edit LoRAs take reference images. See [editing.md](editing.md).
