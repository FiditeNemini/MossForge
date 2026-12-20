# Training LoRAs

The **Train** screen (or `moss-mlx train`) trains an adapter on a MOSS DiT, on device. Three modes sit at the
top: **From images** (a style, subject or concept from your pictures), **Slider** (a concept you can dial up and
down, no images needed) and **Edit (experimental)** (teach the model an image edit from before/after pairs).
Results are saved to `models/lora/trained/<name>.safetensors` with a sidecar, and appear in Generate's LoRA menu.

## From images

Choose a folder of images, each with an optional `name.txt` caption (**Caption N missing…** writes them on device
first — images without one train on their file name). Pick the DiT (**Base** by default, as MOSS recommends; LoRAs
trained on SFT only suit SFT), a name and an optional **trigger word** (prefixed to every caption as
`trigger, caption`; use it in prompts to call the LoRA up).

**LoRA type** (From images): *Character* (one person, consistent from close-up to full body — the default: the
measured fast recipe, 512², attention + FFN at rank 32, learning rate 3e-4, ~25 steps per image within 250–600),
*Concept* (an object, outfit, pose or action — 512², attention only at rank 16, 4e-4, ~10 steps per image within
150–400), *Style* (a look applied to any subject — 512², attention + FFN at rank 32, 3e-4, ~15 steps per image within
250–600) or *Custom* (set everything by hand). A
type fills rank, layers, learning rate, resolution, steps scaled to the dataset (clamped to a band, rounded to 50;
re-scaled when you pick a new folder unless you've changed the steps) and about four checkpoints, shows the dataset size
it suits and a **captioning tip** — the part most often got wrong. Change anything and it says *Modified* with a
**Reset**. All three types are measured on MOSS-Image (below).

**Preset** picks a built-in recipe or one of your preset files. Built in: *Fast character (512²)* — the default — *Fast concept (512²)* and *Fast style (512²)*; each also sets its LoRA type.
**Train: Attention** learns composition and subject; **Attention + FFN** also learns texture and detail (concepts,
typography) at a larger file. Checkpoints every N steps go to `<name>-checkpoints/`; **Stop & save** keeps what's
trained so far. **Try in Generate** picks a Turbo profile for the LoRA's family and adds the LoRA. The loss chart is
noisy by design (each step draws a random noise level) — watch the average line.

## Preset files

The **Preset** menu also keeps training recipes as small JSON files in `<models>/presets/training/`, so
settings can be shared and new tested settings arrive without a new MossForge build. Choose one to fill the page;
**Save Current Settings as Preset…** writes the page's settings; **Import Preset…** checks a `.json` someone sent you
and copies it into the folder (one file is applied at once); **Show Presets Folder** opens it in Finder. A preset
holds settings only — never captions, prompts or file paths.

```json
{
  "format": "mossforge.training-preset", "version": 1,
  "name": "Fast character", "summary": "768², higher learning rate",
  "resolution": 768, "rank": 32, "learningRate": 0.0002, "targets": "attentionAndFFN", "factorization": "lora",
  "stepsPerImage": 35, "minSteps": 300, "maxSteps": 800, "checkpoints": 4,
  "gradientCheckpointing": false, "captionDropout": 0, "testSteps": 20, "testResolution": 512
}
```

`format`, `name`, `resolution`, `rank`, `learningRate` and either `steps` (fixed) or `stepsPerImage` (scaled to the
dataset, clamped to `minSteps…maxSteps`, rounded to 50) are required; anything else left out keeps the page's
value. `targets` is `attention` or `attentionAndFFN`; `checkpoints` is about how many saves (0 = only at the end).
A file that isn't valid is skipped and named under the Preset row.

## Test images at every checkpoint

Under **Test images**, give up to three prompts — or press **Suggest from Captions** and Qwen3.5 reads your
captions and writes three: one close to the training images, one in a new scene, one harder test. They are
rendered **before training**, at **every save** and at the **end**, with the **same seed** each time, so each row
in the bottom half of the progress pane differs only by what the LoRA has learned (drag the splitter between the loss chart
and the images to resize them). Click an image to inspect it: **Fit**, **100%**, **200%** or **400%** (actual pixels,
scrollable), its pixel size, **Show in Finder**, and the same prompt at every checkpoint along the bottom; right-click a
thumbnail to share or save. Dataset test images render **the way you'll use the LoRA** — the SFT model + the Turbo
(akhaliq 4-step, CFG 1) with the adapters as trained so far — at 512² (about 4 s per image on an M2 Ultra; the SFT
model is loaded for each set and dropped again, so training memory doesn't grow). Without the Turbo installed they fall
back to the training model at 20 steps, CFG 3, which exaggerates a LoRA: colours look burned well before the LoRA
itself is. Slider and edit test images stay on the training model (the panel shows an estimate). The trigger word is added automatically. Images are saved in
`<name>-checkpoints/samples/`. Watch for the point where the subject is learned but the prompt still works —
later steps can start copying the training images (overfitting).

## Adapter type: LoRA or LoKr

**LoRA** (low-rank, tune with *Rank*) is the classic choice. **LoKr** (LyCORIS Kronecker, `ΔW = w1 ⊗ w2`) is often
more expressive per parameter; *Kronecker factor* sizes the split (*Auto* = balanced, 4/8/16 = smaller first
factor). Both load in Generate, the server and Models → Tools → Fuse, and LoKr files from other LyCORIS trainers
load too when they use MOSS's module names and full factors (`lokr_w1` / `lokr_w2`; the decomposed
`lokr_w1_a/b` form isn't supported yet).

## Caption dropout

The share of steps that train with an **empty caption** (0–30%, default off). 5–10% helps a LoRA keep working
with prompts that don't look like its captions, and makes a style LoRA apply more evenly. Leave it off for
subject LoRAs that should only appear with their trigger word.

## Save memory (gradient checkpointing)

On by default. Each DiT block is recomputed in the backward pass instead of keeping its activations: results are
identical and peak memory roughly halves, at about a quarter more time per step. Measured on an M2 Ultra (192 GB),
12 images, attention + FFN, rank 32:

| Resolution | Save memory on | Save memory off |
|---|---|---|
| 1024² | 11.0 s/step, 51 GB peak | 8.3 s/step, 100 GB peak |
| 768² | 5.0 s/step, 33 GB peak | 4.3 s/step, 53 GB peak |
| 512² | — | 1.75 s/step, 28 GB peak |

Turn it off when the peak fits comfortably in your Mac's memory (128 GB or more at 1024²). Resolution matters far
more than anything else: a step at 768² costs under half of one at 1024².

### Faster characters: train small, learn fast

Measured 2026-12-20 on a 12-image character dataset (M2 Ultra, rank 32, attention + FFN, same seed): at
**512² with learning rate 4e-4**, the character was learned by **step 300 in ~9 minutes** and still followed new
prompts, and LoRAs from that run render sharp, faithful faces at 1024². At 768² with 2e-4 likeness arrived only at
step 300 (21 min) and went soft by 400; the Character type's 1024² / 1e-4 had no likeness after 160 steps (29 min).
For characters, try 512² with a higher learning rate (~25 steps per image) before a long 1024² run, and watch the
test images: past the best checkpoint, colours start to over-saturate. These settings are the built-in *Fast character
(512²)* preset and the Character type's defaults; on a Mac with 64 GB or more the preset also turns **Save memory**
off (~20% faster, ~28 GB peak).

A 2026-12-21 comparison (same set, 300 steps, ~9–10 min each) settled the rate at **3e-4**: the likeness arrives by
step 100 and stays clean to 300, where 4e-4's loss crept up. 2e-4 got there only by step 200; rank 16 and LoKr (8e-4)
were slower still and no better.

### Concepts and styles

Measured 2026-12-21 at 512² on two 20-image sets — a glowing crystal (object) and a grainy, flash-lit black-and-white
street-photo look (style) — with test prompts far from the dataset (a knight holding the crystal; a lighthouse in the
style):

- **Concept**: attention only at rank 16 and 4e-4 learned the object by step 100 and placed it in new scenes as well as
  attention + FFN at rank 32. Past ~200 steps it starts to tint the whole picture, so the preset aims for ~10 steps per
  image. Caption the object only with its trigger word; describe everything else.
- **Style**: rank 32, attention + FFN, at 3e-4 carried the look to unseen subjects by step 100 and held it to 300; 4e-4
  overcooked into murky, underexposed images by 300. Caption the scenes plainly and leave the style words out, so the
  look attaches to the trigger. A style the base model has no name for is learned this way from images that show it.

## Memory while training

MossForge caps MLX's buffer cache at 4 GB during a run. Before 0.2.18 it didn't: each 1024² step left ~43 GB of
freed buffers in the cache, memory grew by that much every step, and on long runs macOS closed MossForge without a
message once memory ran out. If a run is cut off like that, the Train page says so the next time you open
MossForge.

## Training logs

**Settings → Diagnostics & feedback → Write training logs** (off by default) writes one plain-text log per run to
`<name>-checkpoints/logs/<name>-<date>-<time>.log`: the app and Mac, the run's settings, each phase, every step's
loss, noise level, time, aspect bucket and memory (MLX active / cache / peak and the app's footprint — what macOS
counts), each checkpoint and any error. Captions and test prompts are never written. Each line is saved to disk as
it is written, so if MossForge is closed mid-run the last line shows how far it got and what memory looked like. A
failed run's message on the Train page ends with the log's path. On the command line: `moss-mlx train --log`.

## Sliders

A Concept Slider learns a *direction* — young ↔ old, summer ↔ winter, photo ↔ painting — that you apply at any
weight, negative or positive. No images are needed: each step renders its own latent with the frozen model.

1. Describe it ("a young to old slider") and press **Suggest**: Qwen3.5 drafts the name, **Target** (the neutral
   subject, e.g. "a portrait of a person"), **Positive (+)** and **Negative (−)** descriptors. For "X to Y", X is −
   and Y is +. Review them — write descriptors only; the target is added for you.
2. **Preserve** (optional): attributes the slider must not drag along, e.g. `male, female` for an age slider.
3. **Range** is the weight span it is trained for (must contain 0, default −1…1). Sliders usually need a little
   more push on the + side, so the saved recommended range doubles the positive end (−1…2).
4. **Strength η** (default 1) is how far the far end goes. η 1 keeps the rest of the image steady; raise it only if
   +2 is still too subtle. **Latent steps** (default 10) is the schedule each training latent is drawn from.

Defaults: 300 steps at learning rate 1e-4, attention only. Test images for a slider are one prompt (or the target)
at the range's −end, 0 and +end, so you watch the direction appear. In Generate, add the slider like any LoRA and
set its strength anywhere in the range.

## Edit training (experimental)

Teaches the model an **instruction edit** from before/after pairs, using the community method (as in Ostris's AI
Toolkit and early MOSS edit LoRAs): the source image is fed to the DiT as clean **reference tokens** on the RoPE
axis MOSS leaves unused, and the LoRA learns to produce the edited target.

Folder layout (AI Toolkit's): the **edited targets** with `name.txt` **instructions** ("make the sky purple") in the
folder, and the **sources** with the same file names in a `control/` subfolder. Targets without a matching source
are skipped (the panel says how many). Test images use the first pair's source as the reference.

To use the result: in Generate, add the edit LoRA, then **Add…** a reference image (or right-click any image →
**Use as Edit Reference**) and write the instruction as the prompt. Up to three references.

Honest expectations: this is experimental. Even untrained, reference tokens make the model follow the source's
composition closely; learning a specific edit reliably needs **hundreds to thousands of pairs** (the public proof of
concept used 3,000 MagicBrush pairs and got some edits working). For changing part of an image you made in
MossForge, **Edit in Layout** (see editing.md) works today without any training.

## How it trains

The technical report's recipe where it applies to LoRAs: frozen Qwen3.5 encoder (captions encoded once), cached VAE
latents per aspect bucket, `z = (1−σ)x₀ + σε` with σ from the final-stage distribution (truncated logit-normal
μ −1.09, s 0.95, cutoff 0.95 + 1% uniform), target velocity `ε − x₀`, per-token MSE, AdamW (0.9, 0.95, wd 0.01),
gradient clip 1.0, 50-step warmup, adapters on the fused `proj.qkv / proj.o` (+ `ffn_up_gate / ffn_down`) with
α = rank. Measured: 512² ≈ 1.5 s/step on an M2 Ultra.

## Command line

```sh
swift run -c release moss-mlx train ~/datasets/foxes --rank 8 --steps 200 --res 512 --trigger mossfox \
  --sample "mossfox in a forest" --sample "mossfox as a watercolour"          # test images at checkpoints
moss-mlx train ~/datasets/foxes --lokr --lokr-factor 8 --caption-dropout 0.05  # LoKr + caption dropout
moss-mlx train --positive "old, grey hair" --negative "young, smooth skin" \
  --target "a portrait of a person" --preserve "male, female" --steps 300 --out ../models/lora/trained/age.safetensors
moss-mlx train ~/datasets/edits --edit-pairs --steps 1000                         # edit pairs (targets + control/)
moss-mlx generate --prompt "make the sky purple" --reference before.png --lora edit.safetensors@1
```

`--no-checkpointing` turns gradient checkpointing off; `--log` writes the training log; the command prints the
training loop's peak memory. `MOSSFORGE_TRAIN_CACHE_GB` changes the cache cap (default 4).
