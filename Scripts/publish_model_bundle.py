#!/usr/bin/env python3
"""Publish MossForge's model bundle: stage `models/` files listed in Scripts/model-bundle.tsv (group<TAB>path) as
APFS clones, write mossforge-manifest.json (sizes, SHA-256, groups) + README.md, and upload to a Hugging Face model
repo — what Models → Get Models… downloads (Settings → Folders → Model bundle). Needs `huggingface_hub` and a token.

  python3 -I Scripts/publish_model_bundle.py --repo <owner>/MossForge [--models models] [--stage /tmp/bundle] [--dry-run] [--prune]

--prune deletes repo files no longer listed (after the upload, in one commit; --dry-run just lists them). Use a fresh
--stage folder: everything in it is uploaded.

A listed file missing from --models is fine when the live bundle already has it: its manifest entry (size, SHA-256)
is reused and it isn't uploaded again, so a Mac without, say, the fused Essentials DiT can still publish a new group.
A listed file missing locally *and* from the live manifest stops the run before anything is uploaded.
"""
import argparse, os, shutil, subprocess, sys

def live_manifest(repo):
    """path → file entry of the bundle on the Hub ({} for a new repo)."""
    import json
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError, RepositoryNotFoundError
    try:
        return {f["path"]: f for f in json.load(open(hf_hub_download(repo, "mossforge-manifest.json")))["files"]}
    except (EntryNotFoundError, RepositoryNotFoundError):
        return {}

def stage(models, listing, out, live):
    os.makedirs(out, exist_ok=True)
    missing = []
    for line in open(listing):
        if not line.strip(): continue
        _, p = line.rstrip("\n").split("\t")
        if not os.path.exists(os.path.join(models, p)):
            if p in live: print("on the Hub, not here — reusing its entry:", p, flush=True)
            else: missing.append(p)
            continue
        dst = os.path.join(out, p)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst):
            subprocess.run(["cp", "-c", os.path.join(models, p), dst], check=True)  # APFS clone: no extra disk
    if missing:
        sys.exit("not in --models and not in the live bundle:\n  " + "\n  ".join(missing))

def write_manifest(root, listing, live):
    import json, hashlib
    groups = {
     "essentials": ("Essentials", "Text encoder, tokenizer, VAE and the 4-step Turbo SFT model (akhaliq, built in) — generate straight away.", True),
     "destripe": ("Remove stripes (Destripe)", "Tiny LoRA behind Generate's Remove stripes switch: clears the faint vertical stripes SFT leaves in skies, walls and backdrops. No extra time. For the standard models here, not merges.", False),
     "high-quality": ("High quality profile (15 passes)", "Student LoRA for Generate's High quality profile: close to the 50-step picture in about a fifth of the time. Also needs MOSS-Image SFT (bf16). Can't edit images.", False),
     "sft": ("MOSS-Image SFT (bf16)", "The full-quality 50-step model; also what the Turbo LoRAs and edit LoRAs run on.", False),
     "base": ("MOSS-Image Base (bf16)", "The pre-SFT model: more varied, better for training and some LoRAs.", False),
     "turbo-4step": ("Turbo LoRA for SFT (akhaliq, 4-step)", "MossForge's Turbo: stock Euler, 4 steps, CFG 1 — for the bf16 SFT model and finetunes.", False),
     "turbo-2step": ("Draft profile (akhaliq, 2-step, experimental)", "Turbo LoRA for Generate's Draft profile: the fastest option, with softer detail. Also needs MOSS-Image SFT (bf16) and MossForge 0.2.29 or later.", False),
     "turbo-8step": ("8-step LoRA for SFT (lodestones lora_latest)", "The 8-step alternative at strength 0.7, stock Euler.", False),
     "turbo-base": ("Turbo LoRA for Base (lodestones, 8-step)", "Data-space DMD adapter bundle for the Base model.", False),
     "find-region": ("Find region (Edit)", "caption_grounding_2B finds what you name, WeVisOne-VL-4B outlines it — Edit's Find fills the mask.", False),
     "control": ("Control LoRAs (ControlNet-style)", "thedeoxen's canny / depth / pose / lineart / scribble / normal LoRAs for SFT, plus the depth, lineart and HED models that make their maps.", False),
    }
    files = []
    for line in open(listing):
        if not line.strip(): continue
        g, p = line.rstrip("\n").split("\t")
        if not os.path.exists(os.path.join(root, p)):  # reused from the live bundle (stage() checked)
            files.append({**live[p], "group": g})
            continue
        h = hashlib.sha256()
        with open(os.path.join(root, p), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 24), b""): h.update(chunk)
        files.append({"path": p, "group": g, "size": os.path.getsize(os.path.join(root, p)), "sha256": h.hexdigest()})
        print("hashed", p, flush=True)
    manifest = {"format": "mossforge-models", "version": 1,
      "groups": [{"id": k, "title": v[0], "summary": v[1], "default": v[2],
                  "size": sum(f["size"] for f in files if f["group"] == k)} for k, v in groups.items()],
      "files": files}
    json.dump(manifest, open(os.path.join(root, "mossforge-manifest.json"), "w"), indent=2)
    gb = lambda n: f"{n/1e9:.1f} GB" if n >= 5e7 else f"{n/1e6:.0f} MB"
    rows = "\n".join(f"| `{g['id']}` | {g['title']} | {gb(g['size'])} | {'yes' if g['default'] else 'optional'} |" for g in manifest["groups"])
    readme = f"""---
license: apache-2.0
tags:
- moss-image
- mossforge
- mlx
base_model:
- OpenMOSS-Team/MOSS-Image-SFT
- OpenMOSS-Team/MOSS-Image-Base
---

# MossForge model bundle

Everything [MossForge](https://github.com/FiditeNemini/MossForge) (a native macOS studio for
[MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT)) needs, laid out exactly as its
`models/` folder. MossForge's first-run setup reads `mossforge-manifest.json`, downloads the groups
you pick into place and checks every file's SHA-256. You can add more weights and LoRAs to `models/`
later, and MossForge picks them up.

## Which optional downloads do I need?

None, to start: Essentials makes images in 4 steps. Add these if you want them.

- **Remove stripes (Destripe), 2 MB.** MOSS-Image SFT leaves faint vertical stripes in smooth areas such as skies,
  walls and studio backdrops. They are easiest to see when an image is brightened or colour-graded. With this LoRA
  installed, *Generate → Remove stripes* is on by default for the standard SFT models. In our tests (six smooth scenes
  with the 4-step Turbo, one seed each) the stripes were 36–93% weaker, five of the six by at least 67%, with no
  visible change to the picture and no extra time. MossForge doesn't apply it to merged models, which may already have a
  similar fix built in.
- **High quality profile (15 passes), 0.6 GB, plus MOSS-Image SFT (bf16).** A middle choice between the 4-step Turbo and
  the full 50 steps. A student LoRA lays out the picture, then the full model finishes it. In our tests (four prompts,
  one seed) it followed the 50-step picture closely and avoided the repeated textures the Turbo can make. A 1024×1024
  image took about 40 s including loading on an M2 Ultra, against 16 s for the Turbo; 50 steps take over 3 minutes. It
  is for the standard SFT model: we saw no clear gain on a merge, and it can't edit images.
- **Draft profile (2 steps, experimental), 1.2 GB, plus MOSS-Image SFT (bf16).** The fastest option, for trying out
  prompts: a 1024×1024 image took about 11 s including loading on an M2 Ultra, against 16 s for the 4-step Turbo. Detail
  is softer. In our tests (one shopfront prompt, three seeds) all the lettering was readable. akhaliq
  released this LoRA as an experiment for a different schedule; MossForge runs it with the Simple scheduler and shift 10,
  which suits it better. Only tested at 1024×1024.

Remove stripes and High quality need MossForge 0.2.28 or later. **Draft needs 0.2.29 or later:** older versions run it with
the wrong settings, and the picture smears.

## Using the 2-step LoRA in other apps

`lora/akhaliq/akhaliq-2step-sft.safetensors` is an ordinary LoRA in the ComfyUI key layout, so apps that load MOSS-Image LoRAs
should be able to use it. We have only run it in MossForge. MossForge reads its settings from the `.mfmeta.json` file beside
it; other apps ignore that file, so set these yourself:

| Setting | Value |
|---|---|
| Model | MOSS-Image SFT |
| Steps | 2 |
| Sampler | Euler |
| Scheduler | Simple |
| Shift | 10 |
| CFG | 1 |
| LoRA strength | 1.0 |

Shift matters most. MOSS-Image normally uses 5, and at 2 steps that garbles small text. In ComfyUI, shift is usually set with
a separate model sampling node.

This is a mirror of third-party weights, not new models. Every file keeps its original licence (Apache-2.0, except the lineart model: MIT).

| Group | Contents | Size | Default |
|---|---|---|---|
{rows}

## Layout

```
models/
├── diffusion_models/   DiTs (+ .mfmeta.json sidecars)
├── text_encoders/      qwen3.5_9b_int8_convrot.safetensors, qwen3.5-9b-tokenizer/
├── vae/                flux2-vae.safetensors
├── lora/<author>/      LoRAs with their supporting files and sidecars
├── grounding/          caption_grounding_2B/ (Find region: boxes)
├── segmentation/       WeVisOne-VL-4B/ (Find region: outlines)
└── controlnet/         control-map extractors (depth Core ML, lineart, HED)
```

## Provenance and licences

| File(s) | Source | Licence |
|---|---|---|
| `diffusion_models/moss_image_{{sft,base}}_bf16` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) repack of [OpenMOSS-Team/MOSS-Image](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | Apache-2.0 |
| `text_encoders/qwen3.5_9b_int8_convrot` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image) (Qwen3.5-9B, int8 ConvRot) | Apache-2.0 |
| `text_encoders/qwen3.5-9b-tokenizer/` | [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | Apache-2.0 (`LICENSE` included) |
| `vae/flux2-vae` | FLUX.2 VAE (`ae.safetensors`) | Apache-2.0 |
| `lora/lodestones/lodestones-8step-sft-latest` | [lodestones/MOSS-Image-SFT-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-SFT-8-steps-dmd) `lora_latest.safetensors` | Apache-2.0 |
| `lora/lodestones/lodestones-8step-base*` | [lodestones/MOSS-Image-Base-8-steps-dmd](https://huggingface.co/lodestones/MOSS-Image-Base-8-steps-dmd) | Apache-2.0 |
| `lora/nynxz/nynxz-destripe-sft` | [nynxz/MOSS-Image](https://huggingface.co/nynxz/MOSS-Image) `loras/moss_sft_destripe_top64_bf16.safetensors`, unchanged weights | Apache-2.0 |
| `lora/visualinference/visualinference-student-sft` | [VisualInference/MOSS-Image-SFT-Turbo-MLX](https://huggingface.co/VisualInference/MOSS-Image-SFT-Turbo-MLX) `turbo_student.safetensors`, unchanged weights | Apache-2.0 |
| `lora/akhaliq/akhaliq-4step-sft` | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) v2.0 | Apache-2.0 |
| `lora/akhaliq/akhaliq-2step-sft` | [akhaliq/MOSS-Image-SFT-4-steps](https://huggingface.co/akhaliq/MOSS-Image-SFT-4-steps) `lora_2step.safetensors`, unchanged weights | Apache-2.0 |
| `diffusion_models/moss_image_sft_akhaliq-4step-sft_int8_convrot*` | Made by MossForge: the akhaliq 4-step LoRA (v2.0) fused into SFT bf16 in fp32, then int8 ConvRot; runs on stock Euler, 4 steps, CFG 1 | Apache-2.0 |
| `grounding/caption_grounding_2B/` | [ostris/caption_grounding_2B](https://huggingface.co/ostris/caption_grounding_2B) (Qwen3.5-2B fine-tune; model card included) | Apache-2.0 |
| `segmentation/WeVisOne-VL-4B/` | [tencent/WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B); `mask_decoder.safetensors` is its `mask_decoder.pt` converted, unchanged weights | Apache-2.0 (`LICENSE` included) |
| `lora/controlnet/moss_image_sft_*_control_lora` | thedeoxen's [MOSS-Image Control](https://huggingface.co/collections/thedeoxen/moss-image-control-6af2cf72de45d025aae24f88) LoRAs (canny, depth, pose, lineart, scribble, normal) | Apache-2.0 |
| `controlnet/DepthAnythingV2SmallF16.mlpackage/` | [apple/coreml-depth-anything-v2-small](https://huggingface.co/apple/coreml-depth-anything-v2-small) | Apache-2.0 |
| `controlnet/hed.safetensors` | `ControlNetHED.pth` (ControlNetHED_Apache2) from [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators), converted, unchanged weights | Apache-2.0 |
| `controlnet/lineart_coarse.safetensors` | `sk_model2.pth` ([informative-drawings](https://github.com/carolineec/informative-drawings)) from [lllyasviel/Annotators](https://huggingface.co/lllyasviel/Annotators), converted, unchanged weights | MIT |

MOSS-Image is by the OpenMOSS Team. This bundle is unofficial and not affiliated with or endorsed by OpenMOSS.
"""
    open(os.path.join(root, "README.md"), "w").write(readme)
    print("manifest + README written", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--repo", required=True)
    a.add_argument("--models", default="models")
    a.add_argument("--list", default=os.path.join(os.path.dirname(__file__), "model-bundle.tsv"))
    a.add_argument("--stage", default="/tmp/mossforge-bundle")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--prune", action="store_true", help="delete repo files that are no longer listed")
    args = a.parse_args()
    live = live_manifest(args.repo)
    stage(args.models, args.list, args.stage, live)
    write_manifest(args.stage, args.list, live)
    from huggingface_hub import HfApi
    api = HfApi()
    keep = {l.rstrip("\n").split("\t")[1] for l in open(args.list) if l.strip()} | {"README.md", "mossforge-manifest.json", ".gitattributes"}
    stale = []
    if args.prune and api.repo_exists(args.repo):
        stale = sorted(f for f in api.list_repo_files(args.repo) if f not in keep)
        for f in stale: print("stale:", f)
    if args.dry_run: sys.exit(0)
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_large_folder(repo_id=args.repo, folder_path=args.stage, repo_type="model", num_workers=4)
    if stale:
        api.delete_files(args.repo, delete_patterns=stale, commit_message="Remove files no longer in the bundle")
        print("removed", len(stale), "stale file(s)")
    print("published", args.repo)
