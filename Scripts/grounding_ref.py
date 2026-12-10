#!/usr/bin/env python3
# Torch reference for MossForge's caption grounding: ostris/caption_grounding_2B (a Qwen3.5-2B fine-tune,
# Apache-2.0) = the same Qwen3.5 VLM as the 9B encoder at smaller sizes, so this reuses caption_ref.py's vision
# tower / M-RoPE / multimodal decode and encoder_ref.py's text stack with the 2B geometry from config.json
# (text: hidden 2048, 24 layers, 8 heads / 2 KV × 256, DeltaNet 16 K and 16 V heads × 128, tied embeddings;
# vision: depth 24, hidden 1024, 16 heads × 64, MLP 4096, merger → 2048). Pure torch + safetensors + tokenizers
# + PIL; no transformers import. Prompt per the model card / chat_template.jinja: the image, then the
# numbered caption, no system prompt, `<think>\n\n</think>\n\n` (thinking off). Greedy until <|im_end|>.
#
#   python3 -I Scripts/grounding_ref.py models/grounding/caption_grounding_2B <image.png> \
#       "two tiny egyptian maus stalking prey at a Thanksgiving dinner table, bokeh" \
#       MossForgeMLX/Fixtures/grounding [max_steps=96] [max_pixels=1048576]
# then: cd MossForgeMLX && swift run -c release moss-mlx grounding-parity ../models Fixtures/grounding
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

import caption_ref as C  # noqa: E402
import encoder_ref as E  # noqa: E402

REPO = C.REPO


def configure(cfg):
    t, v = cfg["text_config"], cfg["vision_config"]
    E.HIDDEN, E.LAYERS, E.EPS = t["hidden_size"], t["num_hidden_layers"], t["rms_norm_eps"]
    E.HEADS, E.KV, E.HD = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    E.ROT = int(t["head_dim"] * t["rope_parameters"]["partial_rotary_factor"])
    E.THETA = float(t["rope_parameters"]["rope_theta"])
    E.KH, E.VH = t["linear_num_key_heads"], t["linear_num_value_heads"]
    E.KD, E.VD, E.CONV = t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_conv_kernel_dim"]
    E.FULL = {i for i, kind in enumerate(t["layer_types"]) if kind == "full_attention"}
    C.VH, C.VHEADS, C.VDEPTH = v["hidden_size"], v["num_heads"], v["depth"]
    C.VHD = C.VH // C.VHEADS
    assert v["patch_size"] == C.PATCH and v["spatial_merge_size"] == C.MERGE and v["num_position_embeddings"] == C.GRID_SIDE**2


def numbered(caption):
    return " ".join(f"{i}:{w}" for i, w in enumerate(caption.split()))


def main():
    MODEL, IMG, CAPTION, OUT = sys.argv[1:5]
    max_steps = int(sys.argv[5]) if len(sys.argv) > 5 else 96
    max_pixels = int(sys.argv[6]) if len(sys.argv) > 6 else 1024 * 1024
    with open(os.path.join(MODEL, "config.json"), encoding="utf-8") as fh:
        configure(json.load(fh))
    E.load(os.path.join(MODEL, "ostris_caption_grounding_2B.safetensors"))
    E.MEMO = {}
    tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    start = time.time()
    patches, grid = C.preprocess(IMG, max_pixels)
    last, image_tokens = C.vision(patches, grid)
    n = image_tokens.shape[0]
    print(f"vision: grid {grid}, {n} tokens, {time.time() - start:.0f}s", flush=True)

    chat = ("<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * n + "<|vision_end|>" + numbered(CAPTION)
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    ids = tok.encode(chat, add_special_tokens=False).ids
    pad = tok.token_to_id("<|image_pad|>")
    stops = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    assert ids.count(pad) == n
    prompt_len = len(ids)
    head = E.W("embed_tokens.weight")  # tie_word_embeddings
    first_logits = None
    for step in range(max_steps):
        x = E.W("embed_tokens.weight", rows=torch.tensor(ids))
        s = ids.index(pad)
        x = torch.cat([x[:s], image_tokens, x[s + n :]])
        logits = C.lm(x, C.positions(ids, pad, grid))[-1] @ head.T
        if first_logits is None:
            first_logits = logits.clone()
        nxt = int(logits.argmax())
        if nxt in stops:
            break
        ids.append(nxt)
        print(f"step {step}: {tok.decode(ids[prompt_len:])!r} ({time.time() - start:.0f}s)", flush=True)

    os.makedirs(OUT, exist_ok=True)
    save_file({
        "patches": patches, "vision_last": last.contiguous(), "image_tokens": image_tokens.contiguous(),
        "prompt_ids": torch.tensor(ids[:prompt_len], dtype=torch.int32),
        "generated_ids": torch.tensor(ids[prompt_len:], dtype=torch.int32), "first_logits": first_logits.contiguous(),
    }, os.path.join(OUT, "grounding.safetensors"))
    with open(os.path.join(OUT, "grounding.json"), "w", encoding="utf-8") as fh:
        json.dump({"image": os.path.relpath(os.path.abspath(IMG), REPO), "caption": CAPTION, "max_pixels": max_pixels,
                   "grid": list(grid), "text": tok.decode(ids[prompt_len:])}, fh, ensure_ascii=False)
    print("saved", OUT)


if __name__ == "__main__":
    main()
