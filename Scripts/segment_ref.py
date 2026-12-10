#!/usr/bin/env python3
# Torch reference for MossForge's box → mask segmenter: tencent/WeVisOne-VL-4B (Apache-2.0) = a Qwen3-VL-4B
# fine-tune (vision depth 24 / 1024 / DeepStack at [5, 11, 17] → 2560; text 36 Qwen3 layers, 2560, 32/8 heads
# × 128, q/k RMSNorm, interleaved M-RoPE [24, 20, 20] θ 5e6) plus a 9.6M-parameter pixel decoder
# (`mask_decoder.pt`). Pure torch + safetensors + tokenizers + PIL; no transformers import, no WeVisOne import.
# Transcribed for semantics (read-only, nothing copied) from github.com/Tencent/WeVisOne-VL @ 80ecbdd:
#   wevisone_vl/engine.py::decode_masks   teacher-force the reply, one forward, <OBJ> last-layer hidden state
#                                         (pre final norm: a hook on layers[-1]), 1024² bicubic RGB in [0, 1]
#   wevisone_vl/feature_bridge.py         pre-merge ViT taps at blocks 5/11/17 (DeepStack merger inputs) and 23
#                                         (final merger input), un-shuffled from merge-block to row-major order
#   wevisone_vl/prompts.py                "segmentation" prompt; reply `<ref>p</ref><box><x1><y1><x2><y2><OBJ></box>`
#   wevisone_vl/mask_decoder.py, msda.py  the decoder (adapter, 3 conv encoder layers, 6 DINO decoder layers with
#                                         box-guided deformable cross-attention, pixel fusion, alpha cascade)
# Qwen3-VL ops from transformers 5.x qwen3_vl .
#
#   python3 -I Scripts/segment_ref.py models/segmentation/WeVisOne-VL-4B MossForgeMLX/Fixtures/grounding/cats.png \
#       "cat" 65,455,488,787 MossForgeMLX/Fixtures/segment
# then: cd MossForgeMLX && swift run -c release moss-mlx segment-parity ../models Fixtures/segment
# Also writes <model>/mask_decoder.safetensors (the pickle's state_dict; MLX can't read .pt) if it's missing.
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer

torch.set_grad_enabled(False)
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
PATCH, TPATCH, MERGE, GRID_SIDE = 16, 2, 2, 48
VH, VHEADS, VDEPTH, DEEP = 1024, 16, 24, (5, 11, 17)
HID, LAYERS, HEADS, KV, HD, THETA, MROPE = 2560, 36, 32, 8, 128, 5_000_000.0, (24, 20, 20)
TAPS = (5, 11, 17, 23)
OBJ = "<OBJ>"
MIN_PIXELS, MAX_PIXELS, CNN = 16 * 32 * 32, 2025 * 32 * 32, 1024
SYSTEM = "You are a helpful assistant."

_f = None
_cache = {}


def W(name):
    if name not in _cache:
        _cache[name] = _f.get_tensor(name).float()
    return _cache[name]


# ---------------------------------------------------------------- prompt


def prompt(phrase):
    p = phrase.strip()
    if p and p[-1] not in ".?!":
        p += "."
    return "Locate the instances that match the following description and provide the alpha mattes: " + p


def reply(phrase, boxes):
    body = ",".join("".join(f"<{v}>" for v in b) + OBJ for b in boxes)
    return f"<ref>{phrase.strip()}</ref><box>{body}</box>"


def chat(n_image, phrase, boxes):
    return ("<|im_start|>system\n" + SYSTEM + "<|im_end|>\n<|im_start|>user\n<|vision_start|>" + "<|image_pad|>" * n_image
            + "<|vision_end|>" + prompt(phrase) + "<|im_end|>\n<|im_start|>assistant\n" + reply(phrase, boxes) + "<|im_end|>\n")


# ---------------------------------------------------------------- vision


def smart_resize(h, w, factor=32, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS):
    hb, wb = round(h / factor) * factor, round(w / factor) * factor
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = max(factor, math.floor(h / beta / factor) * factor), max(factor, math.floor(w / beta / factor) * factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = math.ceil(h * beta / factor) * factor, math.ceil(w * beta / factor) * factor
    return hb, wb


def to_tensor(img):
    return torch.tensor(list(img.getdata()), dtype=torch.uint8).view(img.height, img.width, 3).permute(2, 0, 1).float()


def preprocess(img):
    rh, rw = smart_resize(img.height, img.width)
    x = (to_tensor(img.resize((rw, rh), Image.BICUBIC)) / 255 - 0.5) / 0.5
    gh, gw = rh // PATCH, rw // PATCH
    p = x.reshape(3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH).permute(1, 4, 2, 5, 0, 3, 6)
    p = p.unsqueeze(5).expand(-1, -1, -1, -1, -1, TPATCH, -1, -1).reshape(gh * gw, 3 * TPATCH * PATCH * PATCH)
    return p.contiguous(), (1, gh, gw)


def merger(h, p, post):
    m = h.view(-1, VH * 4) if post else h
    m = F.layer_norm(m, (m.shape[-1],), W(p + "norm.weight"), W(p + "norm.bias"), 1e-6).view(-1, VH * 4)
    m = F.gelu(m @ W(p + "linear_fc1.weight").T + W(p + "linear_fc1.bias"))
    return m @ W(p + "linear_fc2.weight").T + W(p + "linear_fc2.bias")


def vision(patches, grid):
    """→ image tokens [n, 2560], DeepStack features (3 × [n, 2560]), pre-merge taps {block: [seq, 1024]}."""
    V = "model.visual."
    _, gh, gw = grid
    vhd = VH // VHEADS
    h = patches @ W(V + "patch_embed.proj.weight").reshape(VH, -1).T + W(V + "patch_embed.proj.bias")
    hi, wi = torch.linspace(0, GRID_SIDE - 1, gh), torch.linspace(0, GRID_SIDE - 1, gw)
    hf, wf = hi.int(), wi.int()
    hc, wc = (hf + 1).clip(max=GRID_SIDE - 1), (wf + 1).clip(max=GRID_SIDE - 1)
    dh, dw = hi - hf, wi - wf
    pe = W(V + "pos_embed.weight")
    idx = [(hf[:, None] * GRID_SIDE + wf[None]), (hf[:, None] * GRID_SIDE + wc[None]),
           (hc[:, None] * GRID_SIDE + wf[None]), (hc[:, None] * GRID_SIDE + wc[None])]
    wts = [(1 - dh)[:, None] * (1 - dw)[None], (1 - dh)[:, None] * dw[None], dh[:, None] * (1 - dw)[None], dh[:, None] * dw[None]]
    pos = sum(pe[i.flatten()] * w.flatten()[:, None] for i, w in zip(idx, wts))
    h = h + pos.view(gh // MERGE, MERGE, gw // MERGE, MERGE, VH).permute(0, 2, 1, 3, 4).reshape(-1, VH)
    inv = 1.0 / (10000 ** (torch.arange(0, vhd // 2, 2).float() / (vhd // 2)))
    br, bc, ir, ic = torch.meshgrid(torch.arange(gh // MERGE), torch.arange(gw // MERGE), torch.arange(MERGE), torch.arange(MERGE), indexing="ij")
    rows, cols = (br * MERGE + ir).flatten(), (bc * MERGE + ic).flatten()
    rot = torch.cat([rows[:, None] * inv[None], cols[:, None] * inv[None]], -1)
    emb = torch.cat([rot, rot], -1)
    cos, sin = emb.cos()[:, None], emb.sin()[:, None]

    def rh(x):
        return torch.cat([-x[..., vhd // 2:], x[..., : vhd // 2]], -1)

    S = h.shape[0]
    deep, taps = [], {}
    for i in range(VDEPTH):
        p = f"{V}blocks.{i}."
        x = F.layer_norm(h, (VH,), W(p + "norm1.weight"), W(p + "norm1.bias"), 1e-6)
        qkv = (x @ W(p + "attn.qkv.weight").T + W(p + "attn.qkv.bias")).view(S, 3, VHEADS, vhd).permute(1, 0, 2, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = q * cos + rh(q) * sin, k * cos + rh(k) * sin
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None])
        h = h + o[0].transpose(0, 1).reshape(S, VH) @ W(p + "attn.proj.weight").T + W(p + "attn.proj.bias")
        x = F.layer_norm(h, (VH,), W(p + "norm2.weight"), W(p + "norm2.bias"), 1e-6)
        x = F.gelu(x @ W(p + "mlp.linear_fc1.weight").T + W(p + "mlp.linear_fc1.bias"), approximate="tanh")
        h = h + x @ W(p + "mlp.linear_fc2.weight").T + W(p + "mlp.linear_fc2.bias")
        if i in TAPS:
            taps[i] = h
        if i in DEEP:
            deep.append(merger(h, f"{V}deepstack_merger_list.{DEEP.index(i)}.", post=True))
    return merger(h, V + "merger.", post=False), deep, taps


def premerge_2d(tokens, gh, gw):
    """Merge-block token order → row-major [C, gh, gw] (feature_bridge.premerge_tokens_to_2d)."""
    c = tokens.shape[-1]
    x = tokens.reshape(gh // MERGE, gw // MERGE, MERGE, MERGE, c).permute(0, 2, 1, 3, 4).reshape(gh, gw, c)
    return x.permute(2, 0, 1).contiguous()


# ---------------------------------------------------------------- language model


def positions(ids, pad, grid):
    t_, h_, w_ = [], [], []
    pos, i = 0, 0
    _, gh, gw = grid
    while i < len(ids):
        if ids[i] == pad:
            for r in range(gh // MERGE):
                for c in range(gw // MERGE):
                    t_.append(pos), h_.append(pos + r), w_.append(pos + c)
            i += (gh // MERGE) * (gw // MERGE)
            pos += max(gh, gw) // MERGE
        else:
            t_.append(pos), h_.append(pos), w_.append(pos)
            pos, i = pos + 1, i + 1
    return torch.tensor([t_, h_, w_])


def rms(x, w):
    return F.rms_norm(x, (x.shape[-1],), w, 1e-6)


def lm_last_hidden(x, pos, image_rows, deep):
    """Qwen3-VL text stack; returns layer 35's output (before the final norm) [T, 2560]."""
    L = "model.language_model."
    inv = THETA ** (-torch.arange(0, HD, 2).float() / HD)
    freqs = pos.float()[:, :, None] * inv[None, None]  # [3, T, 64]
    ft = freqs[0].clone()
    for dim, off in ((1, 1), (2, 2)):
        ft[:, off: MROPE[dim] * 3: 3] = freqs[dim, :, off: MROPE[dim] * 3: 3]
    emb = torch.cat([ft, ft], -1)
    cos, sin = emb.cos()[None], emb.sin()[None]  # [1, T, 128]
    T = x.shape[0]
    mask = torch.full((T, T), float("-inf")).triu(1)

    def rope(t):
        return t * cos + torch.cat([-t[..., HD // 2:], t[..., : HD // 2]], -1) * sin

    for i in range(LAYERS):
        p = f"{L}layers.{i}."
        h = rms(x, W(p + "input_layernorm.weight"))
        q = rms((h @ W(p + "self_attn.q_proj.weight").T).view(T, HEADS, HD), W(p + "self_attn.q_norm.weight")).transpose(0, 1)
        k = rms((h @ W(p + "self_attn.k_proj.weight").T).view(T, KV, HD), W(p + "self_attn.k_norm.weight")).transpose(0, 1)
        v = (h @ W(p + "self_attn.v_proj.weight").T).view(T, KV, HD).transpose(0, 1)
        q, k = rope(q), rope(k)
        k, v = k.repeat_interleave(HEADS // KV, 0), v.repeat_interleave(HEADS // KV, 0)
        o = F.scaled_dot_product_attention(q[None], k[None], v[None], attn_mask=mask)[0]
        x = x + o.transpose(0, 1).reshape(T, HEADS * HD) @ W(p + "self_attn.o_proj.weight").T
        h = rms(x, W(p + "post_attention_layernorm.weight"))
        x = x + (F.silu(h @ W(p + "mlp.gate_proj.weight").T) * (h @ W(p + "mlp.up_proj.weight").T)) @ W(p + "mlp.down_proj.weight").T
        if i < len(deep):
            x = x.clone()
            x[image_rows] = x[image_rows] + deep[i]
    return x


# ---------------------------------------------------------------- mask decoder (functional over the state dict)

D = None  # decoder state dict


def lin(x, p):
    return x @ D[p + ".weight"].T + D[p + ".bias"]


def ln(x, p):
    return F.layer_norm(x, (x.shape[-1],), D[p + ".weight"], D[p + ".bias"], 1e-5)


def gn_groups(ch, groups=32):
    g = min(groups, ch)
    while ch % g:
        g -= 1
    return g


def gn(x, p):
    return F.group_norm(x, gn_groups(x.shape[1]), D[p + ".weight"], D[p + ".bias"], 1e-5)


def conv(x, p, padding=0, stride=1, groups=1, bias=False):
    return F.conv2d(x, D[p + ".weight"], D[p + ".bias"] if bias else None, stride=stride, padding=padding, groups=groups)


def bilinear(x, size):
    return x if tuple(x.shape[-2:]) == tuple(size) else F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def fourier(v):
    ph = 2 * math.pi * v[..., None] * (2.0 ** torch.arange(32).float())
    return torch.cat([ph.sin(), ph.cos()], -1)


def sine_pos(h, w, d=192):
    n = d // 2
    y = (torch.arange(h).float() + 0.5) / h * 2 * math.pi
    x = (torch.arange(w).float() + 0.5) / w * 2 * math.pi
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    dim_t = 10000.0 ** (2 * torch.div(torch.arange(n), 2, rounding_mode="floor").float() / n)
    px, py = xx[..., None] / dim_t, yy[..., None] / dim_t
    px = torch.stack([px[..., 0::2].sin(), px[..., 1::2].cos()], -1).flatten(-2)
    py = torch.stack([py[..., 0::2].sin(), py[..., 1::2].cos()], -1).flatten(-2)
    return torch.cat([py, px], -1).reshape(h * w, d)  # [hw, d]


def msda(query, refs, value_in, shapes, p, heads=8, levels=4, points=4):
    """Box-guided multi-scale deformable attention (grid_sample, bilinear, zero padding, align_corners False)."""
    nq, d = query.shape[1], query.shape[2]
    hd = d // heads
    value = lin(value_in, p + ".value_proj")[0]  # [len, d]
    off = lin(query, p + ".sampling_offsets").view(nq, heads, levels, points, 2)
    aw = lin(query, p + ".attention_weights").view(nq, heads, levels * points).softmax(-1).view(nq, heads, levels, points)
    loc = refs[:, None, None, None, :2] + off / points * refs[:, None, None, None, 2:] * 0.5  # [nq, H, L, P, 2]
    out = torch.zeros(nq, heads, hd)
    start = 0
    for lv, (hh, ww) in enumerate(shapes):
        v = value[start:start + hh * ww].view(hh, ww, heads, hd).permute(2, 3, 0, 1)  # [H, hd, h, w]
        g = (loc[:, :, lv] * 2 - 1).permute(1, 0, 2, 3)  # [H, nq, P, 2]
        s = F.grid_sample(v, g, mode="bilinear", padding_mode="zeros", align_corners=False)  # [H, hd, nq, P]
        out += (s * aw[:, :, lv].permute(1, 0, 2)[:, None]).sum(-1).permute(2, 0, 1)
        start += hh * ww
    return lin(out.reshape(1, nq, d), p + ".output_proj")


def mha(x, pos, p, heads=8):
    nq, d = x.shape[1], x.shape[2]
    wq, wk, wv = D[p + ".in_proj_weight"].chunk(3)
    bq, bk, bv = D[p + ".in_proj_bias"].chunk(3)
    qk = x + pos
    q = (qk @ wq.T + bq).view(nq, heads, -1).transpose(0, 1)
    k = (qk @ wk.T + bk).view(nq, heads, -1).transpose(0, 1)
    v = (x @ wv.T + bv).view(nq, heads, -1).transpose(0, 1)
    o = F.scaled_dot_product_attention(q, k, v).transpose(0, 1).reshape(1, nq, d)
    return lin(o, p + ".out_proj")


def pixel_shuffle_stage(x, p):
    return F.gelu(F.pixel_shuffle(conv(x, p + ".conv", padding=1, bias=True), 2))


def project(x, p):  # Conv3x3 → GN → GELU
    return F.gelu(gn(conv(x, p + ".0", padding=1), p + ".1"))


def residual(x, p, blocks=2):
    for b in range(blocks):
        q = f"{p}.{b}.net"
        y = conv(F.gelu(gn(x, q + ".0")), q + ".2", padding=1)
        y = conv(F.gelu(gn(y, q + ".3")), q + ".5", padding=1)
        x = x + y
    return x


def condition(f, queries, p):
    scale, bias = lin(queries, p).chunk(2, -1)
    return f * (1 + 0.1 * scale.tanh()[:, :, None, None]) + 0.1 * bias[:, :, None, None]


def decoder(image, maps, t_seg, boxes01, out):
    """WeVisOne mask decoder. image [1,3,S,S] in [0,1]; maps 4 × [1,1024,h,w]; t_seg [n,2560]; boxes01 [n,4]."""
    gh, gw = maps[0].shape[-2:]
    shapes = [(gh, gw)] * 4
    # SameScaleMSDAEncoder
    proj = [gn(conv(m, f"visual_encoder.input_proj.{i}.0"), f"visual_encoder.input_proj.{i}.1") for i, m in enumerate(maps)]
    src = torch.cat([f.flatten(2).transpose(1, 2) for f in proj], 1)
    sp = sine_pos(gh, gw)
    pos = torch.cat([sp + D["visual_encoder.level_embed"][i] for i in range(4)], 0)[None]
    for li in range(3):
        p = f"visual_encoder.encoder.layers.{li}"
        mixed = []
        for t in (src + pos).split(gh * gw, 1):
            f = t.transpose(1, 2).reshape(1, 192, gh, gw)
            f = conv(F.gelu(conv(f, p + ".depthwise", padding=1, groups=192)), p + ".pointwise")
            mixed.append(f.flatten(2).transpose(1, 2))
        src = ln(src + torch.cat(mixed, 1), p + ".norm1")
        src = ln(src + lin(F.gelu(lin(src, p + ".linear1")), p + ".linear2"), p + ".norm2")
    memory = src
    encoded = [c.transpose(1, 2).reshape(1, 192, gh, gw) for c in memory.split(gh * gw, 1)]
    out["memory"] = memory[0]
    # MaskQueryBuilder
    content = ln(lin(t_seg, "query_builder.content_proj"), "query_builder.content_norm")
    x1, y1, x2, y2 = boxes01.unbind(-1)
    ew, eh = 0.2 * (x2 - x1).clamp_min(1e-6).log() + 0.5, 0.2 * (y2 - y1).clamp_min(1e-6).log() + 0.5
    enc = torch.cat([fourier(x1), fourier(y1), fourier(ew), fourier(eh)], -1)
    position = lin(F.gelu(lin(enc, "query_builder.box_position.mlp.0")), "query_builder.box_position.mlp.2")
    position = ln(position, "query_builder.position_norm")
    out["content"], out["query_position"] = content, position
    # DINOMaskDecoder
    b = boxes01.clamp(0, 1)
    refs = torch.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, (b[:, 2] - b[:, 0]).clamp_min(1e-4),
                        (b[:, 3] - b[:, 1]).clamp_min(1e-4)], -1)
    target, qpos = content[None], position[None]
    for li in range(6):
        p = f"transformer.layers.{li}"
        target = ln(target + mha(target, qpos, p + ".self_attn"), p + ".norm1")
        target = ln(target + msda(target + qpos, refs, memory, shapes, p + ".cross_attn"), p + ".norm2")
        target = ln(target + lin(F.gelu(lin(target, p + ".linear1")), p + ".linear2"), p + ".norm3")
    queries = target[0]
    out["queries"] = queries
    # AdditivePixelFusion
    fused = conv(encoded[3], "pixel_fusion.fpn.lateral.3")
    for oi, lv in enumerate((2, 1, 0)):
        fused = fused + conv(encoded[lv], f"pixel_fusion.fpn.lateral.{lv}")
        fused = F.gelu(gn(conv(fused, f"pixel_fusion.fpn.output.{oi}.0", padding=1), f"pixel_fusion.fpn.output.{oi}.1"))
    fpn = pixel_shuffle_stage(pixel_shuffle_stage(fused, "pixel_fusion.upsample.0"), "pixel_fusion.upsample.1")
    cnn = F.gelu(gn(conv(image, "pixel_fusion.cnn.net.0", padding=1, stride=2), "pixel_fusion.cnn.net.1"))
    cnn = F.gelu(gn(conv(cnn, "pixel_fusion.cnn.net.3", padding=1), "pixel_fusion.cnn.net.4"))
    th, tw = cnn.shape[-2] // 2, cnn.shape[-1] // 2
    sh, sw = fpn.shape[-2:]
    ph, pw = min(sh, th), min(sw, tw)
    if (ph, pw) != (sh, sw):
        fpn = F.adaptive_avg_pool2d(fpn, (ph, pw))
    fpn = bilinear(fpn, (th, tw))
    f = conv(fpn, "pixel_fusion.fpn_proj")
    f = conv(F.gelu(gn(f, "pixel_fusion.smooth.0")), "pixel_fusion.smooth.2", padding=1)
    f = F.interpolate(f, scale_factor=2.0, mode="bilinear", align_corners=False) + F.pixel_shuffle(
        conv(f, "pixel_fusion.s2_upsample.conv", padding=1, bias=True), 2)
    pixel = f + conv(cnn, "pixel_fusion.cnn_proj")
    out["pixel_feature"] = pixel[0]
    # DynamicMaskPredictor
    params = lin(F.gelu(lin(queries, "mask_predictor.kernel.0")), "mask_predictor.kernel.2")
    coarse = torch.einsum("qc,chw->qhw", params[:, :-1], pixel[0]) + params[:, -1, None, None]
    out["coarse"] = coarse
    # FullCanvasAlphaCascadeHead
    R = "highres_refine."
    n = queries.shape[0]
    s2 = tuple(coarse.shape[-2:])
    s1 = tuple(image.shape[-2:])
    s4 = (s2[0] // 2, s2[1] // 2)
    sem2 = project(pixel, R + "semantic")
    sem4 = bilinear(sem2, s4)
    coarse4 = bilinear(coarse[:, None], s4)[:, 0]
    f4 = conv(torch.cat([sem4.expand(n, -1, -1, -1), project(bilinear(image, s4), R + "rgb_s4").expand(n, -1, -1, -1),
                         project(coarse4[:, None], R + "coarse_s4")], 1), R + "fuse_s4")
    f4 = residual(condition(f4, queries, R + "query_s4"), R + "blocks_s4")
    logits4 = coarse4 + conv(f4, R + "output_s4", bias=True)[:, 0]
    prev2 = bilinear(logits4[:, None], s2)
    f2 = conv(torch.cat([F.conv_transpose2d(f4, D[R + "up_s4_to_s2.weight"], stride=2, padding=1),
                         sem2.expand(n, -1, -1, -1), project(bilinear(image, s2), R + "rgb_s2").expand(n, -1, -1, -1),
                         project(coarse[:, None], R + "coarse_s2"), project(prev2.sigmoid(), R + "previous_s2")], 1), R + "fuse_s2")
    f2 = residual(condition(f2, queries, R + "query_s2"), R + "blocks_s2")
    logits2 = coarse + conv(f2, R + "output_s2", bias=True)[:, 0]
    prev1 = bilinear(logits2[:, None], s1)
    f1 = conv(torch.cat([F.conv_transpose2d(f2, D[R + "up_s2_to_s1.weight"], stride=2, padding=1),
                         bilinear(sem2, s1).expand(n, -1, -1, -1), project(image, R + "rgb_s1").expand(n, -1, -1, -1),
                         project(prev1.sigmoid(), R + "previous_s1")], 1), R + "fuse_s1")
    f1 = residual(condition(f1, queries, R + "query_s1"), R + "blocks_s1")
    logits1 = prev1[:, 0] + conv(f1, R + "output_s1", bias=True)[:, 0]
    out["logits_s2"], out["logits_s1"] = logits2, logits1
    return logits1


# ---------------------------------------------------------------- main


def main():
    global _f, D
    MODEL, IMG, PHRASE, BOXES, OUT = sys.argv[1:6]
    boxes = [[int(v) for v in b.split(",")] for b in BOXES.split(";")]  # 0–1000 grid, xyxy
    sidecar = torch.load(os.path.join(MODEL, "mask_decoder.pt"), map_location="cpu", weights_only=True)
    D = {k: v.float() for k, v in sidecar["state_dict"].items()}
    st = os.path.join(MODEL, "mask_decoder.safetensors")
    if not os.path.exists(st):
        save_file({k: v.contiguous() for k, v in D.items()}, st, metadata={"cfg": json.dumps(sidecar["cfg"])})
        print("wrote", st)
    _f = safe_open(os.path.join(MODEL, "model.safetensors"), "pt")
    tok = Tokenizer.from_file(os.path.join(MODEL, "tokenizer.json"))
    start = time.time()

    img = Image.open(IMG).convert("RGB")
    patches, grid = preprocess(img)
    tokens, deep, taps = vision(patches, grid)
    n = tokens.shape[0]
    _, gh, gw = grid
    print(f"vision: grid {grid}, {n} tokens, {time.time() - start:.0f}s", flush=True)

    ids = tok.encode(chat(n, PHRASE, boxes), add_special_tokens=False).ids
    pad, obj = tok.token_to_id("<|image_pad|>"), tok.token_to_id(OBJ)
    assert ids.count(pad) == n and ids.count(obj) == len(boxes), (ids.count(pad), ids.count(obj))
    x = W("model.language_model.embed_tokens.weight")[torch.tensor(ids)]
    rows = torch.tensor([i for i, t in enumerate(ids) if t == pad])
    x[rows] = tokens
    hidden = lm_last_hidden(x, positions(ids, pad, grid), rows, deep)
    t_seg = hidden[torch.tensor([i for i, t in enumerate(ids) if t == obj])]
    print(f"lm: {len(ids)} ids, {time.time() - start:.0f}s", flush=True)

    maps = [premerge_2d(taps[i], gh, gw)[None] for i in TAPS]
    cnn_img = (to_tensor(img.resize((CNN, CNN), Image.BICUBIC)) / 255)[None]
    boxes01 = torch.tensor(boxes, dtype=torch.float32) / 1000
    stages = {}
    logits = decoder(cnn_img, maps, t_seg, boxes01, stages)
    masks = F.interpolate(logits.sigmoid()[None], size=(img.height, img.width), mode="bilinear", align_corners=False)[0]
    print(f"decoder: {time.time() - start:.0f}s; mask mean {masks.mean():.4f}, >0.5 {(masks > 0.5).float().mean():.4f}", flush=True)

    os.makedirs(OUT, exist_ok=True)
    tensors = {"patches": patches, "image_tokens": tokens, "t_seg": t_seg, "maps": torch.cat(maps, 0),
               "prompt_ids": torch.tensor(ids, dtype=torch.int32), "cnn_image": cnn_img[0], "masks": masks}
    tensors.update({f"deepstack{i}": d for i, d in enumerate(deep)})
    tensors.update({f"stage_{k}": v for k, v in stages.items()})
    save_file({k: v.contiguous() for k, v in tensors.items()}, os.path.join(OUT, "segment.safetensors"))
    with open(os.path.join(OUT, "segment.json"), "w", encoding="utf-8") as fh:
        json.dump({"image": os.path.relpath(os.path.abspath(IMG), REPO), "phrase": PHRASE, "boxes": boxes,
                   "grid": list(grid), "size": [img.width, img.height]}, fh, ensure_ascii=False)
    Image.fromarray((masks[0] * 255).round().byte().numpy()).save(os.path.join(OUT, "mask0.png"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
