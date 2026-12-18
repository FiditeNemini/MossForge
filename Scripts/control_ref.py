# Control-map nets (comfyui_controlnet_aux lineart coarse + HED safe):
#   python3 -I Scripts/control_ref.py --convert models
#       sk_model2.pth / ControlNetHED.pth (from lllyasviel/Annotators, in models/controlnet/) -> safetensors
#   python3 -I Scripts/control_ref.py models photo.png ours-lineart.png ours-scribble.png
#       PyTorch reference vs MossForge's MLX maps (`moss-mlx control-map`), mean / p99 |difference| in 0..255.
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors.torch import load_file, save_file

if sys.argv[1] == "--convert":
    d = f"{sys.argv[2]}/controlnet"
    for src, dst in [("sk_model2.pth", "lineart_coarse.safetensors"), ("ControlNetHED.pth", "hed.safetensors")]:
        sd = torch.load(f"{d}/{src}", map_location="cpu", weights_only=True)
        sd = {k.removeprefix("module."): v.float().contiguous() for k, v in sd.items() if hasattr(v, "shape")}
        save_file(sd, f"{d}/{dst}", metadata={"source": src})
        print(f"wrote {d}/{dst} ({len(sd)} tensors)")
    sys.exit(0)

from PIL import Image
models, image, ours_lineart, ours_hed = sys.argv[1:5]

class RB(nn.Module):
    def __init__(s):
        super().__init__(); s.conv_block = nn.Sequential(nn.ReflectionPad2d(1), nn.Conv2d(256,256,3), nn.InstanceNorm2d(256), nn.ReLU(True), nn.ReflectionPad2d(1), nn.Conv2d(256,256,3), nn.InstanceNorm2d(256))
    def forward(s, x): return x + s.conv_block(x)
class Gen(nn.Module):
    def __init__(s):
        super().__init__()
        s.model0 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(3,64,7), nn.InstanceNorm2d(64), nn.ReLU(True))
        s.model1 = nn.Sequential(nn.Conv2d(64,128,3,2,1), nn.InstanceNorm2d(128), nn.ReLU(True), nn.Conv2d(128,256,3,2,1), nn.InstanceNorm2d(256), nn.ReLU(True))
        s.model2 = nn.Sequential(RB(), RB(), RB())
        s.model3 = nn.Sequential(nn.ConvTranspose2d(256,128,3,2,1,output_padding=1), nn.InstanceNorm2d(128), nn.ReLU(True), nn.ConvTranspose2d(128,64,3,2,1,output_padding=1), nn.InstanceNorm2d(64), nn.ReLU(True))
        s.model4 = nn.Sequential(nn.ReflectionPad2d(3), nn.Conv2d(64,1,7), nn.Sigmoid())
    def forward(s, x): return s.model4(s.model3(s.model2(s.model1(s.model0(x)))))
class DCB(nn.Module):
    def __init__(s, i, o, n):
        super().__init__(); s.convs = nn.ModuleList([nn.Conv2d(i if k == 0 else o, o, 3, padding=1) for k in range(n)]); s.projection = nn.Conv2d(o,1,1)
    def forward(s, x, down=False):
        if down: x = F.max_pool2d(x, 2, 2)
        for c in s.convs: x = F.relu(c(x))
        return x, s.projection(x)
class HED(nn.Module):
    def __init__(s):
        super().__init__(); s.norm = nn.Parameter(torch.zeros(1,3,1,1))
        s.block1, s.block2, s.block3, s.block4, s.block5 = DCB(3,64,2), DCB(64,128,2), DCB(128,256,3), DCB(256,512,3), DCB(512,512,3)
    def forward(s, x):
        h = x - s.norm; out = []
        for i, b in enumerate([s.block1, s.block2, s.block3, s.block4, s.block5]):
            h, p = b(h, i > 0); out.append(p)
        return out

img = Image.open(image).convert("RGB"); W, H = img.size
k = 1024 / min(W, H); w, h = round(W * k), round(H * k)
img = np.asarray(img.resize((w, h), Image.BICUBIC))
ph, pw = -(-h // 64) * 64, -(-w // 64) * 64
x = np.pad(img, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge").astype(np.float32)
t = torch.from_numpy(x).permute(2, 0, 1)[None]
with torch.no_grad():
    g = Gen(); g.load_state_dict(load_file(f"{models}/controlnet/lineart_coarse.safetensors")); g.eval()
    line = g(t / 255)[0, 0].numpy()[:h, :w]
    ref_l = 255 - (line * 255).clip(0, 255).astype(np.uint8).astype(np.float32)
    m = HED(); m.load_state_dict(load_file(f"{models}/controlnet/hed.safetensors")); m.eval()
    sides = [F.interpolate(p, size=(ph, pw), mode="bilinear", align_corners=False)[0, 0].numpy() for p in m(t)]
    e = 1 / (1 + np.exp(-np.mean(np.stack(sides, 2), axis=2)))
    e = np.floor(e * 3) / 2
    ref_h = (e * 255).clip(0, 255).astype(np.uint8).astype(np.float32)[:h, :w]
for name, ref, ours in [("lineart", ref_l, ours_lineart), ("scribble", ref_h, ours_hed)]:
    o = np.asarray(Image.open(ours).convert("L")).astype(np.float32)
    d = np.abs(o - ref)
    print(f"{name}: mean |Δ| {d.mean():.2f}/255, p99 {np.percentile(d, 99):.1f}, ref mean {ref.mean():.1f}, ours mean {o.mean():.1f}")
