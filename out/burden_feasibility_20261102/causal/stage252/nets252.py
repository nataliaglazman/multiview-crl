"""Stage 252's networks (rules in causal/stage252/NOTES.md): three public pretrained 3D networks and their random twins,
each network's own input preparation, and its feature maps on the 2 mm bank's grid. Torch and numpy only.

    anatomix            anatomix's U-Net (anatomix_network.py, upstream's network.py unchanged, MIT licence in
                        ANATOMIX_LICENSE): 16 output channels at 1 mm, averaged over each 2 mm voxel
    mae, simclr         the ResEnc-L encoder of two OpenMind checkpoints: its maps at 4 mm (128 channels) and 8 mm (256)
    anatomix_twin,      the same networks with PyTorch's own random weights (seed 0). anatomix's twin normalises each
    resenc_twin         scan by its own statistics: an untrained network has no stored ones

ResEnc below rebuilds stem and stages 0-3 of the official encoder (MIC-DKFZ/dynamic-network-architectures'
ResidualEncoder, as nnssl's get_res_enc_l sets it) under the checkpoints' own parameter names. `export` loads each
checkpoint strictly, checks every map against the official code's, and writes the five weight files with
parity252.json: their sha256 and each network's features for a fixed synthetic volume, which the job must reproduce.

    python nets252.py export --mae PTH --simclr PTH --anatomix PTH --official DIR --out DIR        (PC only)
DIR (official) holds the official dynamic_network_architectures package.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
SOURCES = {"anatomix": "1365d7b6e44d3d9b8b5e69f1b04dba1d6dd74920ae432aa4e53632f217aad1b9",
           "mae": "2703b81cb77d07260d6d06655426d3a61b7b4405a6a74947ae2b7a9c86cb2291",
           "simclr": "47b8c5e75c812e733a5fdfd14c42c2f5029cdfbaabde3a81aa846c6a30d70320"}
KIND = {"anatomix": "anatomix", "anatomix_twin": "anatomix", "mae": "resenc", "simclr": "resenc",
        "resenc_twin": "resenc"}
LEVELS = {"anatomix": {"2mm": 1}, "resenc": {"4mm": 2, "8mm": 4}}  # level -> its cell's side in 2 mm voxels
SIDES = {level: side for kind in LEVELS.values() for level, side in kind.items()}
STEP = 16  # the window's sides, in 1 mm voxels, are multiples of this (anatomix halves four times)
TWIN_SEED, FINGERPRINT_SEED, FINGERPRINT_TOL, OFFICIAL_TOL = 0, 252, 1e-3, 1e-4


# --- the networks ----------------------------------------------------------------------------------------------------


class ConvNorm(nn.Module):
    """Convolution, affine instance norm and, with `act`, leaky ReLU (the official ConvDropoutNormReLU)."""

    def __init__(self, i, o, k=3, stride=1, bias=True, act=True):
        super().__init__()
        self.conv = nn.Conv3d(i, o, k, stride, (k - 1) // 2, bias=bias)
        self.norm = nn.InstanceNorm3d(o, eps=1e-5, affine=True)
        self.act = act

    def forward(self, x):
        x = self.norm(self.conv(x))
        return F.leaky_relu(x) if self.act else x


class Block(nn.Module):
    """The official BasicBlockD: two convolutions beside a skip (average pooling, then 1x1x1 to the new width)."""

    def __init__(self, i, o, stride):
        super().__init__()
        self.conv1, self.conv2 = ConvNorm(i, o, stride=stride), ConvNorm(o, o, act=False)
        self.skip = nn.Sequential(*([nn.AvgPool3d(stride, stride)] if stride > 1 else []),
                                  *([ConvNorm(i, o, 1, bias=False, act=False)] if i != o else []))

    def forward(self, x):
        return F.leaky_relu(self.conv2(self.conv1(x)) + self.skip(x))


class ResEnc(nn.Module):
    """ResEnc-L's stem and stages 0-3: {"4mm": stage 2's output, "8mm": stage 3's}."""

    WIDTHS, BLOCKS = (32, 64, 128, 256), (1, 3, 4, 6)

    def __init__(self):
        super().__init__()
        self.stem = nn.ModuleDict({"convs": nn.Sequential(ConvNorm(1, self.WIDTHS[0]))})
        self.stages = nn.ModuleList()
        i = self.WIDTHS[0]
        for s, (o, n) in enumerate(zip(self.WIDTHS, self.BLOCKS)):
            blocks = [Block(i if b == 0 else o, o, 2 if s and b == 0 else 1) for b in range(n)]
            self.stages.append(nn.ModuleDict({"blocks": nn.Sequential(*blocks)}))
            i = o

    def forward(self, x):
        x = self.stem["convs"](x)
        out = []
        for stage in self.stages:
            x = stage["blocks"](x)
            out.append(x)
        return {"4mm": out[2], "8mm": out[3]}


def build(name):
    """The network `name` with PyTorch's own initial weights."""
    if KIND[name] == "resenc":
        return ResEnc()
    from anatomix_network import Unet

    net = Unet(dimension=3, input_nc=1, output_nc=16, num_downs=4, ngf=16)
    if name == "anatomix_twin":
        for m in net.modules():
            if isinstance(m, nn.BatchNorm3d):
                m.track_running_stats, m.running_mean, m.running_var = False, None, None
    return net


def load(folder, name, device):
    """The exported network, frozen. TF32 is off, so every machine computes the same numbers."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    net = build(name)
    net.load_state_dict(torch.load(Path(folder) / f"{name}.pt", map_location="cpu", weights_only=True), strict=True)
    return net.to(device).eval().requires_grad_(False)


# --- input and features ----------------------------------------------------------------------------------------------


def prepared(scan, kind):
    """One bank scan (x, y, z; exactly 0 outside the brain) as the network's own code would scale it: the outside set to
    the scan's lowest brain value, then
        anatomix    to 0-1 by the scan's lowest and highest value, unclipped (its registration code on skull-stripped
                    brains; MONAI's ScaleIntensity in its segmentation code);
        resenc      z-scored over the brain's bounding box, background included (nnssl: crop to non-zero, then
                    ZScoreNormalization without a mask)."""
    v = np.array(scan, np.float32)
    brain = v != 0
    v[~brain] = v[brain].min()
    if kind == "anatomix":
        lo, hi = v.min(), v.max()
        return (v - lo) / (hi - lo)
    box = []
    for ax in range(3):
        at = np.flatnonzero(brain.any(tuple(k for k in range(3) if k != ax)))
        box.append(slice(at[0], at[-1] + 1))
    b = v[tuple(box)]
    return (v - b.mean()) / max(b.std(), 1e-8)


def maps(net, kind, window):
    """One prepared window (X, Y, Z) at 1 mm -> {level: (channels, X', Y', Z')}. The network sees the scan in (z, y, x)
    order, as SimpleITK hands arrays to both toolkits; the maps come back in (x, y, z)."""
    with torch.no_grad():
        out = net(window.permute(2, 1, 0)[None, None])
        if kind == "anatomix":
            out = {"2mm": F.avg_pool3d(out, 2)}
    return {level: m[0].permute(0, 3, 2, 1) for level, m in out.items()}


def phantom(side=96):
    """A fixed synthetic scan (no ADNI data): smooth noise inside a ball, 0 outside."""
    from scipy import ndimage

    v = ndimage.gaussian_filter(np.random.default_rng(FINGERPRINT_SEED).standard_normal((side,) * 3), 2.0)
    v = (v / v.std()).astype(np.float32)
    v[((np.indices(v.shape) - (side - 1) / 2) ** 2).sum(0) >= (0.42 * side) ** 2] = 0
    return v


def fingerprint(net, kind, device):
    """{level: about 400 of the network's numbers for the phantom, and their spread}."""
    out = {}
    for level, m in maps(net, kind, torch.from_numpy(prepared(phantom(), kind)).to(device)).items():
        v = m.contiguous().flatten().double().cpu().numpy()
        out[level] = {"sample": v[::max(1, len(v) // 400)].tolist(), "sd": float(v.std())}
    return out


def fingerprint_gap(a, b):
    """The largest difference between two fingerprints, as a share of the map's spread."""
    return max(float(np.abs(np.array(a[k]["sample"]) - np.array(b[k]["sample"])).max() / b[k]["sd"]) for k in b)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def check(folder, name, parity, device):
    """Gate G4 for one network: (what is wrong, or None; the fingerprint's gap)."""
    if sha256(Path(folder) / f"{name}.pt") != parity["networks"][name]["sha256"]:
        return f"{name}'s weights differ from the PC's", None
    gap = fingerprint_gap(fingerprint(load(folder, name, device), KIND[name], device),
                          parity["networks"][name]["fingerprint"])
    if not gap <= FINGERPRINT_TOL:
        return f"{name}'s features for the fixed volume differ from the PC's by {gap:.1e} of their spread", gap
    return None, gap


# --- export (PC) -----------------------------------------------------------------------------------------------------


def encoder_weights(path):
    """A checkpoint's encoder under its own names (the official modules register every tensor twice; the second names,
    `all_modules`, are dropped), and what it says about itself. weights_only: no code from the file runs."""
    c = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    w = {k[len("encoder."):]: v.clone() for k, v in c["network_weights"].items() if k.startswith("encoder.")}
    return w, {"trainer": c["trainer_name"], "epochs": len(c["logging"]["train_losses"]),
               "dataset": c["nnssl_adaptation_plan"]["pretrain_plan"]["dataset_name"]}


def official_gap(folder, weights, net, device):
    """The largest difference between the rebuilt encoder's maps and the official code's, as a share of their spread."""
    sys.path.insert(0, str(folder))
    from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder

    full = ResidualEncoder(1, 6, [32, 64, 128, 256, 320, 320], nn.Conv3d, [[3] * 3] * 6, [[1] * 3] + [[2] * 3] * 5,
                           [1, 3, 4, 6, 6, 6], conv_bias=True, norm_op=nn.InstanceNorm3d,
                           norm_op_kwargs={"eps": 1e-5, "affine": True}, nonlin=nn.LeakyReLU,
                           nonlin_kwargs={"inplace": True}, return_skips=True)
    full.load_state_dict(weights, strict=True)
    full.to(device).eval()
    x = torch.from_numpy(prepared(phantom(), "resenc")).to(device).permute(2, 1, 0)[None, None]
    with torch.no_grad():
        there, here = full(x.clone()), net(x)
    return max(float((there[s] - here[k]).abs().max() / there[s].std()) for s, k in ((2, "4mm"), (3, "8mm")))


def export(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cudnn.allow_tf32 = False
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = {"torch": torch.__version__, "device": device, "twin_seed": TWIN_SEED, "networks": {},
           "anatomix_network_sha256": sha256(HERE / "anatomix_network.py")}
    for name in KIND:
        info = {}
        torch.manual_seed(TWIN_SEED)
        net = build(name)
        if name in SOURCES:
            path = getattr(a, name)
            info["source_sha256"] = sha256(path)
            if info["source_sha256"] != SOURCES[name]:
                raise SystemExit(f"{path} is not the file the rules name")
            if KIND[name] == "resenc":
                weights, info["says"] = encoder_weights(path)
                net.load_state_dict({k: v for k, v in weights.items() if ".all_modules." not in k
                                     and not k.startswith(("stages.4.", "stages.5."))}, strict=True)
                info["official_gap"] = official_gap(a.official, weights, net.to(device).eval(), device)
                if not info["official_gap"] <= OFFICIAL_TOL:
                    raise SystemExit(f"{name}: the rebuilt encoder is off the official one by {info['official_gap']:.1e}")
            else:
                net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / f"{name}.pt")
        info.update(sha256=sha256(out / f"{name}.pt"), parameters=sum(p.numel() for p in net.parameters()),
                    fingerprint=fingerprint(load(out, name, device), KIND[name], device))
        rep["networks"][name] = info
        print(f"{name}: {info['parameters']:,} parameters, {info['sha256'][:12]}, "
              + ", ".join(f"{k} spread {v['sd']:.3g}" for k, v in info["fingerprint"].items())
              + (f", official gap {info['official_gap']:.1e}, says {info['says']}" if "official_gap" in info else ""),
              flush=True)
    (out / "parity252.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(f"exported to {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("export",))
    for k in ("mae", "simclr", "anatomix", "official", "out"):
        p.add_argument(f"--{k}", required=True)
    export(p.parse_args())
