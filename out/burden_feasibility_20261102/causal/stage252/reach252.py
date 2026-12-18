"""Stage 252, a check on its result with made-up scans (no ADNI data): can a network's features in one box read the
anatomy of the other side of the brain, or of the same side outside the box? The bar cannot: it holds the box's own
voxels. If a network could, part of its gain would be reach and not better features, because a group's measures are half
left and half right and one box reads them all.

PEOPLE made-up scans: the public MNI152NLin2009cAsym tissue maps joined into a T1-like scan, bent by a smooth random
field of each person's own (so local sizes on the left and right are independent), plus noise, in the 1 mm bank's form.
Each scan goes through the job's networks, window and boxes (nets252, score252). For the boxes the job chose (214 left
MTL, 121 right and 28 left DGM), the features' 64 components are read by the study's kernel readout. The targets are
the mean local size changes (log-Jacobian of the field) of the group's anatomy on the box's own side inside the box, on
the same side outside it, and on the other side.

    python reach252.py NETS_DIR TEMPLATE_DIR OUT.json [PEOPLE]
"""

import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE)] + [str(HERE.parent / f"stage{s}") for s in (235, 223, 221, 218, 214, 213, 212, 190, 179, 156, 90)] + [
    str(HERE.parents[1]), str(HERE.parents[2] / "regional_pilot_20261028" / "shim"), str(HERE.parents[3])]
import nets252 as N  # noqa: E402
import score190 as S90  # noqa: E402
import score212 as S12  # noqa: E402
import score252 as SC  # noqa: E402

DEVICE, SEED = "cuda", 252
BENDS = ((1.8, 10.0), (0.5, 4.0))  # a field's parts: displacement SD and smoothness (Gaussian sigma), both in mm
NOISE = 0.04  # of white matter's brightness
BOXES = {214: "MT", 121: "DG", 28: "DG"}
GRID, ORIGIN = (181, 217, 181), np.array([-90, -126, -72])  # the 1 mm bank's input grid (stage 156's crops.py)


def template(folder, win):
    """The T1-like scan and the brain mask in the job's 1 mm window."""
    t = {}
    for k in ("GM", "WM", "CSF"):
        img = nib.load(Path(folder) / f"tpl-MNI152NLin2009cAsym_res-01_label-{k}_probseg.nii.gz")
        first = [S90.bank_start(n, 1, 192) + int(s) for n, s in zip(GRID, win.start1)] + ORIGIN - img.affine[:3, 3].astype(int)
        vol = np.pad(np.asarray(img.dataobj, np.float32), 40)
        t[k] = vol[tuple(slice(int(a) + 40, int(a) + 40 + int(s)) for a, s in zip(first, win.size1))]
    return 1.0 * t["WM"] + 0.65 * t["GM"] + 0.25 * t["CSF"], (t["WM"] + t["GM"] + t["CSF"] > 0.5).astype(np.float32)


def field(g, shape):
    """One random displacement on the 2 mm grid, in mm: (3, X, Y, Z)."""
    out = torch.zeros((3, *shape), device=DEVICE)
    for sd, sigma in BENDS:
        r = int(np.ceil(3 * sigma / 2))
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=DEVICE) * 2 / sigma) ** 2)
        k = k / k.square().sum().sqrt()  # smoothed white noise keeps an SD of 1
        v = torch.randn((3, 1, *shape), generator=g, device=DEVICE)
        for ax in range(3):
            sh = [1, 1, 1, 1, 1]
            sh[2 + ax] = len(k)
            v = F.conv3d(v, k.view(sh), padding=[r if a == ax else 0 for a in range(3)])
        out += sd * v[:, 0]
    return out


def size_change(u):
    """The log-Jacobian of x -> x + u(x) on the 2 mm grid."""
    d = torch.stack([torch.stack(torch.gradient(u[i], spacing=2.0)) for i in range(3)])
    d = d.permute(2, 3, 4, 0, 1) + torch.eye(3, device=DEVICE)
    return torch.linalg.det(d).clamp_min(0.05).log()


def main(nets, folder, out, people=1000):
    t0 = time.time()
    p = np.load(HERE.parent / "stage212" / "run" / "parcels212.npz")
    labels, domain = p["GEO256"], p["domain"].astype(bool)
    win = SC.Window(labels, domain, (-1, 0, -1), 192, N.STEP, N.SIDES)
    cut = tuple(slice(int(s), int(s + z)) for s, z in zip(win.start, win.size))
    masks = {k: m[cut] for k, m in np.load(HERE.parent / "stage156" / "crops_anat.npz").items() if k in ("MT", "DG")}
    inside = np.where(domain, labels, -1)[cut]
    left = (np.arange(96) < 48)[cut[0]][:, None, None]
    parts = {}
    for b, k in BOXES.items():
        own = np.broadcast_to(left if np.argwhere(labels == b)[:, 0].mean() < 48 else ~left, inside.shape)
        parts[b] = {"in the box": masks[k] & own & (inside == b), "same side, outside": masks[k] & own & (inside != b),
                    "other side": masks[k] & ~own}
    scan, brain = template(folder, win)
    print(f"template: {scan.shape}, brain {brain.mean():.2f} of the window; " + "; ".join(
        f"box {b}: " + ", ".join(f"{k} {int(m.sum())} voxels" for k, m in v.items()) for b, v in parts.items()), flush=True)
    stack = torch.from_numpy(np.stack([scan, brain])).to(DEVICE)[None]
    size = torch.tensor(stack.shape[2:], device=DEVICE, dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(*[torch.arange(int(s), device=DEVICE, dtype=torch.float32) for s in size], indexing="ij"))
    loaded = {n: N.load(nets, n, DEVICE) for n in SC.ORDER}
    at = {(lv, b): torch.from_numpy(win.kept[lv][win.box[lv] == b]).to(DEVICE) for lv in N.SIDES for b in BOXES}
    own2 = {b: torch.from_numpy(np.flatnonzero(inside == b)).to(DEVICE) for b in BOXES}
    feats, targets = {}, {b: {k: np.zeros(people) for k in v} for b, v in parts.items()}
    sel = {b: {k: torch.from_numpy(m).to(DEVICE) for k, m in v.items()} for b, v in parts.items()}

    def put(key, i, v):
        v = v.float().cpu().numpy().ravel()
        feats.setdefault(key, np.empty((people, len(v)), np.float32))[i] = v

    g = torch.Generator(DEVICE).manual_seed(SEED)
    for i in range(people):
        u = field(g, inside.shape)
        j = size_change(u)
        for b, v in sel.items():
            for k, m in v.items():
                targets[b][k][i] = float(j[m].mean())
        where = grid + F.interpolate(u[None], scale_factor=2, mode="trilinear", align_corners=False)[0]
        unit = ((2 * where + 1) / size.view(3, 1, 1, 1) - 1).permute(1, 2, 3, 0).flip(-1)
        bent = F.grid_sample(stack, unit[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
        x = bent[0] + NOISE * torch.randn(bent[0].shape, generator=g, device=DEVICE)
        tissue = bent[1] > 0.5
        x = torch.where(tissue, (x - x[tissue].mean()) / x[tissue].std(), 0.0)
        two = F.avg_pool3d(x[None, None], 2)[0, 0].flatten()
        for b in BOXES:
            put(("T1", "2mm", b), i, two[own2[b]])
        x = x.cpu().numpy()
        ready = {k: torch.from_numpy(N.prepared(x, k)).to(DEVICE) for k in ("anatomix", "resenc")}
        for n, net in loaded.items():
            for lv, m in N.maps(net, N.KIND[n], ready[N.KIND[n]]).items():
                for b in BOXES:
                    put((n, lv, b), i, m.flatten(1)[:, at[(lv, b)]])
        if i in (0, 9, 99) or (i + 1) % 250 == 0:
            print(f"{i + 1} scans ({time.time() - t0:.0f} s)", flush=True)
    rep = {"people": people, "bends": BENDS, "noise": NOISE, "reads": {}, "targets_r": {}}
    for b, v in targets.items():
        y = np.column_stack(list(v.values()))
        rep["targets_r"][str(b)] = np.corrcoef(y.T).round(3).tolist()
        print(f"box {b}: the targets' correlations (in, same side, other side) {rep['targets_r'][str(b)]}; SD {y.std(0).round(3).tolist()}")
        for (n, lv, bb), f in feats.items():
            if bb != b:
                continue
            c, kept = SC.components(f, f)
            t, pred, _ = S12.fast_reads(c, y)
            r2 = 1 - ((t - pred) ** 2).mean(0) / t.var(0)
            rep["reads"][f"{b}|{n}|{lv}"] = dict(zip(v, r2.round(4).tolist()), kept=round(kept, 3))
            print(f"box {b} {n:13s} {lv}: " + ", ".join(f"{k} {a:+.3f}" for k, a in zip(v, r2)) + f" (64 components keep {kept:.0%})",
                  flush=True)
    rep["seconds"] = round(time.time() - t0)
    Path(out).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"reach252 DONE ({rep['seconds']} s)")


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(a) for a in sys.argv[4:5]))
