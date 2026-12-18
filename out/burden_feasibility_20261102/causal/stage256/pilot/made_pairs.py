"""Pilot for the SimCLR two-view stage (made-up scans; no ADNI data): T1-like and FLAIR-like scans of made-up people from
the public MNI tissue maps, through the frozen SimCLR encoder; its 4 mm channels averaged over each of the 256 boxes.
Both scans of a person share one random bending of the anatomy. Each scan has its own small shift (the bank registers T1
and FLAIR apart), its own smooth brightness field and its own noise.

    python made_pairs.py STAGE252_DIR NETS_DIR TEMPLATE_DIR OUT.npz PEOPLE
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, sys.argv[1])
import reach252 as R  # noqa: E402  (also sets the study's paths)
import nets252 as N  # noqa: E402
import score252 as SC  # noqa: E402

CONTRAST = {"t1": {"WM": 1.0, "GM": 0.65, "CSF": 0.25}, "flair": {"WM": 0.62, "GM": 0.85, "CSF": 0.15}}
NOISE, SHIFT, FIELD = {"t1": 0.04, "flair": 0.07}, 1.0, (0.06, 20.0)


def main(nets, folder, out, people):
    t0 = time.time()
    p = np.load(R.HERE.parent / "stage212" / "run" / "parcels212.npz")
    labels, domain = p["GEO256"], p["domain"].astype(bool)
    win = SC.Window(labels, domain, (-1, 0, -1), 192, N.STEP, N.SIDES)
    inside = np.where(domain, labels, -1)[tuple(slice(int(s), int(s + z)) for s, z in zip(win.start, win.size))]
    keep = {}
    for k in ("GM", "WM", "CSF"):  # the template reader, one tissue at a time
        img = R.nib.load(Path(folder) / f"tpl-MNI152NLin2009cAsym_res-01_label-{k}_probseg.nii.gz")
        first = [R.S90.bank_start(n, 1, 192) + int(s) for n, s in zip(R.GRID, win.start1)] + R.ORIGIN - img.affine[:3, 3].astype(int)
        vol = np.pad(np.asarray(img.dataobj, np.float32), 40)
        keep[k] = vol[tuple(slice(int(a) + 40, int(a) + 40 + int(s)) for a, s in zip(first, win.size1))]
    brain = (keep["GM"] + keep["WM"] + keep["CSF"] > 0.5).astype(np.float32)
    stack = torch.from_numpy(np.stack([sum(c[k] * keep[k] for k in keep) for c in CONTRAST.values()] + [brain])).cuda()[None]
    size = torch.tensor(stack.shape[2:], device="cuda", dtype=torch.float32)
    grid = torch.stack(torch.meshgrid(*[torch.arange(int(s), device="cuda", dtype=torch.float32) for s in size], indexing="ij"))
    net = N.load(nets, "simclr", "cuda")
    cells = torch.from_numpy(win.kept["4mm"]).cuda()
    box = torch.from_numpy(win.box["4mm"]).cuda()
    count = torch.bincount(box, minlength=256).float()
    lab2 = torch.from_numpy(inside.astype(np.int64)).cuda()
    ok = lab2 >= 0
    n2 = torch.bincount(lab2[ok], minlength=256).float()
    feats = {v: np.empty((people, 256, 128), np.float16) for v in CONTRAST}
    sizes = np.empty((people, 256), np.float32)
    g = torch.Generator("cuda").manual_seed(256)
    for i in range(people):
        u = R.field(g, inside.shape)
        sizes[i] = (torch.zeros(256, device="cuda").index_add_(0, lab2[ok], R.size_change(u)[ok].float()) / n2).cpu().numpy()
        bend = grid + F.interpolate(u[None], scale_factor=2, mode="trilinear", align_corners=False)[0]
        for c, v in enumerate(CONTRAST):
            where = bend + SHIFT * torch.randn((3, 1, 1, 1), generator=g, device="cuda")
            unit = ((2 * where + 1) / size.view(3, 1, 1, 1) - 1).permute(1, 2, 3, 0).flip(-1)
            bent = F.grid_sample(stack[:, [c, 2]], unit[None], mode="bilinear", padding_mode="zeros", align_corners=False)[0]
            low = torch.randn((1, 1, 8, 10, 8), generator=g, device="cuda")
            gain = 1 + FIELD[0] * F.interpolate(low, size=bent.shape[1:], mode="trilinear", align_corners=False)[0, 0]
            x = bent[0] * gain + NOISE[v] * torch.randn(bent[0].shape, generator=g, device="cuda")
            tissue = bent[1] > 0.5
            x = torch.where(tissue, (x - x[tissue].mean()) / x[tissue].std(), 0.0).cpu().numpy()
            m = N.maps(net, "resenc", torch.from_numpy(N.prepared(x, "resenc")).cuda())["4mm"].flatten(1)[:, cells]
            feats[v][i] = (torch.zeros((128, 256), device="cuda").index_add_(1, box, m) / count).T.half().cpu().numpy()
        if i in (0, 9, 99) or (i + 1) % 300 == 0:
            print(f"{i + 1} people ({time.time() - t0:.0f} s)", flush=True)
    np.savez(out, sizes=sizes, **feats)
    print(f"made_pairs DONE ({time.time() - t0:.0f} s)")


main(sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]))
