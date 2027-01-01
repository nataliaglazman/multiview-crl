"""Stage 409's trial: made-up people, scans of the real size, randomly filled networks.   python mock409.py ADNI N_TRAIN N_VAL N_TEST BANK
BANK: stage 302's simulated brains (64 voxels a side), padded to 96, with 32 smooth drawn spots; or "noise", the first trial's scans."""
import sys
from pathlib import Path

import numpy as np
import torch

import layers409 as L
import score305
import spots355
from code_to_code import fold_list
from core281 import cross_predict

adni, sizes = Path(sys.argv[1]), [int(x) for x in sys.argv[2:5]]
n, m, rng = sizes[0], sum(sizes), np.random.default_rng(0)
ids = np.array([f"P{i:05d}" for i in range(m)])
cut = np.split(ids, np.cumsum(sizes)[:2])
for b in ("bank_n4_96", "bank_n4_192", "stage355/bank_spots32", "stage355/bank_spots32x4"):
    (adni / b).mkdir(parents=True)
    for s, i in zip(L.SPLITS, cut):
        np.save(adni / b / f"{s}_ids.npy", i)
(adni / "bank_n4_64").mkdir()
(adni / "bank_n4_64/manifest.csv").write_text("subject,mask_ml_t1\n" + "\n".join(f"{i},{1400 + 120 * x:.3f}" for i, x in zip(ids, rng.standard_normal(m))) + "\n")
_, volume, own, value = spots355.people_of(adni)
g = np.arange(96) - 47.5
brains = None if sys.argv[5] == "noise" else {v: np.load(Path(sys.argv[5]) / {"t1": "train_t1_04.npy", "flair": "train_flair.npy"}[v], mmap_mode="r") for v in L.VIEWS}
bump = np.exp(-sum(q ** 2 for q in np.meshgrid(*[np.arange(-3, 4)] * 3)) / 4.).astype(np.float32)
ball = (g[:, None, None] / 40) ** 2 + (g[None, :, None] / 44) ** 2 + (g[None, None] / 38) ** 2 < 1
places = [tuple(p) for p in rng.integers(30, 64, (32, 3))]
low = rng.standard_normal((20, 6, 6, 6)).astype(np.float32)
low = np.stack([np.kron(x, np.ones((16, 16, 16), np.float32)) for x in low])   # folds that people share
for c, times in (("32", 1), ("32x4", 4)):
    for v, view in enumerate(L.VIEWS):
        start = 0
        for s, k in zip(L.SPLITS, sizes):
            out = np.empty((k, 96, 96, 96), np.float16)
            for i in range(k):
                if brains is not None:   # empty background, smooth inside: like scans
                    x = np.pad(np.asarray(brains[view][start + i], np.float32), 16)
                    brain = x != 0
                    for p in places:
                        x[tuple(slice(q - 3, q + 4) for q in p)] += (.1, .4)[v] * times * value[start + i] * bump
                    out[i] = np.where(brain, x, 0)
                    continue
                r = np.random.default_rng([v, start + i])
                x = np.tensordot(np.random.default_rng([9, start + i]).standard_normal(20), low, 1) * .3 + r.standard_normal((96,) * 3, np.float32) * .3
                for p in places:
                    x[tuple(slice(q - 2, q + 2) for q in p)] += (.05, .8)[v] * times * value[start + i]
                out[i] = np.where(ball, x, 0)
            np.save(adni / f"stage355/bank_spots{c}/{s}_{view}.npy", out)
            start += k
for c in L.STRENGTHS:
    scans = L.bank(adni, c)
    for s in L.SEEDS:
        done = {}
        for kind in ("start", "con", "ae"):
            path, saved, part, row = L.files(adni, kind, c, s)
            path.parent.mkdir(parents=True), saved.parent.mkdir(exist_ok=True), part.parent.mkdir(exist_ok=True)
            torch.manual_seed(s + 100 * ("start", "con", "ae").index(kind))
            nets = [L.network(96) for _ in range(2)]
            state = {f"{p}{k}": t for p, net in zip(("encoder.net.", "encoder_v1.net."), nets) for k, t in net.state_dict().items()}
            torch.save({"model": {"content_mask": torch.ones(1), **state}, "step": 0 if kind == "start" else 20000}, path)
            code = np.stack([np.concatenate([net(torch.from_numpy(x[i:i + 16]).float()[:, None]).detach().numpy() for i in range(0, m, 16)]) for net, x in zip(nets, scans)])
            np.savez(saved, **{f"code_{q}": x for q, x in zip(L.SPLITS, np.split(code, np.cumsum(sizes)[:2], axis=1))}, **{f"ids_{q}": i for q, i in zip(L.SPLITS, cut)})
            r = []
            for x in code:   # stage 364's own reader, from the numbers
                p = np.asarray(cross_predict(np.c_[x, volume], own[:, None], fold_list(m), score305.predict_blocks(513))[1]["kernel"])[:, 0]
                r.append([1 - ((own[n:] - p[n:]) ** 2).mean() / own[n:].var()])
            done[kind] = r
        for kind in ("con", "ae"):
            np.savez(L.files(adni, kind, c, s)[2], steps=[0, 20000], r=np.array([done["start"], done[kind]]))
        print(c, s, {k: np.round(r, 2).ravel().tolist() for k, r in done.items()}, flush=True)
print("WORLD DONE")
