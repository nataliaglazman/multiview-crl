"""Stage 392's made-up scans (no real person), after stage 330's standin330.py: six strong factors and a faint one shared by both scan types, anatomy of one's own shared by both, noise. Each strong factor also shows in two more images in a curved way (its cosine and sine), which a straight-line fit does not take out. The made-up first
code holds the six strong factors, not the faint one, and knows its training people by heart: 26 of its directions are numbers of a training person's own, the same for both scans; for new people they are chance.
    python world392.py ADNI TRAIN VAL TEST gPP...        the banks, stage 330's cuts of those regions, code and curve files
    python world392.py found ADNI OUT gPP...             does the second network hold the faint factor?"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "stage330"))
import peel392 as E  # noqa: E402
import standin330 as T  # noqa: E402
import window330 as W  # noqa: E402


def make(adni, counts, regions):
    adni, rng, brain = Path(adni), np.random.default_rng(392), T.head()
    strong = np.stack([T.smooth(rng) for _ in range(6)])
    faint = np.stack([T.smooth(rng) for _ in range(1)])
    bent = np.stack([T.smooth(rng) for _ in range(12)])
    n, back = sum(counts), tuple(-o for o in W.OFFSETS)
    z, f, by_heart = rng.standard_normal((n, 6)).astype(np.float32), rng.standard_normal((n, 1)).astype(np.float32), rng.standard_normal((2, n, 26))
    by_heart[1, : counts[0]] = by_heart[0, : counts[0]]
    mix = np.linalg.qr(rng.standard_normal((32, 32)))[0]
    code = np.stack([np.hstack([z + 0.1 * rng.standard_normal((n, 6)), h]) @ mix for h in by_heart])
    ids, where = np.array([f"made-up-{i:04d}" for i in range(n)], dtype=object), np.split(np.arange(n), np.cumsum(counts)[:-1])
    for name in ("bank_n4_192", "bank_n4_96"):
        (adni / name).mkdir(parents=True, exist_ok=True)
        (adni / name / "bank_meta.json").write_text(json.dumps({"made": "world392.py"}))
    cuts = adni / "stage330/boxes"
    for d in (cuts, adni / "stage330/exports", adni / "stage330/curves", adni / "stage330/joined"):
        d.mkdir(parents=True, exist_ok=True)
    masks = {g: W.region_mask(16, g)[1] for g in regions}
    for s, rows in zip(E.SPLITS, where):
        files = {(b, v): np.lib.format.open_memmap(adni / b / f"{s}_{v}.npy", "w+", np.float16, (len(rows), r, r, r)) for b, r in (("bank_n4_192", 192), ("bank_n4_96", 96)) for v in E.VIEWS}
        for i, k in enumerate(rows):
            shared = np.tensordot(z[k], strong, 1) + 0.6 * np.tensordot(np.r_[np.cos(1.5 * z[k]), np.sin(1.5 * z[k])], bent, 1) + 0.6 * np.tensordot(f[k], faint, 1) + 0.5 * T.smooth(rng)
            for v, sign in (("t1", 1), ("flair", -1)):
                x = T.zscore(sign * shared + 0.7 * rng.standard_normal((192,) * 3, dtype=np.float32), brain)
                means = W.block_means(np.roll(x, back, axis=(0, 1, 2)))
                files["bank_n4_192", v][i], files["bank_n4_96", v][i] = x, T.zscore(means, means != 0)
        for x in files.values():
            x.flush()
        for b in ("bank_n4_192", "bank_n4_96"):
            np.save(adni / b / f"{s}_ids.npy", ids[rows])
        for g, mask in masks.items():
            box = W.box_of(mask)
            for v in E.VIEWS:
                np.save(W.cut_file(cuts, 16, g, s, v), np.where(mask[box], np.array(files["bank_n4_192", v][(slice(None), *box)]), np.float16(0)))
    saved = {f"ids_{s}": ids[r].astype(str) for s, r in zip(E.SPLITS, where)}
    for g in regions:
        (adni / f"stage330/curves/F16_{g}_s42.json").write_text(json.dumps({"stop": 100}))
        np.savez(adni / f"stage330/exports/{E.FIRST.format(g=g)}_step00100.npz", **saved, **{f"code_{s}": code[:, r] for s, r in zip(E.SPLITS, where)})
    np.savez(adni / "stage330/joined/F16_s42.npz", **saved, **{f"code_{s}": np.tile(code[:, r], (1, 1, 16)) for s, r in zip(E.SPLITS, where)})
    np.savez(adni / "stage330/factors.npz", strong=z, faint=f, by_heart=by_heart, counts=counts)
    (adni / "stage330/DONE_cut").write_text("made up\n")
    print("WORLD", counts, regions)


def r2(x, y, fit, new):
    """Straight line, ridge chosen by leaving one out."""
    from sklearn.linear_model import RidgeCV

    m, s = x[fit].mean(0), x[fit].std(0) + 1e-9
    p = RidgeCV(alphas=np.logspace(-2, 4, 13)).fit((x[fit] - m) / s, y[fit]).predict((x[new] - m) / s).reshape(y[new].shape)
    return float(1 - ((y[new] - p) ** 2).sum() / ((y[new] - y[fit].mean(0)) ** 2).sum())


def found(adni, out, regions):
    adni, out = Path(adni), Path(out)
    with np.load(adni / "stage330/factors.npz") as d:
        faint, n = d["faint"], np.cumsum(d["counts"])
    for g in regions:
        a = E.first_code(adni, g)
        of = lambda f: np.concatenate([np.load(f)[f"code_{s}"] for s in E.SPLITS], axis=1)
        stop = json.loads((out / f"curves/F16_{g}_s1.json").read_text())["stop"]
        run = str(out / f"exports/adni_n4_192_F16_{g}_left392_imix_codebatch_predict0_c32_16k_j3_aeenc_scanonly_s1_step{{:05d}}.npz")
        for name, x in (("first code", np.concatenate([a[s] for s in E.SPLITS], axis=1)), ("second, untrained", of(run.format(0))), (f"second, step {stop}", of(run.format(stop)))):
            print(f"{g} {name}: faint factor in new people, T1 {r2(x[0], faint, np.arange(n[0]), np.arange(n[0], n[2])):.2f}, FLAIR {r2(x[1], faint, np.arange(n[0]), np.arange(n[0], n[2])):.2f}")


if __name__ == "__main__":
    what, *a = sys.argv[1:]
    {"found": lambda: found(a[0], a[1], a[2:])}.get(what, lambda: make(what, list(map(int, a[:3])), a[3:]))()
