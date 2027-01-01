"""Stage 439, before any network: what failed, and which prepared scans look unlike the ADNI scans. Counts, and the names of public scans only.   python look439.py"""
import csv
import json

import numpy as np

from prep439 import R, name_of

L = R / "local"


def main():
    todo, there = list(csv.DictReader(open(R / "scans.csv"))), {}
    for r in todo:
        f = R / "prep" / f"{name_of(r)}.npz"
        if f.exists():
            there[name_of(r)] = r
    print(f"{len(there)} of {len(todo)} scans prepared; missing: {[name_of(r) for r in todo if name_of(r) not in there]}")
    odd, table = {}, {}
    for v in ("t1", "flair"):
        done = np.load(L / f"done_{v}.npy")
        a = np.load(L / f"scan_{v}.npy", mmap_mode="r")[:200][done[:200]].astype(np.float32)
        mean, brain = a.mean(0), (a != 0).mean(0) > 0.5
        like = lambda x: float(np.corrcoef(x[brain], mean[brain])[0, 1])
        # each number's normal range is that of the first 200 ADNI scans, widened: young brains are larger and have smaller ventricles
        number = lambda x: dict(share=float((x != 0).mean()), spread=float(x[x != 0].std()), top=float(np.percentile(x[x != 0], 99)), like=like(x), best_flipped=max(like(np.flip(x, k)) for k in (1, 2)), cut=float((x[0] != 0).mean() + (x[-1] != 0).mean() + (x[:, 0] != 0).mean() + (x[:, -1] != 0).mean() + (x[..., -1] != 0).mean()))
        ref = [number(x) for x in a]
        got = {k: number(np.load(R / "prep" / f"{k}.npz")["x"].astype(np.float32)) for k, r in there.items() if r["view"] == v}
        for q in ref[0]:
            m, s = np.mean([x[q] for x in ref]), np.std([x[q] for x in ref])
            y = {k: (x[q] - m) / (s + 1e-9) for k, x in got.items()}
            table[f"{v} {q}"] = (round(m, 3), round(float(np.mean([x[q] for x in got.values()])), 3), round(min(y.values()), 1), round(max(y.values()), 1))
            if q in ("share", "spread", "top"):
                for k, z in y.items():
                    if abs(z) > 5:
                        odd.setdefault(k, []).append(f"{q} {z:+.1f} SD")
        for k, x in got.items():
            if x["best_flipped"] >= x["like"]:
                odd.setdefault(k, []).append("more like a flipped brain")
            if x["like"] < 0.5:
                odd.setdefault(k, []).append(f"likeness {x['like']:.2f}")
    print("number: ADNI mean, public mean, lowest and highest in ADNI SDs")
    for k, t in table.items():
        print(f"  {k}: {t}")
    print(f"{len(odd)} scans look odd:")
    for k, why in sorted(odd.items()):
        print("  ", k, "; ".join(why))
    (R / "odd.json").write_text(json.dumps(odd, indent=1))


if __name__ == "__main__":
    main()
