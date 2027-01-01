"""Stage 376, triple check (after the result, read-only): both main numbers and the claims of the report from the saved group-level parts, by new code that imports nothing from the study.
python check376.py FOLDER"""
import json, sys
from pathlib import Path
import numpy as np
S = Path(sys.argv[1]); info = json.load(open(Path(__file__).parent.parent / "stage371/measures371.json"))["measures"]
names = [m["name"] for m in info]; what = {m["name"]: m["what"] for m in info}
def load(k, how, key="bias", way=2):
    got = {}
    for i in range(18):
        with np.load(S / f"parts/bias_{k}_{how}_{i}.npz") as d:
            assert int(d["held"]) == 272 and list(d["ways"]) == ["as now", "same settings", "a tenth", "a hundredth"]
            for j, n in enumerate(d["names"].astype(str)):
                assert n not in got
                got[n] = d["bias"][:, way, :, j] if key == "bias" else 1 - d["unread"][:, :, j] if key == "read" else d["price"][None, :, j] if key == "price" else d["spread"][:, way, j][:, None]
    return np.stack([got[n] for n in names], -1)  # runs, 1001, 253
one = lambda k, **a: (load(k, "T1", **a) + load(k, "FLAIR", **a)) / 2
get = {"one": one, "both": lambda k, **a: load(k, "side", **a)}
fam = np.array([{"SV": 0, "SA": 1, "CV": 2, "TA": 3}[n[-2:]] for n in names]); count = np.bincount(fam); print("families", count)
W = 1 / (4 * count[fam])
q = lambda g: f"{g[0]:+.4f} [{np.quantile(g[1:], .025):+.4f}, {np.quantile(g[1:], .975):+.4f}]"
r = np.random.default_rng(99); pick = r.integers(0, 3, (1000, 3)); pick2 = r.integers(0, 3, (1000, 3)); rows = np.arange(1, 1001)[:, None]
def drawn(x, p, f): return np.r_[f(x[:, 0]), f(x[p, rows], axis=1)]
mtl = set("ST29SV ST88SV ST12SV ST71SV ST24CV ST24TA ST83CV ST83TA ST44CV ST44TA ST103CV ST103TA".split()); inside = np.array([n in mtl for n in names])
for s in ("one", "both"):
    print(f"\n===== {s}")
    A, B = get[s]("FF"), get[s]("FS"); a, b = A @ W, B @ W
    print("middle run, people and runs drawn (other draws):", q(drawn(a, pick, np.median) - drawn(b, pick, np.median)))
    print("runs drawn apart for the two codes:             ", q(drawn(a, pick, np.median) - drawn(b, pick2, np.median)))
    print("mean of the runs, runs drawn apart:             ", q(drawn(a, pick, np.mean) - drawn(b, pick2, np.mean)))
    print("people only, middle:                            ", q(np.median(a, 0) - np.median(b, 0)))
    print("best against worst run pairing:                  %.4f to %.4f" % (a[:, 0].min() - b[:, 0].max(), a[:, 0].max() - b[:, 0].min()))
    for w, t in ((0, "usual"), (1, "same settings"), (2, "a tenth"), (3, "a hundredth")):
        print(f"  {t:14s}", q((get[s]("FF", way=w).mean(0) - get[s]("FS", way=w).mean(0)) @ W), "bias left FF %.3f FS %.3f" % ((get[s]("FF", way=w).mean(0)[0] @ W), (get[s]("FS", way=w).mean(0)[0] @ W)))
    g = A.mean(0) - B.mean(0)  # 1001, 253
    print("size of the bias, sign ignored:", q((np.abs(A.mean(0)) - np.abs(B.mean(0))) @ W), "; measures with bias below 0:", int((B.mean(0)[0] < 0).sum()), int((A.mean(0)[0] < 0).sum()))
    print("median measure:", round(float(np.median(g[0])), 4), " without the 12 medial temporal:", q(g[:, ~inside] @ (W[~inside] / W[~inside].sum())), " the 12:", q(g[:, inside].mean(1)))
    lo, hi = np.quantile(g[1:], .025, 0), np.quantile(g[1:], .975, 0)
    print("measures: gain above 0 %d; at least .02 %d (interval above 0: %d); at most -.02 %d (interval below 0: %d)" % ((g[0] > 0).sum(), (g[0] >= .02).sum(), ((g[0] >= .02) & (lo > 0)).sum(), (g[0] <= -.02).sum(), ((g[0] <= -.02) & (hi < 0)).sum()))
    good = np.where((g[0] >= .02) & (lo > 0))[0]; print("  of those outside the 12:", int((~inside[good]).sum()))
    for j in np.argsort(-g[0])[:22]: print(f"   {what[names[j]]:34s}{names[j]:9s}{q(g[:, j])} {'MTL' if inside[j] else ''}")
    print("  worst:", "; ".join(f"{what[names[j]]} {names[j][-2:]} {g[0, j]:+.3f}" for j in np.argsort(g[0])[:8]))
    p = get[s]("F", key="price")[0]; ra, rb = get[s]("FF", key="read").mean(0), get[s]("FS", key="read").mean(0)
    print("reading gain", q((rb - ra) @ W), " corr of bias gain and reading gain over measures %.2f" % np.corrcoef(g[0], (rb - ra)[0])[0, 1])
    sp = get[s]("FF", key="spread").mean(0)[0]; print("noise from 100 studies, if the codes' errors did not cancel at all: %.4f on the mean" % np.sqrt(2 * ((sp / 10) ** 2 * W**2).sum()))
    V = get[s]("FV"); h = A.mean(0) - V.mean(0); print("PUBLIC over second copy:", q(h @ W), "; three draws apart:", q(drawn(a, pick, np.mean) - drawn(V @ W, pick2, np.mean)), "; measures above 0:", int((h[0] > 0).sum()), "; usual", q((get[s]("FF", way=0).mean(0) - get[s]("FV", way=0).mean(0)) @ W))
    print("   public over small:", q((B.mean(0) - V.mean(0)) @ W), "; per run", [round(float(x), 4) for x in (B - V)[:, 0] @ W], " best measures:", "; ".join(f"{what[names[j]]} {names[j][-2:]} {h[0, j]:+.3f}" for j in np.argsort(-h[0])[:8]))
