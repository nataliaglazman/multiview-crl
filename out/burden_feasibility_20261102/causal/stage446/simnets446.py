"""Stage 446, arm 1, added after its result was read (described only): the same graphs at .05, kept for each network, so that contrastive and autoencoder can be compared with an interval over networks.   python simnets446.py OUT.json"""
import json, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.stats import ttest_ind
import sim446 as S


def one(n):
    import sim446 as S
    S.ALPHAS = np.array([.05, .05])
    return S.one(n)


if __name__ == "__main__":
    got = {n: r for n, *r in Parallel(n_jobs=10)(delayed(one)(n) for k in S.KINDS.values() for n in k)}
    true = got[S.MAIN[0]][1]
    out = {"note": "looked at after the rule's result; false links and true links a graph at .05, mean of each network's 20 graphs"}
    for i, size in enumerate(S.SIZES):
        for w in ("one scan", "average of both", "both codes, one reader", "across scans"):
            js = [S.WAYS.index(x) for x in ([w] if w in S.WAYS else S.PLAIN[:2])]
            v = {k: {q: [round(float(got[n][0][i, js, -1][..., m].sum(-1).mean()), 3) for n in ns] for q, m in (("true links found", true), ("false links", ~true))} for k, ns in S.KINDS.items()}
            r = out[f"{size} people, {w}"] = {"each network": v}
            for other in ("autoencoder with shifts", "older autoencoder"):
                for q in ("true links found", "false links"):
                    a, b = v["contrastive"][q], v[other][q]
                    c = ttest_ind(a, b, equal_var=False).confidence_interval()
                    r[f"contrastive - {other}, {q}"] = [round(float(np.mean(a) - np.mean(b)), 2), round(float(c.low), 2), round(float(c.high), 2)]
    pairs = [f"{a}-{b}" for a, b in S.PAIRS]
    names = ["brain", "ventricle", "burden", "thickness", "temporal", "lr", "sulcal"]
    j = [S.WAYS.index(x) for x in S.PLAIN[:2]]
    out["share of graphs with each link, 500 people, one scan"] = {**{k: {f"{names[a]} - {names[b]}": round(float(np.mean([got[n][0][0, j, -1][..., q].mean() for n in ns])), 3) for q, (a, b) in enumerate(S.PAIRS)} for k, ns in S.KINDS.items()},
        "true factors": {f"{names[a]} - {names[b]}": round(float(got[S.MAIN[0]][0][0, -1, -1][..., q].mean()), 3) for q, (a, b) in enumerate(S.PAIRS)}, "true": {f"{names[a]} - {names[b]}": bool(true[q]) for q, (a, b) in enumerate(S.PAIRS)}}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
