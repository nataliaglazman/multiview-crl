"""Stage 423, the job without a graphics card (rules: causal/stage423/RULES.md). Nothing is trained.

  python read423.py arms O --adni A --jobs J       # gates R1, R2; all readings
  python read423.py result O --adni A              # draws.npz, result.json, rule.txt: the answer
  python read423.py bias O --adni A --jobs J       # described: bias left, gate B1
  python read423.py biasresult O --adni A

Reader, folds, people, measures and resamples are stage 406's; one code is read by stage 420's program (read420.py, imported). All codes 512 numbers a scan, step 20,000.
Names: way and seed; ll trained and read on lined-up scans, lc trained lined up and read on current, cl the reverse, cc trained and read on the current scans (stage 333). Files with one row a person stay in O.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

SEEDS, HOWS, MAIN, OWN, f3 = P.SEEDS, P.HOWS, P.MAIN, P.OWN, B.f3
LINE = .014
FILES = {"ll": "stage423/exports/lined_on_lined_s{}.npz", "lc": "stage423/exports/lined_on_current_s{}.npz", "cl": "stage423/exports/current_on_lined_s{}.npz",
         "cc": "stage333/exports/adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{}_step20000.npz"}
NAMES = [f"{w}{s}" for w in FILES for s in SEEDS]


def over(x):
    """(pairs, 1 + 1000) -> value and interval; people and pairs drawn again (stage 406)."""
    return X.ends(X.over_pairs(x))


def codes(O, A):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    instead = json.loads((O / "instead.json").read_text()) if (O / "instead.json").exists() else {}  # a rehearsal with saved codes
    for s in SEEDS:
        got = {}
        for w in FILES:
            f = A / instead.get(f"{w}{s}", FILES[w].format(s))
            x, ids = Q.code_file(f)
            if x.shape != (2, len(who), 512) or not np.isfinite(x).all() or not np.array_equal(np.concatenate(ids), who) or json.loads(str(np.load(f)["meta"]))["step"] != 20000:
                raise SystemExit(f"R1 FAILS: {w}{s} is not the expected code")
            got[w] = x
            B.put(O / f"{w}{s}.npz", code=x)
        if not instead:  # T1 is the same in both sets, FLAIR is not
            for a, b in ("ll", "lc"), ("cl", "cc"):
                t1, fl = (np.abs(got[a][v] - got[b][v]).max() / got[b][v].std() for v in range(2))
                if not (t1 <= 1e-2 and fl > 1e-2):
                    raise SystemExit(f"R1 FAILS: seed {s}: T1 codes differ by {t1:.1e} between {a} and {b}, FLAIR codes by {fl:.1e}")
                print(f"seed {s}: {a} against {b}: T1 codes {t1:.1e} of a spread apart, FLAIR codes {fl:.1e}")


def arms(a):
    O, A = a.o, a.adni
    codes(O, A)
    B.go(a, [(B.read, O, [f"cc{s}"], HOWS, True) for s in SEEDS])
    far = max(float(np.abs(np.load(O / f"parts/cc{s}.npz")["side"] - np.load(A / f"stage415/parts/se{s}.npz")["side"]).max()) for s in SEEDS)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 415 of a measure in a resample": far, "passes": far <= X.KEEP}))
    if not far <= X.KEEP:
        raise SystemExit(f"R2 FAILS: stage 415's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in NAMES])
    print(f"ARMS {len(NAMES)}, gate R2 {far:.1e}", flush=True)


def word(d):
    return "RAISES" if d[0] >= LINE and d[1] > 0 else "LOWERS" if d[0] <= -LINE and d[2] < 0 else "CAN'T TELL"


def result(a):
    O, (groups, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    for label, v in json.loads((Path(__file__).parent / "sizes422.json").read_text()).items():
        groups.append(label)
        w = np.c_[w, np.r_[v, np.zeros(12)]]
    at = groups.index(MAIN)
    x = {f"{k}_{how}": B.table(O, [f"{k}{s}" for s in SEEDS], w, how) for k in FILES for how in HOWS}  # (3, 1001, groups)
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(groups), seeds=np.array(SEEDS), **x)
    table = lambda v: {g: over(v[:, :, i]) for i, g in enumerate(groups)} | {"pairs": v[:, 0, at].tolist()}
    out = {"gate": json.loads((O / "gate.json").read_text()), "line": LINE, "arms": {k: table(v) for k, v in x.items()}, "differences": {}}
    for how in HOWS:
        v = {q: x[f"{q}_{how}"] for q in FILES}
        out["differences"] |= {f"{how}; {t}": table(z) for t, z in {
            "lined up minus current": v["ll"] - v["cc"], "training on lined-up scans, read lined up": v["ll"] - v["cl"], "training on lined-up scans, read on current": v["lc"] - v["cc"],
            "reading lined-up scans, old network": v["cl"] - v["cc"]}.items()}
    d = out["differences"]["side; lined up minus current"]
    out["answer"] = {"D": d[MAIN], "pairs": d["pairs"], "word": word(d[MAIN])}
    shown = [MAIN, "small structures", "large structures", "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", OWN, "hippocampus volume, left and right", "lesion load"]
    row = lambda v: " ".join(f"{q:+.4f}" for q in v)
    text = [f"THE ANSWER: {out['answer']['word']}: {f3(d[MAIN])}, line {LINE}, pairs {row(d['pairs'])}", "", "ARMS: " + "; ".join(groups)]
    text += [f"  {k:9s} " + " ".join(f"{v[q][0]:.3f}" for q in groups) + "  copies " + " ".join(f"{q:.4f}" for q in v["pairs"]) for k, v in out["arms"].items()]
    text += ["", "DIFFERENCES"] + [f"  {k}: " + "; ".join(f"{q} {f3(v[q])}" for q in shown) + f"; pairs {row(v['pairs'])}" for k, v in out["differences"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text) + "\nRESULT " + out["answer"]["word"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    k, wide, _ = X.products(a.adni / "stage406", "code_c42")
    B.put(a.o / "bias_run/local/gram_again.npz", **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    B.go(a, [(X.bias_one, a.o, n) for n in ("again", *NAMES)])
    print("BIAS", 1 + len(NAMES), flush=True)


def biasresult(a):
    O, g = a.o, Q.groups()
    groups, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in ("again", *NAMES)}
    far = float(np.abs(raw["again"]["bias"] - np.load(a.adni / "stage406/bias_run/bias/code_c42_0_side.npz")["bias"]).max())
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - raw["again"]["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 406's bias does not come out again ({far:.1e}), or the studies differ")
    x, at = {f"{k}_{key}": np.stack([raw[f"{k}{s}"][key] @ w for s in SEEDS]) for k in FILES for key in ("bias", "usual")}, groups.index(MAIN)
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit("B2 FAILS: not finite")
    out = {"gate B1, largest distance to stage 406": far, "nothing adjusted": float(raw["again"]["price"][0] @ w[:, at]), "arms": {k: over(v[:, :, at]) for k, v in x.items()}, "less bias": {}}
    text = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: lined-up scans leave less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        z = (x[f"cc_{key}"] - x[f"ll_{key}"])[:, :, at]
        out["less bias"][label] = {"all": over(z), "pairs": z[:, 0].tolist()}
        text.append(f"  {label}: {f3(over(z))}; pairs " + " ".join(f"{q:+.4f}" for q in z[:, 0]))
    text += [f"  {k}: {f3(v)}" for k, v in out["arms"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read423 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
