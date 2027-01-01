"""Stage 422 part B, the job without a graphics card (rules: causal/stage422/RULES.md). Nothing is trained.

  python read422.py arms O --adni A --jobs J   # gates R1, R2; all readings
  python read422.py result O --adni A            # draws.npz, result.json, rule.txt: the answer
  python read422.py bias O --adni A --jobs J     # described: bias left, gate B1
  python read422.py biasresult O --adni A

Reader, folds, people, measures and resamples are stage 406's; one code is read by stage 420's program (read420.py, imported). All codes: seed 42, 512 numbers a scan, step 20,000.
Names: kind-trained read, as u-ll; kind u usual contrastive, a autoencoder, n small matches; l the lined-up scans, c the current ones. files.json in O gives the kinds that are there.
Files with one row a person stay in O on the cluster.
"""
import argparse
import json
from pathlib import Path

import numpy as np

import read384 as Q
import read406 as X
import read415 as P
import read420 as B

WORDS = {"u": "usual contrastive", "a": "autoencoder", "n": "256 small matches"}
OLD = {"u": "ce", "a": "ae"}  # stage 406's names
WAYS = {"ll": "trained and read on lined-up scans", "lc": "trained lined up, read on current", "cl": "trained on current, read lined up", "cc": "trained and read on current scans"}
FILES = {"u": "stage422/exports/usual_{}.npz", "a": "stage422/exports/auto_{}.npz", "n": "stage422/exports/small_{}.npz"}
SAID = {"ll": "lined_on_lined", "lc": "lined_on_current", "cl": "current_on_lined", "cc": "current_on_current"}
HOWS, MAIN, OWN, f3 = P.HOWS, P.MAIN, P.OWN, B.f3
LINES, FLOOR, LUCK = {"u": .024, "a": .013, "n": .024}, {3: .012, 2: .014}, {"u": .0086, "a": .0045, "n": .0086}


def kinds(O):
    return json.loads((O / "files.json").read_text())["kinds"]


def codes(O, A):
    who = np.load(A / "stage384/ids.npy").astype(str)
    if not (O / "ids.npy").exists():
        np.save(O / "ids.npy", who)
    X.people(O, A)
    (O / "parts").mkdir(exist_ok=True)
    if not np.array_equal(np.load(A / "stage406/ids.npy").astype(str), who):
        raise SystemExit("R1 FAILS: stage 406 holds other people, or another order")
    files = json.loads((O / "files.json").read_text()).get("instead", {})
    for k in kinds(O):
        got = {}
        for way in WAYS:
            if way == "cc" and k in OLD:
                with np.load(A / f"stage406/{OLD[k]}42.npz") as d:
                    x = d["code"]
            else:
                f = A / files.get(f"{k}-{way}", FILES[k].format(SAID[way]))
                x, ids = Q.code_file(f)
                if not np.array_equal(np.concatenate(ids), who) or json.loads(str(np.load(f)["meta"]))["step"] != 20000:
                    raise SystemExit(f"R1 FAILS: {k}-{way} holds other people, another order or another step")
            if x.shape != (2, len(who), 512) or not np.isfinite(x).all():
                raise SystemExit(f"R1 FAILS: {k}-{way} is not the expected code")
            got[way] = x
            B.put(O / f"{k}-{way}.npz", code=x)
        if not files:  # T1 is the same in both sets, FLAIR is not: a network's T1 codes must not depend on the set that is read
            for a, b in ("ll", "lc"), ("cl", "cc"):
                t1, fl = (np.abs(got[a][v] - got[b][v]).max() / got[b][v].std() for v in range(2))
                if not (t1 <= 1e-2 and fl > 1e-2):
                    raise SystemExit(f"R1 FAILS: {k}: T1 codes differ by {t1:.1e} between {a} and {b}, FLAIR codes by {fl:.1e}")
                print(f"{k}: {a} against {b}: T1 codes {t1:.1e} of a spread apart, FLAIR codes {fl:.1e}")


def names(O):
    return [f"{k}-{w}" for k in kinds(O) for w in WAYS]


def arms(a):
    O, A = a.o, a.adni
    codes(O, A)
    B.go(a, [(B.read, O, [f"{k}-cc"], HOWS, True) for k in kinds(O) if k in OLD])
    far = max(float(np.abs(np.load(O / f"parts/{k}-cc.npz")["side"] - np.load(A / f"stage406/parts/code_{OLD[k]}42.npz")["unread"]).max()) for k in kinds(O) if k in OLD)
    (O / "gate.json").write_text(json.dumps({"R2, largest distance to stage 406 of a measure in a resample": far, "passes": far <= X.KEEP}))
    if not far <= X.KEEP:
        raise SystemExit(f"R2 FAILS: stage 406's readings do not come out again: {far:.1e}")
    B.go(a, [(B.read, O, [n], HOWS, True) for n in names(O)])
    print(f"ARMS {len(names(O))}, gate R2 {far:.1e}", flush=True)


def word(d, line):
    return "RAISES" if d[0] >= line and d[1] > 0 else "LOWERS" if d[0] <= -line and d[2] < 0 else "CAN'T TELL"


def lines_of(O, A):
    """The rule's lines; only the small matches' own spread can raise them."""
    luck = dict(LUCK)
    have = kinds(O)
    if "n" in have:
        saved = json.loads((A / "stage421/result.json").read_text())["arms"]["n_side"]["copies"]
        luck["n"] = max(LUCK["n"], float(np.std(saved, ddof=1)))
    each = {k: max(LINES[k], 2 * 2**.5 * luck[k]) if k == "n" else LINES[k] for k in have}
    mean = 2 * (2 * sum(luck[k]**2 for k in have))**.5 / len(have)
    return luck, each, max(FLOOR.get(len(have), 0), mean) if len(have) > 1 else None


def result(a):
    O, (groups, w) = a.o, P.groups_of()
    if not json.loads((O / "gate.json").read_text())["passes"]:
        raise SystemExit("R2 FAILS")
    for label, v in json.loads((Path(__file__).parent / "sizes422.json").read_text()).items():  # described only: stage 402's small and large structures
        groups.append(label)
        w = np.c_[w, np.r_[v, np.zeros(12)]]
    have, at, end = kinds(O), groups.index(MAIN), X.ends
    x = {f"{n}|{how}": (1 - np.load(O / f"parts/{n}.npz")[how]) @ w for n in names(O) for how in HOWS}  # (1001, groups)
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit("R3 FAILS")
    np.savez(O / "draws.npz", groups=np.array(groups), kinds=np.array(have), **x)
    luck, each, line = lines_of(O, a.adni)
    table = lambda v: {g: end(v[:, i]) for i, g in enumerate(groups)}
    out = {"gate": json.loads((O / "gate.json").read_text()), "luck of one copy": luck, "lines": each, "main line": line, "arms": {k: table(v) for k, v in x.items()}, "differences": {}, "single": {}}
    d = {k: {how: x[f"{k}-ll|{how}"] - x[f"{k}-cc|{how}"] for how in HOWS} for k in have}
    out["single"] = {k: {"D": end(d[k]["side"][:, at]), "line": each[k], "word": word(end(d[k]["side"][:, at]), each[k])} for k in have}
    mean = {how: np.mean([d[k][how] for k in have], axis=0) for how in HOWS}
    out["main"] = {"kinds": have, "D": end(mean["side"][:, at]), "line": line, "word": word(end(mean["side"][:, at]), line) if line else "NOT ASKED"}
    for how in HOWS:
        out["differences"][f"{how}; mean of the kinds"] = table(mean[how])
        for k in have:
            v = {q: x[f"{k}-{q}|{how}"] for q in WAYS}
            out["differences"] |= {f"{how}; {WORDS[k]}; {t}": table(z) for t, z in {
                "lined up minus current": v["ll"] - v["cc"], "training on lined-up scans, read lined up": v["ll"] - v["cl"], "training on lined-up scans, read on current": v["lc"] - v["cc"],
                "reading lined-up scans, old network": v["cl"] - v["cc"]}.items()}
        if {"u", "a"} <= set(have):
            out["differences"] |= {f"{how}; contrastive minus autoencoder; {WAYS[q]}": table(x[f"u-{q}|{how}"] - x[f"a-{q}|{how}"]) for q in ("ll", "cc")}
    g = out["main"]
    text = [f"THE ANSWER, mean of {len(have)} kinds: {g['word']}: {f3(g['D'])}, line {line or 0:.4f}"] + [f"  {WORDS[k]}: {v['word']}: {f3(v['D'])}, line {v['line']:.4f}, luck of one copy {luck[k]:.4f}" for k, v in out["single"].items()]
    text += ["", "ARMS: " + "; ".join(groups)] + [f"  {k:10s} " + " ".join(f"{v[q][0]:.3f}" for q in groups) for k, v in out["arms"].items()]
    shown = [MAIN, "volumes inside the brain", "cortical area", "cortical volume", "cortical thickness", OWN, "small structures", "large structures", "hippocampus volume, left and right", "lesion load"]
    text += ["", "DIFFERENCES"] + [f"  {k}: " + "; ".join(f"{q} {f3(v[q])}" for q in shown) for k, v in out["differences"].items()]
    (O / "result.json").write_text(json.dumps(out, indent=1))
    (O / "rule.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text) + "\nRESULT " + g["word"], flush=True)


def bias(a):
    (a.o / "bias_run/bias").mkdir(parents=True, exist_ok=True)
    k, wide, _ = X.products(a.adni / "stage406", "code_c42")
    B.put(a.o / "bias_run/local/gram_again.npz", **{f"all_{v}": k[v] for v in range(2)}, **{f"all_{v}_columns": wide[v] for v in range(2)})
    B.go(a, [(X.bias_one, a.o, n) for n in ("again", *names(a.o))])
    print("BIAS", 1 + len(names(a.o)), flush=True)


def biasresult(a):
    O, g = a.o, Q.groups()
    groups, w = list(g), np.stack(list(g.values()), axis=1)
    raw = {n: np.load(O / f"bias_run/bias/{n}_0_side.npz") for n in ("again", *names(O))}
    far = float(np.abs(raw["again"]["bias"] - np.load(a.adni / "stage406/bias_run/bias/code_c42_0_side.npz")["bias"]).max())
    if not far <= Q.KEEP_BIAS or max(np.abs(x["price"] - raw["again"]["price"]).max() for x in raw.values()) > 1e-9:
        raise SystemExit(f"B1 FAILS: stage 406's bias does not come out again ({far:.1e}), or the studies differ")
    x, at = {f"{n}|{key}": raw[n][key] @ w for n in names(O) for key in ("bias", "usual")}, groups.index(MAIN)
    if not all(np.isfinite(v).all() for v in x.values()):
        raise SystemExit("B2 FAILS: not finite")
    np.savez(O / "bias_draws.npz", groups=np.array(groups), **x)
    out = {"gate B1, largest distance to stage 406": far, "nothing adjusted": float(raw["again"]["price"][0] @ w[:, at]), "arms": {k: X.ends(v[:, at]) for k, v in x.items()}, "less bias": {}}
    text = [f"nothing adjusted {out['nothing adjusted']:.3f}; gate B1 {far:.1e}; above 0: lined-up scans leave less"]
    for key, label in (("bias", "gentler adjustment"), ("usual", "usual adjustment")):
        for k in kinds(O):
            v = out["less bias"][f"{label}; {WORDS[k]}"] = X.ends((x[f"{k}-cc|{key}"] - x[f"{k}-ll|{key}"])[:, at])
            text.append(f"  {label}; {WORDS[k]}: {f3(v)}")
    text += [f"  {k}: {f3(v)}" for k, v in out["arms"].items()]
    (O / "bias.json").write_text(json.dumps(out, indent=1))
    (O / "bias.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text) + "\nBIAS RESULT", flush=True)


if __name__ == "__main__":
    import read422 as me  # so that workers load these functions by name

    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("arms", "result", "bias", "biasresult"))
    p.add_argument("o", type=Path)
    p.add_argument("--adni", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args()
    getattr(me, a.cmd)(a)
