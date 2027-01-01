"""Stage 467 (rules: RULES.md): beside the same small-matches code, does the T1-FLAIR match add more than rebuilding? Saved codes, stage 384's reader through stages 418 and 447. Group numbers only.
  python score467.py ADNI OUT [--jobs J]"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

import all371 as X
import levels_real418 as J
import own418 as W
import own447 as P
import read384 as R

SEEDS, HOWS, HALF, LINE = W.SEEDS, W.HOWS, 256, .015
PEOPLE = (982, 272, 5)
NEXT = {42: 1, 1: 2, 2: 42}
LOCAL = "stage462/exports/" + P.TWO.format("local462_own256w4_c512", "aeenc", "{}")
EARLY = {42: "1ec48efe2039", 1: "bab1ab79e73c", 2: "ad0de6b2b898"}
# letters of the joined codes; none may be m (read384 reads such a set as one scan)
HALVES = {"h": ("C, contrastive + small matches", "t", "k"), "u": ("A, tuned autoencoder + small matches", "a", "k"), "v": ("E, plain autoencoder + small matches", "e", "k"),
          "d": ("D, two small-matches networks", "k", "next k"), "g": ("tuned autoencoder at step 20,000 + small matches", "i", "k")}
WHOLE = {"q": ("C, uncut", "t", "k"), "r": ("A, uncut", "a", "k"), "s": ("E, uncut", "e", "k")}
ALONE = {"t": "tuned contrastive", "a": "tuned autoencoder", "e": "plain autoencoder", "k": "small matches only", "o": "stage 420, both tasks in one network"}
NAMES = {k: v[0] for k, v in (HALVES | WHOLE).items()} | ALONE
BIASED = "huvd"


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def code_of(A, k, s, ids):
    """(2, people, 512), checked (gate 1)."""
    if k == "next k":
        k, s = "k", NEXT[s]
    f = A / (LOCAL.format(s) if k == "k" else f"stage353/exports/final_s{s}_20000.npz" if k == "i" else P.KINDS[k][2](s))
    if k == "k":
        want = (A / f"stage462/DONE_local_s{s}").read_text().split()[0]
        with np.load(f) as d:
            meta = json.loads(str(d["meta"]))
        if digest(f) != want or meta["step"] != 20000:
            raise SystemExit(f"GATE 1 FAILS: small matches {s} is not the finished network")
    elif digest(f)[:12] != (EARLY[s] if k == "i" else P.SHA[f"{k}{s}"]):
        raise SystemExit(f"GATE 1 FAILS: another file for {k}{s}")
    code, who = R.code_file(f)
    if not np.array_equal(np.concatenate(who), ids) or code.shape != (2, len(ids), 512) or not np.isfinite(code).all():
        raise SystemExit(f"GATE 1 FAILS: {k}{s} has other people, another width or a missing number")
    return code, len(who[0])


def kept(code, n):
    """The share of the training people's spread in the half's components, mean of the scans."""
    out = []
    for x in code.astype(np.float64):
        z = (x[:n] - x[:n].mean(0)) / (x[:n].std(0) + 1e-12)
        lam = np.linalg.eigvalsh(z.T @ z)[::-1]
        out.append(lam[:HALF].sum() / lam.sum())
    return float(np.mean(out))


def make(a):
    """The products between people of k, i, and every joined code."""
    p, ids, spread = R.people_of(a.o, "all"), np.load(a.adni / "stage384/ids.npy").astype(str), {}
    for s in SEEDS:
        code, half = {}, {}
        for k in ("t", "a", "e", "i", "k", "next k"):
            code[k], n = code_of(a.adni, k, s, ids)
            half[k] = R.top(code[k], n, HALF)
            if half[k].shape != (2, len(ids), HALF) or not np.isfinite(half[k]).all():
                raise SystemExit(f"GATE 1 FAILS: the half of {k}{s} is not whole")
            if k != "next k":
                spread[f"{k}{s}"] = kept(code[k], n)
        J.save(a.o, f"k{s}", list(code["k"]), p)
        for k, (_, x, y) in HALVES.items():
            J.save(a.o, f"{k}{s}", list(np.concatenate([half[x], half[y]], 2)), p)
        for k, (_, x, y) in WHOLE.items():
            J.save(a.o, f"{k}{s}", list(np.concatenate([code[x], code[y]], 2)), p)
        if s == SEEDS[0]:
            both = np.concatenate([half["t"], half["k"]], 2)
            mixed = both.copy()
            mixed[:, p.rows] = both[:, p.rows[np.random.default_rng(467).permutation(len(p.rows))]]
            J.save(a.o, "shuffle", list(mixed), p)
    return spread


def draws_of(O, k, how, what, w):
    """(3 seeds, 1 + 1,000) R2; what: whole or own."""
    if how == "one":
        return (draws_of(O, k, "T1", what, w) + draws_of(O, k, "FLAIR", what, w)) / 2
    at, out = {"whole": 0, "own": 253}[what], []
    for s in SEEDS:
        r = np.load(O / f"reads/{k}{s}_{how}.npy", mmap_mode="r")
        if r.shape != (1001, 516) or not np.isfinite(r).all():
            raise SystemExit(f"A CHECK FAILS: {k}{s} {how} is not whole")
        out.append((1 - r[:, at:at + 253]) @ w)
    return np.stack(out)


def known(a, w):
    """Gate 2, before any new code is opened."""
    W.gate(a)
    P.codes(a.o, a.adni, "tao")
    W.reads(a.o, [f"{k}{s}" for k in "tao" for s in SEEDS], a.jobs)
    old, far = json.loads((Path(P.__file__).parent / "known447.json").read_text()), 0.0
    for k in "cetao":
        for h in HOWS:
            far = max(far, float(np.abs(draws_of(a.o, k, h, "whole", w["all"])[:, 0] - old["plain"][k][h]).max()))
        for h, saved in old["own"].get(k, {}).items():  # only the choices of scans that stage 447 saved
            for row, value in saved.items():
                far = max(far, abs(float(draws_of(a.o, k, h, "own", w[row])[:, 0].mean()) - value))
    if not far <= P.NEAR:
        raise SystemExit(f"GATE 2 FAILS: known readings do not come back ({far:.2g})")
    print(f"GATES 1 AND 2 PASS so far, {far:.2g}", flush=True)
    return far


def same_as_462(a, w):
    far = 0.0
    with np.load(a.adni / "stage462/score/groups.npz") as z:
        for h in HOWS:
            for what in ("whole", "own"):
                for row in ("faint", "all"):
                    far = max(far, float(np.abs(draws_of(a.o, "k", h, what, w[row]) - z[f"k|{h}|{what}|{row}"]).max()))
    if not far <= 1e-4:
        raise SystemExit(f"GATE 3 FAILS: small matches only do not read as in stage 462 ({far:.2g})")
    return far


def bias_one(O, name):
    J.SETS[name] = [name]
    J.bias_one(O, name)


def bias(a, w):
    (a.o / "bias").mkdir(exist_ok=True)
    Parallel(n_jobs=min(12, a.jobs))(delayed(bias_one)(a.o, f"{k}{s}") for k in BIASED for s in SEEDS)
    out, price, far = {}, None, 0.0
    for k in BIASED:
        got = {"bias": [], "usual": []}
        for s in SEEDS:
            with np.load(a.o / f"bias/{k}{s}_0_side.npz") as z:
                price = z["price"] if price is None else price
                far = max(far, float(np.abs(z["price"] - price).max()), float(np.abs(z["unread"] - np.load(a.o / f"reads/{k}{s}_side.npy")[:, :253]).max()))
                for key in got:
                    got[key].append(z[key] @ w["all"])
        out |= {f"{k}|side|{key}|all": np.stack(v) for key, v in got.items()}
    if not far <= 1e-6:
        raise SystemExit(f"GATE 5 FAILS: the bias used another reader or other studies ({far:.2g})")
    return out, far, float(price[0] @ w["all"])


def leads(q):
    return q["lead"] >= LINE and q["interval"][0] > 0 and min(q["each network"]) > 0


def word(q):
    turned = {"lead": -q["lead"], "interval": [-q["interval"][1], -q["interval"][0]], "each network": [-x for x in q["each network"]]}
    if leads(q):
        return "LEADS"
    if leads(turned):
        return "AUTOENCODER LEADS"
    return "ABOUT THE SAME" if q["interval"][0] > -LINE and q["interval"][1] < LINE else "CAN'T TELL"


PAIRS = [("h", "u"), ("h", "v"), ("h", "d"), ("h", "k"), ("h", "t"), ("h", "o"), ("h", "g"), ("u", "d"), ("v", "d"), ("u", "a"), ("v", "e"), ("t", "a"), ("t", "e"), ("q", "r"), ("q", "s"), ("q", "h"), ("r", "u"), ("s", "v")]


def answer(draws):
    """Everything that is told, from the group draws alone."""
    rows = sorted({k.split("|", 1)[1] for k in draws})
    out = {"differences": {}, "readings": {k: {"each": v[:, 0].tolist(), "mean": float(v[:, 0].mean())} for k, v in draws.items()}}
    for x, y in PAIRS:
        for row in rows:
            if f"{x}|{row}" in draws and f"{y}|{row}" in draws:
                one, two = draws[f"{x}|{row}"], draws[f"{y}|{row}"]
                out["differences"][f"{x}-{y}|{row}"] = W.lead(two, one) if row.split("|")[1] in ("bias", "usual") else W.lead(one, two)  # above 0: the first is better
    a, e, d = (out["differences"][f"h-{k}|side|whole|all"] for k in "uvd")
    out["words"] = {"1, against the tuned autoencoder": word(a), "2, against the plain autoencoder": word(e), "3, more than two small-matches networks": bool(d["lead"] > 0)}
    out["answer"] = "WORTH TRAINING" if leads(a) and leads(e) and d["lead"] > 0 else "NOT WORTH TRAINING"
    return out


def tell(out):
    f = lambda q: f"{q['first']:.4f} | {q['second']:.4f} | {q['lead']:+.4f} [{q['interval'][0]:+.4f}, {q['interval'][1]:+.4f}] | " + " ".join(f"{x:+.4f}" for x in q["each network"])
    said = lambda key: "{} - {}".format(*(NAMES[k] for k in key.split("|")[0].split("-"))) + " | " + key.split("|", 1)[1]
    lines = [f"ANSWER: {out['answer']}", json.dumps(out["words"]), json.dumps(out["gates"]), f"nothing adjusted {out['nothing adjusted']:.4f}; share of the spread kept by a half {json.dumps({k: round(v, 3) for k, v in out['kept'].items()})}", "",
             "difference (above 0: the first is better) | scans | what | measures | first | second | difference [95%] | seeds 42, 1, 2"]
    main = [k for k in out["differences"] if k.endswith("|side|whole|all")]
    lines += [f"{said(k)} | {f(out['differences'][k])}" for k in main] + [""] + [f"{said(k)} | {f(q)}" for k, q in out["differences"].items() if k not in main]
    lines += ["", "code | scans | what | measures | mean | seeds"] + [f"{NAMES[k.split('|')[0]]} | {k.split('|', 1)[1]} | {v['mean']:.4f} | " + " ".join(f"{x:.4f}" for x in v["each"]) for k, v in out["readings"].items()]
    return "\n".join(lines) + "\n"


def main():
    q = argparse.ArgumentParser()
    q.add_argument("adni", type=Path)
    q.add_argument("o", type=Path)
    q.add_argument("--jobs", type=int, default=14)
    a = q.parse_args()
    a.o.mkdir(parents=True, exist_ok=True)
    w = W.measures()
    p = R.people_of(a.adni / "stage418five", "all")
    if (len(p.y), int(p.held.sum()), len(p.folds)) != PEOPLE:
        raise SystemExit("GATE 1 FAILS: other people")
    gates = {"2, known readings": known(a, w)}
    spread = make(a)
    W.reads(a.o, [f"k{s}" for s in SEEDS], a.jobs)
    gates["3, as stage 462"] = same_as_462(a, w)
    W.read_one(a.o, "shuffle", "side")
    gates["4, people exchanged"] = float((1 - np.load(a.o / "reads/shuffle_side.npy")[0, :253]) @ w["all"])
    if not gates["4, people exchanged"] < .03:
        raise SystemExit("GATE 4 FAILS: exchanged people read too well")
    print("GATES 1 TO 4 PASS", flush=True)
    W.reads(a.o, [f"{k}{s}" for k in HALVES | WHOLE for s in SEEDS], a.jobs)
    rows = w | {g: X.weights(g) for g in X.FAMILIES}
    draws = {f"{k}|{h}|{what}|{r}": draws_of(a.o, k, h, what, v) for k in NAMES for h in (*HOWS, "one") for what in ("whole", "own") for r, v in rows.items()}
    more, gates["5, beside the bias"], price = bias(a, w)
    draws |= more
    out = answer(draws) | {"gates": gates, "kept": spread, "nothing adjusted": price}
    np.savez_compressed(a.o / "groups.npz", **draws)
    (a.o / "result.json").write_text(json.dumps(out, indent=1, allow_nan=False))
    (a.o / "result.txt").write_text(tell(out))
    print("SCORE PASSES " + out["answer"], flush=True)


if __name__ == "__main__":
    main()
