"""Stage 349 (rules: NOTES.md, written before any run): the amount that stage 345's four tiny spots share drives a simulated treatment and a simulated outcome. How much bias is
left after adjusting for brain volume, for the contrastive code of the scans that hold the spots, and for that code plus what a reader trained with labels measures in the same
scans, at 1 mm and blurred to 2 mm? Nothing is trained.

  python tiny349.py list                                                         the ways of adjusting
  python tiny349.py readings READINGS.npz GROUP.json --adni A --place F --reads F       the labelled reader's value for every person, always from a fit without that person
  python tiny349.py bias PART.npz WAY --adni A --readings READINGS.npz           one way of adjusting
  python tiny349.py rule RESULT.json --parts DIR --group GROUP.json              the gates and the answers; prints them

READINGS.npz holds one value per person: it stays in the job's own /tmp. Everything else is about the group: no subject ID, no per-person value.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

import score345 as Q

SCANS = {"T1": (0,), "FLAIR": (1,), "both": (0, 1)}
KIND, NAME, STUDIES, SEED, FOLDS = "random", "stage 345's four spots", 1000, 349, 5  # KIND: the batches that gave stage 345's verdict; NAME draws the studies
LINE, TRUE, KNOWS_NOTHING, SAME = 0.02, 0.03, 0.02, 1e-9  # the line of this test's rules (step 3) and of stages 339 and 344; stage 304's gate; stage 323's control; the same studies
WHAT = {"code": "the contrastive code", "reader": "the code and the labelled reader", "alone": "the labelled reader without a code"}
LIST = ["truth", "volume", "shuffled"] + [f"{w}_{h}_{d}_{s}" for w in ("code", "reader") for h in SCANS for d in Q.ARMS for s in Q.SEEDS] + [f"alone_{h}_{d}" for h in SCANS for d in Q.ARMS]


def people(adni):
    """Training people first: how many, brain volume, the amount's own part, the amount that spots345.plant drew into the scans, and the ids by split."""
    import spot340 as S

    n, volume, own, ids = Q.people(adni)  # this sets the draw's seed
    return n, volume, own, norm.cdf(S.people_of(adni)[3]), ids


# --- what the labelled reader measures ----------------------------------------------------------------------------------


def everyone(seen, volume, own, n):
    """Stage 343's labelled reader for every person: new people from the fit on all training people; training people, in five parts, from the fit on the other four."""
    import spot340 as S
    import spots343 as R

    p = np.zeros(len(own))
    for held in (np.arange(n, len(own)), *np.array_split(np.random.default_rng(SEED).permutation(n), FOLDS)):
        fit = np.setdiff1d(np.arange(n), held)
        order = np.concatenate([fit, held])
        p[held] = R.fit({k: S.kernel_parts(v[order], len(fit)) for k, v in seen.items()}, volume[order], own[order], len(fit))[0]
    return p


def readings(out, group, adni, place_file, reads_file):
    """What the reader measures in the scans that stage 345 used (spots345.plant's own lines). In the new people it must give stage 343's scores again."""
    import spot340 as S
    import spots345 as P
    import window330 as W

    n, volume, own, _, _ = people(adni)
    saved = json.loads(reads_file.read_text())["reads"]
    inside, _, at = P.spot_boxes(json.loads(place_file.read_text()))
    cubes = [tuple(slice(int(a) - S.CUBE, int(a) + S.CUBE + 1) for a in v) for v in at]
    values, about = {}, {"new people": {}, "training people": {}}
    score = lambda p, who: float(S.r2(own[who], p[who], np.arange(len(who))[None])[0])
    for view in Q.VIEWS:
        x = np.concatenate([np.load(W.cut_file(adni / "stage345/boxes", P.COUNT, P.REGION, split, view)) for split in Q.SPLITS])
        for detail in Q.ARMS:
            if detail == "blurred":
                for i in range(len(x)):
                    x[i] = W.blurred(x[i])
            look = [x[(slice(None), *c)].reshape(len(x), -1).astype(np.float64) for c in cubes]
            seen = {"same": np.mean(look, 0), "each": np.hstack(look), "region": x[:, inside].astype(np.float32)}
            name = f"{view}; {detail}"
            values[name] = p = everyone(seen, volume, own, n)
            about["new people"][name], about["training people"][name] = score(p, np.arange(n, len(own))), score(p, np.arange(n))
            was = saved[f"{name}; {P.SPOTS}"]["r2"][0]
            print(f"READER {name}: new people {about['new people'][name]:.4f} (stage 343: {was:.4f}), training people {about['training people'][name]:.4f}", flush=True)
            if not abs(about["new people"][name] - was) <= 1e-3:
                raise SystemExit("REFUSED: not the reader or not the scans of stage 343")
    np.savez(out, **values)
    Path(group).write_text(json.dumps(about, indent=1) + "\n")


# --- the bias -----------------------------------------------------------------------------------------------------------


def columns(way, adni, seen, volume, amount, ids):
    """What the treatment and the outcome are adjusted for: people x columns."""
    if way == "truth":
        return amount[:, None]
    if way == "volume":
        return volume[:, None]
    what, scan, detail, *seed = ("reader_both_sharp_42" if way == "shuffled" else way).split("_")
    out = [volume]
    if what != "alone":
        part = f"{detail}_{KIND}_s{seed[0]}"
        step = json.loads((adni / f"stage345/curves/{part}.json").read_text())["stop"]
        code = Q.codes(Q.files_of(adni, part)[step], step, ids)
        out += [code[v] for v in SCANS[scan]]
    if what != "code":
        out += [seen[f"{Q.VIEWS[v]}; {detail}"] for v in SCANS[scan]]
    x = np.column_stack(out)
    return x[np.random.default_rng(SEED).permutation(len(x))] if way == "shuffled" else x


def bias(out, way, adni, readings_file):
    import ways323 as M

    t0 = time.time()
    n, volume, _, amount, ids = people(adni)
    with np.load(readings_file) as seen:
        x = columns(way, adni, seen, volume, amount, ids)
    price, unread, left, spread = M.estimate(x, amount[:, None], [NAME], np.arange(len(x)) >= n, SEED, STUDIES)
    np.savez(out, way=way, people=[n, len(x) - n], price=price[:, 0], unread=unread[:, 0], usual=left[M.WAYS.index("as now"), :, 0], gentle=left[M.WAYS.index(M.GENTLE), :, 0],
             spread=spread[M.WAYS.index(M.GENTLE), 0])
    print(f"PART {way}: {x.shape[1]} columns, bias {left[M.WAYS.index(M.GENTLE), 0, 0]:.3f}, {time.time() - t0:.0f} s", flush=True)


# --- the rules -----------------------------------------------------------------------------------------------------------


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def word(gap):
    """gap: what is left at 2 mm minus what is left at 1 mm."""
    if gap[0] >= LINE and gap[1] > 0:
        return "1 MM LEAVES LESS BIAS"
    if gap[0] <= -LINE and gap[2] < 0:
        return "1 MM LEAVES MORE BIAS"
    return "NO DIFFERENCE THAT COUNTS" if max(-gap[1], gap[2]) < LINE else "CANNOT TELL"


def over_runs(got, stem, key):
    """The mean of the five runs, (1 + draws,): people and run numbers are drawn again, the same run numbers for every way."""
    if stem in got:
        return got[stem][key]
    x = np.array([got[f"{stem}_{s}"][key] for s in Q.SEEDS])
    again = np.vstack([np.arange(len(x)), np.random.default_rng(SEED).integers(len(x), size=(x.shape[1] - 1, len(x)))])
    return x[again, np.arange(x.shape[1])[:, None]].mean(1)


def rule(out, parts, group):
    got = {}
    for way in LIST:
        with np.load(Path(parts) / f"{way}.npz") as z:
            got[way] = {k: z[k] for k in z.files}
    price = got["volume"]["price"]
    gates = {
        "the simulated studies are the same for every way": max(float(np.abs(g["price"] - price).max()) for g in got.values()) <= SAME,
        "with the true amount no bias is left": abs(got["truth"]["gentle"][0]) <= TRUE,
        "a shuffled code and reader remove nothing": abs(got["shuffled"]["gentle"][0] - price[0]) <= KNOWS_NOTHING,
        "there is bias to remove": price[0] >= 0.3,
    }
    gates = {k: bool(ok) for k, ok in gates.items()}
    stems = ["truth", "volume", "shuffled"] + [f"{w}_{h}_{d}" for w in WHAT for h in SCANS for d in Q.ARMS]
    left = {k: {s: over_runs(got, s, k) for s in stems} for k in ("gentle", "usual")}
    unread = {s: over_runs(got, s, "unread") for s in stems}
    gap = lambda k, w, h: ends(left[k][f"{w}_{h}_blurred"] - left[k][f"{w}_{h}_sharp"])
    result = {
        "people": got["volume"]["people"].tolist(), "gates": gates, "reader": json.loads(Path(group).read_text()), "nothing": ends(price),
        "left": {k: {s: ends(v) for s, v in x.items()} for k, x in left.items()}, "rule of cost": {s: ends(price * v) for s, v in unread.items()}, "read": {s: ends(1 - v) for s, v in unread.items()},
        "gap": {k: {f"{w}; {h}": gap(k, w, h) for w in WHAT for h in SCANS} for k in left}, "spread": {s: float(got[s if s in got else f"{s}_42"]["spread"]) for s in stems},
        "runs": {s: [float(got[f"{s}_{r}"]["gentle"][0]) for r in Q.SEEDS] for s in stems if s not in got},
        "code beyond volume": {f"{h}; {d}": ends(left["gentle"]["volume"] - left["gentle"][f"code_{h}_{d}"]) for h in SCANS for d in Q.ARMS},
        "reader beyond code": {f"{h}; {d}": ends(left["gentle"][f"code_{h}_{d}"] - left["gentle"][f"reader_{h}_{d}"]) for h in SCANS for d in Q.ARMS},
    }
    result["words"] = {f"{w}; {h}": word(result["gap"]["gentle"][f"{w}; {h}"]) for w in WHAT for h in SCANS}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    f, e = lambda x: f"{x[0]:.3f} [{x[1]:.3f}, {x[2]:.3f}]", lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    print(f"STAGE 349: four tiny spots are the only common cause; the true effect is 1. {STUDIES} simulated studies on {r['people'][1]} new people ({r['people'][0]} training people).")
    for k, ok in r["gates"].items():
        print(f"{'passes' if ok else 'FAILS '}: {k}")
    if not all(r["gates"].values()):
        return print("NOTHING IS READ")
    left, says = r["left"]["gentle"], r["rule of cost"]
    print(f"\nBIAS LEFT (gentler adjustment, as in stages 323 to 344; five runs a code)\nnothing adjusted {f(r['nothing'])}\nbrain volume     {f(left['volume'])}\nthe true amount  {f(left['truth'])}")
    for w in ("code", "reader"):
        print(f"\n{WHAT[w]}, and brain volume")
        for h in SCANS:
            print(f"  {h:5s} 1 mm {f(left[f'{w}_{h}_sharp'])}, 2 mm {f(left[f'{w}_{h}_blurred'])}; 2 mm minus 1 mm {e(r['gap']['gentle'][f'{w}; {h}'])}: {r['words'][f'{w}; {h}']}")
    print("\nBeside the rules\nhow well the labelled reader reads the amount's own part, new people (training people): " + ", ".join(
        f"{k} {v:.2f} ({r['reader']['training people'][k]:.2f})" for k, v in r["reader"]["new people"].items()))
    print("\nway | share of the amount read | bias the rule of cost says | bias found | usual adjustment | one study varies by")
    for s, v in left.items():
        print(f"{s} | {r['read'][s][0]:.3f} | {says[s][0]:.3f} | {v[0]:.3f} | {r['left']['usual'][s][0]:.3f} | {r['spread'][s]:.3f}")
    print("\n2 mm minus 1 mm: the labelled reader without a code: " + "; ".join(f"{h} {e(r['gap']['gentle'][f'alone; {h}'])}" for h in SCANS))
    print("the same questions with the usual adjustment: " + "; ".join(f"{w}, {h} {e(r['gap']['usual'][f'{w}; {h}'])}" for w in ("code", "reader") for h in SCANS))
    print("what the contrastive code removes beyond brain volume: " + "; ".join(f"{k} {e(v)}" for k, v in r["code beyond volume"].items()))
    print("what the labelled reader removes beyond the code: " + "; ".join(f"{k} {e(v)}" for k, v in r["reader beyond code"].items()))
    print("the five runs: " + "; ".join(f"{s} {min(v):.3f} to {max(v):.3f}" for s, v in r["runs"].items()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("list", "readings", "bias", "rule"))
    p.add_argument("out", nargs="?")
    p.add_argument("second", nargs="?")
    for flag in ("--adni", "--place", "--reads", "--readings", "--parts", "--group"):
        p.add_argument(flag, type=Path)
    a = p.parse_args()
    if a.what == "list":
        print("\n".join(LIST))
    elif a.what == "readings":
        readings(a.out, a.second, a.adni, a.place, a.reads)
    elif a.what == "bias":
        if a.second not in LIST:
            raise SystemExit(f"no such way: {a.second}")
        bias(a.out, a.second, a.adni, a.readings)
    else:
        rule(a.out, a.parts, a.group)
