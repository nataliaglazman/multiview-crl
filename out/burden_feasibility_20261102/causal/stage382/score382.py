"""Stage 382 (rules: NOTES.md): does training on swapped cubes make the contrastive model keep more of the drawn amount, with both scans?

  python score382.py run REPORT LOG PARTNER_REPORT TAG STEPS EVERY OUT.json      a new run's settings against its partner's, its training loss (gates 2 and 4), its held-out matching
  python score382.py read OUT.npz TAG --adni A [--steps N --every N]             the amount's own part from every saved step: T1, FLAIR, both side by side, and (contrastive) both averaged
  python score382.py rule OUT.json --adni A                                      gates 2, 4 and 5, then questions 1 and 3 on the amount

TAG: swap_32_s1 to s3; con_32_s1 and ae_32_s1 and so on are stage 364's. Reader, people, folds and resamples are stage 355's, imported. Reads print no number, so nobody sees one early. Group results only.
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import pilot355 as P
import score364 as F

SEEDS, HOWS, MARGIN, NEAR, LAST = (1, 2, 3), ("T1", "FLAIR", "side", "average"), 0.10, 1e-6, 20000
KINDS = {"swap": "contrastive with swaps", "con": "contrastive", "ae": "autoencoder"}
TAGS = [f"{k}_32_s{s}" for s in SEEDS for k in KINDS]
WORDS = {"swap - con": ("the swap helps", "the swap hurts"), "swap - ae": ("contrastive with swaps leads", "the autoencoder leads"), "con - ae": ("contrastive leads", "the autoencoder leads")}


def run_name(tag):
    if tag not in TAGS:
        raise SystemExit(f"REFUSED: no such run: {tag}")
    plain = F.run_name(tag.replace("swap", "con"))
    return plain.replace("_spots32_", "_spots32_cubeswap_") if tag.startswith("swap") else plain


def run(report, log, partner, tag, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("out", "cube_swap") and str(a.get(k)) != str(b.get(k))}
    names = (Path(a["out"]).name, Path(b["out"]).name) != (run_name(tag), run_name(tag.replace("swap", "con")))
    if wrong or names or not tag.startswith("swap") or a.get("cube_swap") != "True" or b.get("cube_swap", "False") != "False" or str(a["seed"]) != tag[-1] or Path(a["bank"]).name != "bank_spots32":
        sys.exit(f"GATE 2: the run differs from its partner in more than the swap: {wrong}, {a.get('cube_swap')}, seed {a['seed']}, {a['out']}, {b['out']}")
    rows, text = mine["history"], Path(log).read_text(errors="replace")
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(rows[0]["heldout"]["heldout_loss"] - other["history"][0]["heldout"]["heldout_loss"]) > 1e-3:
        sys.exit(f"GATE 2: evaluations at {[r['step'] for r in rows]}, or another network before training than the partner's")
    places = re.search(r"^cube swap: .*allowed places by side (.*)$", text, re.M)
    loss = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", text, re.M)}
    if not places or not set(range(50, steps + 1, 50)) <= loss.keys() or not all(math.isfinite(v) for v in loss.values()):
        sys.exit("GATE 4: a line of the training loss is missing or not finite")
    if not loss[steps] <= P.HALF * loss[50]:
        sys.exit(f"GATE 4: the training loss did not halve ({loss[50]} at step 50, {loss[steps]} at the end)")
    match = lambda history: {"steps": [r["step"] for r in history], "top1": [r["heldout"]["top1"]["mean"] for r in history], "loss": [r["heldout"]["heldout_loss"] for r in history]}
    Path(out).write_text(json.dumps({"tag": tag, "training_loss": {"first": loss[50], "last": loss[steps]}, "places": places[1], "matching": match(rows), "partner matching": match(other["history"])}))
    print(f"{tag}: training loss {loss[50]:.3f} at step 50, {loss[steps]:.3f} at the end; settings as the partner's but for the swap; allowed places {places[1]}")


# --- the reads -------------------------------------------------------------------------------------------------------


def files_of(adni, tag, steps, every):
    return {k: adni / f"stage{382 if tag.startswith('swap') else 364}/exports/{tag}_step{k:05d}.npz" for k in range(0, steps + 1, every)}


def columns(both, n):
    """The four ways to hand the two codes to the reader. averaged: stage 328's (each unit standardized in each scan on the training people)."""
    z = [(x - x[:n].mean(0)) / (x[:n].std(0) + 1e-12) for x in both]
    return {"T1": both[0], "FLAIR": both[1], "side": np.column_stack(both), "average": (z[0] + z[1]) / 2}


def read(out, tag, adni, steps, every):
    import code_to_code as T
    import core281
    import score260
    import score305
    import score345
    import spot340 as S
    import spots355

    run_name(tag)
    score345.UNITS = P.UNITS
    n, volume, own, _ = spots355.people_of(adni)
    ids = {s: np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in P.SPLITS}
    folds, m = T.fold_list(len(own)), len(own) - n
    rows = np.vstack([np.arange(m), np.random.default_rng(P.SEED).integers(m, size=(P.DRAWS, m))])
    score260.CURRENT["label"] = tag
    hows = HOWS[:3] if tag.startswith("ae") else HOWS
    at, r = [], []
    for step, file in files_of(adni, tag, steps, every).items():
        ways = columns(score345.codes(file, step, ids), n)
        for how in hows:
            x = np.column_stack([ways[how], volume])
            _, p = core281.cross_predict(x, own[:, None], folds, score305.predict_blocks(x.shape[1]))
            r.append(S.r2(own[n:], p["kernel"][n:, 0], rows))
        at.append(step)
        print(f"{tag} step {step}: read", flush=True)
    np.savez(out, steps=at, hows=hows, r=np.array(r).reshape(len(at), len(hows), -1), people=[n, m])


# --- the rule --------------------------------------------------------------------------------------------------------


def judge(first, second, people, words):
    """first, second: seeds x (1 + resamples) reads, the first column on the people as they are. Stage 364's gap and interval (score364.judge), and this stage's words."""
    from scipy import stats

    pairs = first - second
    each, whole = pairs[:, 0], pairs.mean(0)
    gap, se2, luck = float(whole[0]), float(whole[1:].var(ddof=1)), float(each.var(ddof=1)) / len(each)
    v = se2 + luck
    df = v**2 / (se2**2 / (people - 1) + luck**2 / (len(each) - 1))
    half = float(stats.t.ppf(0.975, df)) * math.sqrt(v)
    low, high = gap - half, gap + half
    if gap >= MARGIN and low > 0 and (each > 0).all():
        word = words[0]
    elif gap <= -MARGIN and high < 0 and (each < 0).all():
        word = words[1]
    elif -MARGIN < low and high < MARGIN:
        word = "no difference that counts"
    else:
        word = "cannot tell"
    return {"gap": gap, "low": low, "high": high, "each": each.tolist(), "se_people": math.sqrt(se2), "se_seeds": math.sqrt(luck), "df": float(df), "word": word}


def rule(out, adni):
    folder, bad, got = adni / "stage382", [], {}
    for t in TAGS:
        file = folder / f"parts/read_{t}.npz"
        if not file.exists():
            raise SystemExit(f"REFUSED: {t} is not read")
        with np.load(file) as z:
            got[t] = {k: z[k] for k in z.files}
        if got[t]["r"].shape[2] != P.DRAWS + 1 or not np.isfinite(got[t]["r"]).all() or got[t]["steps"].tolist() != list(range(0, LAST + 1, 2000)):
            bad.append(f"{t} is not whole")
    far = 0.0
    for t in TAGS:
        if not t.startswith("swap"):  # gate 5
            with np.load(adni / f"stage364/parts/{t}.npz") as z:
                far = max(far, float(np.abs(z["r"] - got[t]["r"][:, :2]).max()))
    if not far <= NEAR:
        bad.append(f"gate 5: stage 364's saved one-scan reads are {far:.1e} away")
    curves = {t: json.loads((folder / f"curves/{t}.json").read_text()) for t in TAGS if t.startswith("swap")}
    bad += [f"gate 4: the training loss of {t} did not halve" for t, c in curves.items() if not c["training_loss"]["last"] <= P.HALF * c["training_loss"]["first"]]
    people = int(got[TAGS[0]]["people"][1])
    if people != F.P_PEOPLE:
        bad.append(f"{people} new people")
    result = {"gates": bad, "distance": far}
    if not bad:
        last = lambda k, how: np.stack([got[f"{k}_32_s{s}"]["r"][-1, HOWS.index(how)] for s in SEEDS])
        result["answers"] = {f"{q}; {how}": judge(last(q.split()[0], how), last(q.split()[2], how), people, w) for q, w in WORDS.items() for how in HOWS if how != "average" or "ae" not in q}
        for k in result["answers"]:
            if not k.endswith("side"):
                result["answers"][k].pop("word")  # one scan, or averaged: described only
        result["reads"] = {t: {"steps": g["steps"].tolist(), **{str(h): g["r"][:, i, 0].tolist() for i, h in enumerate(g["hows"])}} for t, g in got.items()}
        result["curves"], result["people"] = curves, people
        result["matching"] = {t: json.loads((folder / f"match/{t}.json").read_text()) for t in curves}
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    print("STAGE 382, THE DRAWN AMOUNT (R2 of its own part, brain volume given; new people; step 20,000)")
    for x in r["gates"]:
        print("GATE FAILS:", x)
    if r["gates"]:
        return print("NOTHING IS READ")
    print(f"Gates 2, 4 and 5 pass (stage 364's one-scan reads again within {r['distance']:.1e}).\n")
    line = lambda x: f"{x['gap']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}] (seeds {', '.join(f'{y:+.3f}' for y in x['each'])}; SE people {x['se_people']:.3f}, seeds {x['se_seeds']:.3f}, df {x['df']:.1f})"
    for q, k in (("QUESTION 1", "swap - con"), ("QUESTION 3", "swap - ae"), ("beside", "con - ae")):
        x = r["answers"][f"{k}; side"]
        print(f"{q}, both scans, {k}: {x['word'].upper()}. {line(x)}")
    print("\nDescribed only")
    for k, x in r["answers"].items():
        if "word" not in x:
            print(f"  {k}: {line(x)}")
    print("\nMean of three seeds at step 20,000 | T1 | FLAIR | side by side | averaged (per seed, side by side)")
    for k, name in KINDS.items():
        runs = [r["reads"][f"{k}_32_s{s}"] for s in SEEDS]
        mean = lambda h: f"{np.mean([x[h][-1] for x in runs]):.3f}" if h in runs[0] else "-"
        print(f"  {name} | " + " | ".join(mean(h) for h in HOWS) + " (" + ", ".join(f"{x['side'][-1]:.3f}" for x in runs) + ")")
    print("\nEvery saved step, both scans side by side")
    for t, x in r["reads"].items():
        print(f"  {t}: " + "  ".join(f"{s // 1000}k {v:.2f}" for s, v in zip(x["steps"], x["side"])))
    print("\nMatching of swapped cubes in new people (chance 0.25), by cube side in voxels of 2 mm")
    for t, m in r["matching"].items():
        for who in ("swap", "plain"):
            print(f"  {t[-2:]} {who:5s}: " + "  ".join(f"{k} {v:.3f}" for k, v in m["share"][who].items()))
    print("\nMatching of whole scans in new people, top-1 at every saved step")
    for t, c in r["curves"].items():
        print(f"  {t}: " + " ".join(f"{x:.3f}" for x in c["matching"]["top1"]) + "\n    partner: " + " ".join(f"{x:.3f}" for x in c["partner matching"]["top1"]))
        print(f"    training loss {c['training_loss']['first']:.3f} at step 50, {c['training_loss']['last']:.3f} at the end; allowed places {c['places']}")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "run":
        run(*rest)
    elif what == "name":
        print(run_name(*rest))
    else:
        p = argparse.ArgumentParser()
        p.add_argument("out", type=Path)
        p.add_argument("tag", nargs="?")
        p.add_argument("--adni", type=Path, required=True)
        p.add_argument("--steps", type=int, default=LAST)
        p.add_argument("--every", type=int, default=2000)
        a = p.parse_args(rest)
        {"read": lambda: read(a.out, a.tag, a.adni, a.steps, a.every), "rule": lambda: rule(a.out, a.adni)}[what]()
