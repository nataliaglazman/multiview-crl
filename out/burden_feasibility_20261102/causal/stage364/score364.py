"""Stage 364 (rules: NOTES.md): stage 355's pilot with three new training seeds. Does the contrastive model's lead on planted spots hold?

  python score364.py run REPORT LOG PILOT_REPORT TAG STEPS EVERY OUT.json      a run's settings against its pilot partner's, its training loss (the gates), and its held-out matching
  python score364.py read OUT.npz TAG --adni A [--steps N --every N]           the amount's own part and brain volume, read from the codes of every saved step (a pilot tag: the last step only)
  python score364.py rule OUT.json --adni A                                    the gates, both gaps and the two answers

TAG: con_32_s1, ae_32x4_s3 and so on; s42 is stage 355's own run. The reader is stage 355's, imported. Group results only. Reads print no number, so nobody sees one early.
"""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

import pilot355 as P

SEEDS, STRENGTHS, VIEWS, MARGIN, KEEPS, NEAR, LAST, P_PEOPLE = (1, 2, 3), ("32", "32x4"), P.VIEWS, 0.10, 0.40, 1e-6, 20000, int(os.environ.get("S364_PEOPLE", 431))  # S364_*: only the trial on made-up people sets one
QUESTIONS = {"A": ("32", "flair"), "B": ("32x4", "t1")}
RUNS = [f"{k}_{c}_s{s}" for s in SEEDS for c in STRENGTHS for k in ("con", "ae")]
PILOT = [f"{k}_{c}_s42" for c in STRENGTHS for k in ("con", "ae")]


def split(tag):
    if tag not in RUNS + PILOT:
        raise SystemExit(f"REFUSED: no such run: {tag}")
    kind, strength, seed = tag.split("_")
    return kind, strength, int(seed[1:])


def run_name(tag):
    kind, strength, seed = split(tag)
    return P.run_name(f"{kind}_{strength}", "C").replace("_s42", f"_s{seed}")


# --- a run -----------------------------------------------------------------------------------------------------------


def run(report, log, pilot, tag, steps, every, out):
    (kind, strength, seed), steps, every = split(tag), int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, pilot))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in ("seed", "out") and str(a.get(k)) != str(b.get(k))}
    names = (Path(a["out"]).name, Path(b["out"]).name) != (run_name(tag), run_name(f"{kind}_{strength}_s42"))
    if wrong or names or (str(a["seed"]), str(b["seed"])) != (str(seed), "42") or Path(a["bank"]).name != f"bank_spots{strength}" or (str(a["recon_only"]) == "True") != (kind == "ae"):
        sys.exit(f"the run differs from its pilot partner in more than the seed: {wrong}, seeds {a['seed']}, {b['seed']}, {a['out']}, {b['out']}")
    rows, text = mine["history"], Path(log).read_text(errors="replace")
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if ("learning rate 0.0003 (stage 353)" in text) != (kind == "ae"):
        sys.exit("the learning rate is not the set-up's")
    line = r"^step +(\d+) global ([0-9.eE+-]+)" if kind == "con" else r"^step +(\d+) global [0-9.eE+-]+ recon ([0-9.eE+-]+)"
    loss = {int(m[1]): float(m[2]) for m in re.finditer(line, text, re.M)}
    if not {50, steps} <= loss.keys() or not all(math.isfinite(v) for v in loss.values()):
        sys.exit("a line of the training loss is missing")
    if not loss[steps] <= P.HALF * loss[50]:
        sys.exit(f"GATE: the training loss did not halve ({loss[50]} at step 50, {loss[steps]} at the end)")
    match = {"steps": [r["step"] for r in rows], "top1": [r["heldout"]["top1"]["mean"] for r in rows], "loss": [r["heldout"]["heldout_loss"] for r in rows]} if kind == "con" else None
    Path(out).write_text(json.dumps({"tag": tag, "training_loss": {"first": loss[50], "last": loss[steps]}, "matching": match}))
    print(f"{tag}: training loss {loss[50]:.3f} at step 50, {loss[steps]:.3f} at the end; settings as the pilot's but for the seed")


# --- the reads -------------------------------------------------------------------------------------------------------


def files_of(adni, tag, steps, every):
    if tag in PILOT:
        return P.files_of(adni, tag[: -len("_s42")], LAST, LAST)
    return {k: adni / f"stage364/exports/{tag}_step{k:05d}.npz" for k in range(0, steps + 1, every)}


def read(out, tag, adni, steps, every):
    """pilot355.read's and volume355's loops; the same people, folds, reader and resamples."""
    import code_to_code as T
    import core281
    import score260
    import score305
    import score345
    import spot340 as S
    import spots355

    split(tag)
    score345.UNITS = P.UNITS
    n, volume, own, _ = spots355.people_of(adni)
    ids = {s: np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in P.SPLITS}
    beside, alone, folds, m = score305.predict_blocks(P.UNITS + 1), score305.predict_blocks(P.UNITS), T.fold_list(len(own)), len(own) - n
    rows = np.vstack([np.arange(m), np.random.default_rng(P.SEED).integers(m, size=(P.DRAWS, m))])
    score260.CURRENT["label"] = tag
    at, r, brain = [], [], []
    for step, file in files_of(adni, tag, steps, every).items():
        if tag in PILOT and step != LAST:
            continue
        both = score345.codes(file, step, ids)
        for v in range(2):
            p = core281.cross_predict(np.column_stack([both[v], volume]), own[:, None], folds, beside)[1]
            r.append(S.r2(own[n:], p["kernel"][n:, 0], rows))
            if tag not in PILOT:
                p = core281.cross_predict(both[v], volume[:, None], folds, alone)[1]
                brain.append(S.r2(volume[n:], p["kernel"][n:, 0], rows))
        at.append(step)
        print(f"{tag} step {step}: read", flush=True)
    np.savez(out, steps=at, r=np.array(r).reshape(len(at), 2, -1), people=[n, m], **({} if tag in PILOT else {"volume": np.array(brain).reshape(len(at), 2, -1)}))


# --- the rule --------------------------------------------------------------------------------------------------------


def judge(con, ae, start):
    """con, ae: seeds x (1 + resamples) reads, the first column on the people as they are; start: the untrained networks' reads. The gap, its interval and the answer."""
    from scipy import stats

    pairs = con - ae
    each, whole = pairs[:, 0], pairs.mean(0)
    gap, people, luck = float(whole[0]), float(whole[1:].var(ddof=1)), float(each.var(ddof=1)) / len(each)
    v = people + luck
    df = v**2 / (people**2 / (P_PEOPLE - 1) + luck**2 / (len(each) - 1))
    half = float(stats.t.ppf(0.975, df)) * math.sqrt(v)
    low, high, floor = gap - half, gap + half, float(np.mean(start))
    if gap >= MARGIN and low > 0 and (each > 0).all() and con[:, 0].mean() >= floor + MARGIN:
        word = "contrastive leads"
    elif gap <= -MARGIN and high < 0 and (each < 0).all() and ae[:, 0].mean() >= floor + MARGIN:
        word = "the autoencoder leads"
    elif -MARGIN < low and high < MARGIN:
        word = "no difference that counts"
    else:
        word = "cannot tell"
    return {"gap": gap, "low": low, "high": high, "each": each.tolist(), "se_people": math.sqrt(people), "se_seeds": math.sqrt(luck), "df": float(df), "contrastive": float(con[:, 0].mean()), "autoencoder": float(ae[:, 0].mean()), "untrained": floor, "word": word}


def rule(out, adni):
    folder, bad, got = adni / "stage364", [], {}
    for t in RUNS + PILOT:
        file = folder / f"parts/{t}.npz"
        if not file.exists():
            raise SystemExit(f"REFUSED: {t} is not read")
        with np.load(file) as z:
            got[t] = {k: z[k] for k in z.files}
        if got[t]["r"].shape[2] != P.DRAWS + 1 or not np.isfinite(got[t]["r"]).all():
            bad.append(f"{t} is not whole")
    far = 0.0
    for t in PILOT:
        with np.load(adni / f"stage355/parts/{t[:-4]}.npz") as z:
            far = max(far, float(np.abs(z["r"][-1] - got[t]["r"][-1]).max()))
            got[t]["saved"] = z["r"]
    if not far <= NEAR:
        bad.append(f"the pilot's own runs read {far:.1e} away from stage 355's saved reads")
    curves = {t: json.loads((folder / f"curves/{t}.json").read_text()) for t in RUNS}
    for t in RUNS:
        steps, loss = got[t]["steps"].tolist(), curves[t]["training_loss"]
        if (steps[0], steps[-1], len(steps)) != (0, LAST, 11):
            bad.append(f"{t} is not whole")
        if not loss["last"] <= P.HALF * loss["first"]:
            bad.append(f"the training loss of {t} did not halve")
    if [int(x) for x in got[RUNS[0]]["people"]][1] != P_PEOPLE:
        bad.append(f"{got[RUNS[0]]['people'].tolist()} people")
    result = {"gates": bad}
    if not bad:
        last = lambda k, c, v: np.stack([got[f"{k}_{c}_s{s}"]["r"][-1, v] for s in SEEDS])
        cells = {}
        for c in STRENGTHS:
            for v, view in enumerate(VIEWS):
                con, ae = last("con", c, v), last("ae", c, v)
                start = [got[f"{k}_{c}_s{s}"]["r"][0, v, 0] for s in SEEDS for k in ("con", "ae")]
                cells[f"{c} {view}"] = {**judge(con, ae, start), "no negatives": judge(np.maximum(con, 0), np.maximum(ae, 0), start)}
                if (c, view) not in QUESTIONS.values():
                    cells[f"{c} {view}"].pop("word")
                cells[f"{c} {view}"]["no negatives"].pop("word")
        result.update(
            answers={q: cells[f"{c} {view}"]["word"] for q, (c, view) in QUESTIONS.items()},
            cells=cells,
            keeps={f"{k} {c}": sum(bool((got[f"{k}_{c}_s{s}"]["r"][-1, :, 0] >= KEEPS).all()) for s in SEEDS) for c in STRENGTHS for k in ("con", "ae")},
            reads={t: {"steps": got[t]["steps"].tolist(), **{view: got[t]["r"][:, v, 0].tolist() for v, view in enumerate(VIEWS)}, "last": [P.ends(got[t]["r"][-1, v]) for v in range(2)],
                       "volume": got[t]["volume"][:, :, 0].tolist(), "training_loss": curves[t]["training_loss"], "matching": curves[t]["matching"]} for t in RUNS},
            pilot={t: {"last": [P.ends(got[t]["saved"][-1, v]) for v in range(2)], "start": got[t]["saved"][0, :, 0].tolist()} for t in PILOT},
            pilot_distance=far,
        )
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    e = lambda x: f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"
    name = {"con": "contrastive", "ae": "autoencoder"}
    print("STAGE 364: stage 355's pilot with training seeds 1, 2, 3. Both questions were fixed after the pilot (seed 42) had suggested them.")
    for x in r["gates"]:
        print("GATE FAILS:", x)
    if r["gates"]:
        return print("NOTHING IS READ")
    print(f"All gates pass; the pilot's four runs read again within {r['pilot_distance']:.1e} of stage 355's reads.\n")
    for q, (c, view) in QUESTIONS.items():
        x = r["cells"][f"{c} {view}"]
        print(f"{q}. {'real contrast' if c == '32' else '4 times the contrast'}, {view.upper()}: {x['word'].upper()}. Gap {x['gap']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}] (per seed {', '.join(f'{y:+.3f}' for y in x['each'])}; "
              f"SE people {x['se_people']:.3f}, seeds {x['se_seeds']:.3f}, df {x['df']:.1f}); contrastive {x['contrastive']:.3f}, autoencoder {x['autoencoder']:.3f}, untrained {x['untrained']:.3f}")
    print("\nDescribed only: the other two cells, no verdict")
    for cell, x in r["cells"].items():
        if "word" not in x:
            print(f"{cell}: gap {x['gap']:+.3f} [{x['low']:+.3f}, {x['high']:+.3f}] (per seed {', '.join(f'{y:+.3f}' for y in x['each'])}); contrastive {x['contrastive']:.3f}, autoencoder {x['autoencoder']:.3f}, untrained {x['untrained']:.3f}")
    print("Gaps with negative reads counted as 0: " + "; ".join(f"{cell} {x['no negatives']['gap']:+.3f} [{x['no negatives']['low']:+.3f}, {x['no negatives']['high']:+.3f}]" for cell, x in r["cells"].items()))
    print(f"Runs that keep the spots (at least {KEEPS:.2f} in both scans), of 3: " + "; ".join(f"{name[k.split()[0]]} {k.split()[1]}: {n}" for k, n in r["keeps"].items()))
    print("\nR2 of the amount's own part, step 20,000 | T1 | FLAIR | untrained T1, FLAIR | brain volume T1, FLAIR | training loss, step 50 and last")
    for t in PILOT + RUNS:
        x = r["pilot"].get(t) or r["reads"][t]
        k, c, s = split(t)
        start = x["start"] if t in PILOT else [x["t1"][0], x["flair"][0]]
        more = "| (the pilot, not in the test)" if t in PILOT else f"| {x['volume'][-1][0]:.3f}, {x['volume'][-1][1]:.3f} | {x['training_loss']['first']:.3f}, {x['training_loss']['last']:.3f}"
        print(f"{c} {name[k]} seed {s} | {e(x['last'][0])} | {e(x['last'][1])} | {start[0]:.2f}, {start[1]:.2f} {more}")
    print("\nEvery saved step (T1 / FLAIR)")
    for t in RUNS:
        x = r["reads"][t]
        print(f"{t}: " + "  ".join(f"{s // 1000}k {a:.2f}/{b:.2f}" for s, a, b in zip(x["steps"], x["t1"], x["flair"])))
    print("\nHeld-out matching of the contrastive runs: top-1 at every saved step; held-out loss at the end")
    for t in RUNS:
        if t.startswith("con"):
            m = r["reads"][t]["matching"]
            print(f"{t}: " + " ".join(f"{x:.3f}" for x in m["top1"]) + f"; {m['loss'][-1]:.3f}")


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
