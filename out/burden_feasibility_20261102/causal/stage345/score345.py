"""Stage 345 (rules: NOTES.md): does stage 330's region network keep the amount that 4 drawn spots share, in the 1 mm scans and in the same scans blurred to 2 mm?

  python score345.py list                                                      the parts: one per run, then the networks that never saw a spot
  python score345.py read OUT.npz PART --adni A                                the amount's own part, read from the codes of every saved step
  python score345.py rule OUT.json --adni A --parts DIR --reads STAGE343_READ.json --plant PLANT.json       the gates and the rules; prints them

The reader is the project's own for ADNI codes (stage 305's, in stage 281's five folds over all people): ridge, then an RBF kernel on what the ridge leaves. Brain volume
stands beside a code's 32 units as a 33rd column. The score is R2 in the people that no network trained on. Group results only: no subject ID, no per-person value.
"""

import argparse
import json
from pathlib import Path

import numpy as np

ARMS, KINDS, SEEDS = {"sharp": "F16", "blurred": "B16"}, {"alike": "codebatch", "random": "uniform"}, ("42", "1", "2", "3", "4")
SPLITS, VIEWS = ("train", "val", "test"), ("t1", "flair")
STEPS, EVERY, UNITS, DRAWS, SEED = 20000, 2000, 32, 1000, 345
KEPT, GAP, NOTHING, MOST, FEW = 0.40, 0.10, 0.05, 4, 1  # kept: both scans read this; the gap that counts; the most a code without spots may read; runs of five
CONTROLS = {f"nospot_{d}_s{s}": (ARMS[d], s) for d, s in (("sharp", "42"), ("sharp", "1"), ("sharp", "2"), ("blurred", "42"))}
RUNS = {f"{d}_{k}_s{s}": (d, k, s) for k in KINDS for d in ARMS for s in SEEDS}


def run_name(detail, kind, seed):
    return f"adni_n4_192_{ARMS[detail]}_g02_spots4_{kind}_{KINDS[kind]}_predict0_c32_20k_j3_aeenc_scanonly_s{seed}"


def files_of(adni, part):
    """{step: the export}; a control only at its own stopping point."""
    if part in CONTROLS:
        arm, s = CONTROLS[part]
        stop = json.loads((adni / f"stage330/curves/{arm}_g02_s{s}.json").read_text())["stop"]
        return {stop: adni / f"stage330/exports/adni_n4_192_{arm}_g02_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}_step{stop:05d}.npz"}
    return {k: adni / f"stage345/exports/{run_name(*RUNS[part])}_step{k:05d}.npz" for k in range(0, STEPS + 1, EVERY)}


def codes(file, step, ids):
    """2 scans x people x 32 units, in the bank's order."""
    with np.load(file) as d:
        if int(json.loads(str(d["meta"]))["step"]) != step:
            raise SystemExit(f"{file.name}: another step")
        for s in SPLITS:
            if not np.array_equal(d[f"ids_{s}"].astype(str), ids[s]):
                raise SystemExit(f"{file.name}: other people, or another order")
        x = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1).astype(np.float64)
    if x.shape != (2, sum(map(len, ids.values())), UNITS) or not np.isfinite(x).all():
        raise SystemExit(f"{file.name}: {x.shape}")
    return x


def people(adni):
    """Training people first: how many, brain volume, the amount's own part (stage 343's draw), and the ids by split."""
    import spot340 as S
    import spots343

    S.SEED = spots343.SEED
    n, volume, own, _ = S.people_of(adni)
    return n, volume, own, {s: np.load(adni / f"bank_n4_192/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS}


def draws(m):
    return np.vstack([np.arange(m), np.random.default_rng(SEED).integers(m, size=(DRAWS, m))])


def read(out, part, adni):
    import code_to_code as T
    import core281
    import score260
    import score305
    import spot340 as S

    n, volume, own, ids = people(adni)
    predict, folds, rows = score305.predict_blocks(UNITS + 1), T.fold_list(len(own)), draws(len(own) - n)
    score260.CURRENT["label"] = part
    steps, r, linear = [], [], []
    for step, file in files_of(adni, part).items():
        both = codes(file, step, ids)
        for v in range(2):
            y, p = core281.cross_predict(np.column_stack([both[v], volume]), own[:, None], folds, predict)
            assert np.array_equal(y[:, 0], own)
            r.append(S.r2(own[n:], p["kernel"][n:, 0], rows))
            linear.append(S.r2(own[n:], p["linear"][n:, 0], rows[:1])[0])
        steps.append(step)
        print(f"{part} step {step}: T1 {r[-2][0]:.3f}, FLAIR {r[-1][0]:.3f}; with a ridge alone {linear[-2]:.3f}, {linear[-1]:.3f}", flush=True)
    np.savez(out, steps=steps, r=np.array(r).reshape(len(steps), 2, -1), linear=np.array(linear).reshape(len(steps), 2), people=[n, len(own) - n])


# --- the rules -------------------------------------------------------------------------------------------------------


def ends(x):
    return [float(x[0]), *(float(q) for q in np.percentile(x[1:], [2.5, 97.5]))]


def verdict(sharp, blurred, gap):
    """sharp, blurred: how many of the five runs kept the amount."""
    if sharp >= MOST and blurred <= FEW and gap[0] >= GAP and gap[1] > 0:
        return "1 MM DETAIL HELPS THE MODEL KEEP THE FACTOR"
    if min(sharp, blurred) >= MOST:
        return "KEPT WITHOUT 1 MM DETAIL"
    if max(sharp, blurred) <= FEW:
        return "LOST EITHER WAY"
    return "NOT SETTLED"


def compare(at):
    """at: {detail: runs x scans x (1 + draws)}. The gap of the mean reads; people and runs are drawn again, a run's number at the same time in both."""
    again = np.vstack([np.arange(len(SEEDS)), np.random.default_rng(SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))])
    mean = {d: x.mean(1) for d, x in at.items()}  # runs x (1 + draws)
    gap = np.array([(mean["sharp"][again[b], b] - mean["blurred"][again[b], b]).mean() for b in range(1 + DRAWS)])
    kept = {d: int((x[..., 0].min(1) >= KEPT).sum()) for d, x in at.items()}
    return {"gap": ends(gap), "kept": kept, "verdict": verdict(kept["sharp"], kept["blurred"], ends(gap))}


def rule(out, adni, parts, reads_file, plant_file):
    labelled, plant = json.loads(reads_file.read_text())["reads"], json.loads(plant_file.read_text())
    curves = {p: json.loads((adni / f"stage345/curves/{p}.json").read_text()) for p in RUNS}
    got = {}
    for p in [*RUNS, *CONTROLS]:
        with np.load(Path(parts) / f"{p}.npz") as z:
            got[p] = {"steps": z["steps"].tolist(), "r": z["r"], "people": z["people"].tolist()}
    steps = list(range(0, STEPS + 1, EVERY))
    bad = []
    for v in VIEWS:
        for d in ARMS:
            if not abs(plant["reader"][f"{v}; {d}"] - labelled[f"{v}; {d}; 4"]["r2"][0]) <= 1e-3:
                bad.append(f"P: the scans' spots are not stage 343's ({v}, {d})")
    for p, (d, k, s) in RUNS.items():
        c = curves[p]
        if (c["arm"], c["kind"], str(c["seed"])) != (ARMS[d], k, s) or [x["step"] for x in c["curve"]] != steps or got[p]["steps"] != steps:
            bad.append(f"T: {p} is not whole")
        if not c["training_loss"]["last"] <= c["training_loss"]["first"] / 2:
            bad.append(f"T: the training loss of {p} did not halve ({c['training_loss']['first']} -> {c['training_loss']['last']})")
        if got[p]["r"][0, :, 0].min() >= KEPT:
            bad.append(f"U: the untrained network of {p} keeps the amount")
    for p in CONTROLS:
        if not got[p]["r"][0, :, 0].max() <= NOTHING:
            bad.append(f"N: {p} reads {got[p]['r'][0, :, 0].max():.3f} of an amount it never saw")
    stop = {p: c["stop"] for p, c in curves.items()}
    pick = lambda d, k, step: np.array([got[f"{d}_{k}_s{s}"]["r"][steps.index(stop[f"{d}_{k}_s{s}"] if step == "stop" else step)] for s in SEEDS])
    at = {k: {d: pick(d, k, "stop") for d in ARMS} for k in KINDS}
    level = {k: float(np.mean([x[..., 0].mean() for x in at[k].values()])) for k in KINDS}
    chosen = max(KINDS, key=level.get)
    answer = {k: compare(at[k]) for k in KINDS}
    end = {k: compare({d: pick(d, k, STEPS) for d in ARMS}) for k in KINDS}
    result = {
        "gates": bad, "people": got["sharp_alike_s42"]["people"], "stop": stop, "level": level, "chosen": chosen, "answer": answer, "at_the_last_step": end,
        "reads": {p: {"steps": g["steps"], "t1": g["r"][:, 0, 0].tolist(), "flair": g["r"][:, 1, 0].tolist()} for p, g in got.items()},
        "training_loss": {p: c["training_loss"] for p, c in curves.items()},
        "labelled": {f"{v}; {d}": labelled[f"{v}; {d}; 4"]["r2"] for v in VIEWS for d in ARMS},
        "conditions": {f"{d}; {k}": {v: ends(at[k][d][:, i].mean(0)) for i, v in enumerate(VIEWS)} for k in KINDS for d in ARMS},
    }
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    f = lambda x: f"{x:.2f}".replace("0.", ".", 1) if abs(x) < 1 else f"{x:.2f}"
    e = lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
    print(f"STAGE 345, step 2 of the several-spots test (the single spot stopped twice before it). {r['people'][0]} training people, {r['people'][1]} that no network trained on.")
    for x in r["gates"]:
        print("GATE FAILS:", x)
    if r["gates"]:
        return print("NOTHING IS READ")
    print("All gates pass.\n\nRead: R2 of the amount's own part, brain volume given. Kept: at least .40 from T1 and from FLAIR. Five runs a row.\n")
    print("batches | scans | T1 | FLAIR | kept | T1 at .40 | FLAIR at .40 | T1 and FLAIR untrained | of the labelled reader: T1, FLAIR")
    for k in KINDS:
        for d in ARMS:
            runs = [f"{d}_{k}_s{s}" for s in SEEDS]
            x = np.array([[r["reads"][p][v][r["reads"][p]["steps"].index(r["stop"][p])] for v in VIEWS] for p in runs])
            u = np.array([[r["reads"][p][v][0] for v in VIEWS] for p in runs]).mean(0)
            share = [x[:, i].mean() / r["labelled"][f"{v}; {d}"][0] for i, v in enumerate(VIEWS)]
            print(f"{k} | {d} | {f(x[:, 0].mean())} ({', '.join(map(f, x[:, 0]))}) | {f(x[:, 1].mean())} ({', '.join(map(f, x[:, 1]))}) | {r['answer'][k]['kept'][d]} of 5 | "
                  f"{int((x[:, 0] >= KEPT).sum())} | {int((x[:, 1] >= KEPT).sum())} | {f(u[0])}, {f(u[1])} | {share[0]:.0%}, {share[1]:.0%}")
    c = r["chosen"]
    print(f"\nTHE KIND OF BATCH FOR THE VERDICT: {c} (mean read {r['level'][c]:.3f}; the other {min(r['level'].values()):.3f})")
    print(f"sharp minus blurred: {e(r['answer'][c]['gap'])}")
    print("VERDICT:", r["answer"][c]["verdict"])
    other = next(k for k in KINDS if k != c)
    print(f"\nBeside the rule\nthe other kind, {other}: sharp minus blurred {e(r['answer'][other]['gap'])}, kept {r['answer'][other]['kept']['sharp']} and {r['answer'][other]['kept']['blurred']} of 5")
    for k in KINDS:
        a = r["at_the_last_step"][k]
        print(f"at step {STEPS}, {k}: kept {a['kept']['sharp']} (sharp) and {a['kept']['blurred']} (blurred) of 5; sharp minus blurred {e(a['gap'])}")
    print("\nThe mean read of five runs at every saved step (T1 / FLAIR)")
    for k in KINDS:
        for d in ARMS:
            x = np.array([[r["reads"][f"{d}_{k}_s{s}"][v] for v in VIEWS] for s in SEEDS]).mean(0)
            print(f"{k}, {d}: " + "  ".join(f"{step // 1000}k {f(a)}/{f(b)}" for step, a, b in zip(r["reads"][f"{d}_{k}_s42"]["steps"], *x)))
    print("\nstopping points: " + "; ".join(f"{k}, {d} {', '.join(str(r['stop'][f'{d}_{k}_s{s}']) for s in SEEDS)}" for k in KINDS for d in ARMS))
    print("networks that never saw a spot: " + ", ".join(f"{p} {f(r['reads'][p]['t1'][0])}/{f(r['reads'][p]['flair'][0])}" for p in CONTROLS))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("list", "read", "rule"))
    p.add_argument("out", type=Path, nargs="?")
    p.add_argument("part", nargs="?")
    for name in ("--adni", "--parts", "--reads", "--plant"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    if a.what == "list":
        print("\n".join([*RUNS, *CONTROLS]))
    elif a.what == "read":
        read(a.out, a.part, a.adni)
    else:
        rule(a.out, a.adni, a.parts, a.reads, a.plant)
