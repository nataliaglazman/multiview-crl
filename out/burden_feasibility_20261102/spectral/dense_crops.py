"""Check S13 (rules in HANDOFF section 5, written 3 Dec about 10:26, before this code ran): S12's crops at the correct
dense size, one 7-unit code. CPU only.

S12's crops and views (crop_views.py) and S11's loss (overlap_views.py), imported unchanged, with one change: the code
is one 7-unit vector, one unit per factor, laid out as blocks ventricle 1, lesion 1, global 4 (brain, thickness,
sulcal, lr) and temporal 1. Each view's encoder writes only the blocks its crop shows, and any two views of a subject
that share a block are a positive pair on the units they share (S11's loss on those units; the mean over pairs, as
S12). So the temporal and cortex crops share one global block instead of keeping a copy each (S12: 11 units). Arms:
  dense_crops        S12's four crop pairs; the code per set is that side's ventricle and lesion units, the cortex
                     view's global block and the temporal view's seventh unit
  dense_crops_whole  the same pairs and the whole pair; the code per set is that side's whole view
  control7           two whole views at 7 units, through crop_views.run unchanged
Readouts as S12, on the 3,000 test subjects per set, on the code itself; the local step as S12.

    python dense_crops.py grid OUT_DIR [--arms ...] [--seeds 0 1 2 3 4 5] [--jobs 6] [--threads 2]
    python dense_crops.py report OUT_DIR [--s12 S12_DIR]
    python dense_crops.py smoke
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bank_like_sim as B
import crop_views as C
import overlap_views as O
import partial_views as P
import spectral_sim as S

BLOCKS = {"ventricle": ["ventricle"], "lesion": ["burden"], "global": list(C.GLOBAL), "temporal": ["temporal"]}
NAMES = list(BLOCKS)
WIDTHS = [len(f) for f in BLOCKS.values()]
SPANS = O.spans_of(WIDTHS)
UNITS = sum(WIDTHS)
SHOWS = {"ventricle": ["ventricle"], "lesion": ["lesion"], "temporal": ["global", "temporal"], "cortex": ["global"],
         "whole": NAMES}
SOURCE = {"ventricle": "ventricle", "lesion": "lesion", "global": "cortex", "temporal": "temporal"}
ARMS = ("dense_crops", "dense_crops_whole", "control7")
DENSE = ARMS[:2]


def design(arm):
    """Each view's crop, factor names and 0/1 mask over the 7 units; the crops in view order (two views each)."""
    crops = (["whole"] if arm == "dense_crops_whole" else []) + list(C.CROPS)  # S12's order, so S12's mixings
    factors = {**C.CROPS, "whole": list(B.NAMES)}
    for c in crops:
        assert sorted(factors[c]) == sorted(f for b in SHOWS[c] for f in BLOCKS[b]), c
    views = [list(factors[c]) for c in crops for _ in (0, 1)]
    masks = []
    for c in crops:
        m = np.zeros(UNITS)
        for b in SHOWS[c]:
            m[slice(*SPANS[NAMES.index(b)])] = 1
        masks += [m, m]
    return crops, views, np.array(masks)


def pairs_of(masks):
    """Every two views that share a unit: (i, j, the shared units' mask)."""
    out = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            m = masks[i] * masks[j]
            if m.sum() > 0:
                out.append((i, j, m))
    return out


def code_of(e, crops, arm, side):
    if arm == "dense_crops_whole":
        return e[2 * crops.index("whole") + side]
    out = np.zeros((e.shape[1], UNITS))
    for b, (lo, hi) in zip(NAMES, SPANS):
        out[:, lo:hi] = e[2 * crops.index(SOURCE[b]) + side][:, lo:hi]
    return out


def run(arm, seed, steps=None):
    if arm not in DENSE:
        return C.run(arm, seed, steps)
    B.OWN_SCALE = O.SCALE
    steps = steps or B.STEPS
    crops, views, masks = design(arm)
    pairs = pairs_of(masks)
    max_in = max(len(v) for v in views) + B.STYLE
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    mixes = [S.mixing(len(names) + B.STYLE, 400 + v) for v, names in enumerate(views)]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = B.content(B.TRAIN, data)
    x_train, _ = O.make_views(z_train, data, mixes, views, max_in)
    enc = O.Encoders(len(views), max_in, UNITS)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    first = torch.tensor([i for i, _, _ in pairs])
    second = torch.tensor([j for _, j, _ in pairs])
    mask = torch.tensor(np.array([m for _, _, m in pairs]), dtype=torch.float32)
    count = mask.sum(1)
    target = torch.arange(B.BATCH).repeat(len(pairs))
    perm, pos, trace = torch.randperm(B.TRAIN, generator=gen), 0, []
    for step in range(steps):  # crop_views.run's loop; the pairs and their units are the one change
        if pos + B.BATCH > B.TRAIN:
            perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
        idx = perm[pos : pos + B.BATCH]
        pos += B.BATCH
        u = enc(x_train[:, idx])
        u = (u - u.mean(1, keepdim=True)) / (u.std(1, keepdim=True) + 1e-6)
        a, b = u[first], u[second]
        d = (((a[:, :, None, :] - b[:, None, :, :]) ** 2) * mask[:, None, None, :]).sum(-1) / count[:, None, None]
        logits = -d / O.TAU
        loss = F.cross_entropy(logits.reshape(-1, B.BATCH), target) + F.cross_entropy(
            logits.transpose(1, 2).reshape(-1, B.BATCH), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == steps - 1:
            trace.append([step, round(float(loss), 4)])
    test = torch.Generator().manual_seed(20_005)
    z_test, own = B.content(B.TEST, test)
    x_test, r_test = O.make_views(z_test, test, mixes, views, max_in)
    with torch.no_grad():
        e_train, e_test = enc(x_train).numpy().astype(np.float64), enc(x_test).numpy().astype(np.float64)
    own, z_test = own.numpy().astype(np.float64), z_test.numpy().astype(np.float64)
    shared = list(BLOCKS.values())
    result = {"arm": arm, "seed": seed, "scale": O.SCALE, "steps": steps, "crops": NAMES, "widths": WIDTHS,
              "shared": shared, "views": crops, "pairs": [[int(i), int(j), m.astype(int).tolist()] for i, j, m in pairs],
              "loss": trace, "sets": {}}
    for name, side in (("A", 0), ("B", 1)):
        tr, te = code_of(e_train, crops, arm, side), code_of(e_test, crops, arm, side)
        m, s = tr.mean(0), tr.std(0)
        tr, te = (tr - m) / s, (te - m) / s
        rte = C.set_readings(r_test, views, crops, side).numpy().astype(np.float64)
        rte = (rte - rte.mean(0)) / rte.std(0)
        ceiling = B.kernel_r2(rte, own)
        result["sets"][name] = {"ceiling": ceiling, "units": P.readout(te, own, ceiling),
                                "blocks": O.block_measures(te, SPANS, shared, z_test),
                                "local": P.readout(C.local_step(tr, te, SPANS, NAMES), own, ceiling)}
    for key in ("units", "local"):
        result[key] = {k: all(result["sets"][s][key][k] for s in "AB") for k in ("holds", "complete")}
    return result


def _job(job):
    arm, seed, out, threads = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    r = run(arm, seed)
    out.write_text(json.dumps(r, indent=1))
    last = min(r["sets"][s]["units"]["last"] for s in "AB")
    return f"{arm} seed {seed}: complete {r['units']['complete']}, holds {r['units']['holds']}, last {last:.2f}"


def grid(folder, arms, seeds, jobs, threads):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(arm, sd, folder / f"{arm}_s{sd}.json", threads) for arm in arms for sd in seeds]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(line, flush=True)


def summary(rows, key):
    n = len(rows)
    comp, hold = sum(r[key]["complete"] for r in rows), sum(r[key]["holds"] for r in rows)
    ratio = np.mean([[min(r["sets"][s][key]["kernel_r2"][j] / max(r["sets"][s]["ceiling"][j], 1e-6) for s in "AB")
                      for j in range(len(B.NAMES))] for r in rows], 0)
    lin = np.mean([[min(r["sets"][s][key]["own_r2"][j] for s in "AB") for j in range(len(B.NAMES))] for r in rows], 0)
    last = [min(r["sets"][s][key]["last"] for s in "AB") for r in rows]
    return comp, hold, n, ratio, lin, last


def report(folder, s12=None):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*_s*.json"))]
    print("== Check S13: S12's crops at the correct dense size, one 7-unit code (S11's setting at .4; 6 seeds per arm;")
    print("   on the code itself: complete = every own part's kernel R2 >= .7 of the readings' ceiling in both sets;")
    print("   holds = the linear rule in both sets). Per own part: kernel R2 / ceiling and linear R2, each the worse")
    print("   set, seed mean.")
    counts = {}
    for arm in ARMS:
        sel = [r for r in rows if r["arm"] == arm]
        if not sel:
            continue
        blocks = ", ".join(f"{c} {w}" for c, w in zip(sel[0]["crops"], sel[0]["widths"]))
        print(f"\n   {arm} ({sum(sel[0]['widths'])} units per set; blocks {blocks}; {len(sel)} seeds)")
        keys = [("units", "the code")] + ([("local", "burden on ventricle")] if "local" in sel[0] else [])
        for key, label in keys:
            comp, hold, n, ratio, lin, last = summary(sel, key)
            if key == "units":
                counts[arm] = (comp, hold, n)
            print(f"     {label:20s} complete {comp}/{n}, holds {hold}/{n}, last {min(last):.2f}-{max(last):.2f}")
            print("       kernel/ceiling " + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, ratio)))
            print("       linear R2      " + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, lin)))
        for k, (crop, names) in enumerate(zip(sel[0]["crops"], sel[0]["shared"])):
            contains = np.mean([[r["sets"][s]["blocks"][k]["contains"] for s in "AB"] for r in sel], (0, 1))
            pure = np.mean([np.mean(r["sets"][s]["blocks"][k]["pure"]) for r in sel for s in "AB"])
            print(f"       block {crop:9s} shares {'/'.join(nm[:5] for nm in names):34s} factors' R2 from it "
                  + " ".join(f"{x:.2f}" for x in np.atleast_1d(contains)) + f"; units explained by them {pure:.2f}")
        print("     final loss " + " ".join(f"{r['loss'][-1][1]:.3f}" for r in sel))
    if s12 is not None:
        print("\n   beside them, S12 (described):")
        old = [json.loads(p.read_text()) for p in sorted(Path(s12).glob("*_s*.json"))]
        for arm in C.ARMS:
            sel = [r for r in old if r["arm"] == arm]
            if sel:
                comp, hold, n, _, lin, last = summary(sel, "units")
                print(f"     S12 {arm:12s} ({sum(sel[0]['widths'])} units) complete {comp}/{n}, holds {hold}/{n}, last "
                      f"{min(last):.2f}-{max(last):.2f}; linear R2 " + " ".join(f"{x:.2f}" for x in lin))
    print()
    for arm in ARMS:
        if arm in counts:
            c, h, n = counts[arm]
            short = "" if n == 6 else f" (only {n} runs: no verdict)"
            print(f"S13, {arm}: complete {c} of {n} {P.verdict(c, 5, 3)}; holds {h} of {n} {P.verdict(h, 5, 3)}{short}")
    print()
    proposed = False
    if "control7" in counts:
        for arm in DENSE:
            if arm not in counts:
                continue
            for i, what in enumerate(("complete", "holds")):
                a, c = P.verdict(counts[arm][i], 5, 3), P.verdict(counts["control7"][i], 5, 3)
                credit = ("the views' doing" if a == "works" and c == "fails" else
                          "the loss and width do it" if c == "works" else "not attributable")
                print(f"attribution, {arm} against control7, {what}: arm {a}, control {c}: {credit}")
            proposed |= (P.verdict(counts[arm][1], 5, 3) == "works"
                         and P.verdict(counts["control7"][1], 5, 3) != "works")
    if all(a in counts and counts[a][2] == 6 for a in ARMS):
        print("\ndecision (fixed before): region crops "
              + ("are proposed for images: a dense arm holds and control 7 does not" if proposed else
                 "stay dropped at both sizes: no dense arm holds where control 7 does not"))


def smoke():
    B.TRAIN, B.TEST = 300, 450
    for arm in ARMS:
        r = run(arm, 0, steps=30)
        extra = f" pairs {len(r['pairs'])} views {r['views']}" if arm in DENSE else ""
        print(arm, "widths", r["widths"], "units", r["units"], "local", r.get("local"),
              "ceiling", [round(x, 2) for x in r["sets"]["A"]["ceiling"]] + [extra])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["grid", "report", "smoke"])
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--seeds", nargs="*", type=int, default=list(B.SEEDS))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--s12", type=Path)
    a = p.parse_args()
    if a.cmd == "grid":
        grid(a.folder, a.arms, a.seeds, a.jobs, a.threads)
    elif a.cmd == "report":
        report(a.folder, a.s12)
    else:
        smoke()


if __name__ == "__main__":
    main()
