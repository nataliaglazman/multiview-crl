"""Check S12 (rules in HANDOFF section 5, written 2 Dec before this code ran): the crops this bank allows. CPU only.

S11's setting and loss (overlap_views.py, imported unchanged), with pairs that are crops of the bank seen in two
modalities. A block's width is the number of factors its crop shows. Arms:
  crops         ventricle {ventricle}, lesion {burden}, temporal {temporal, brain, thickness, sulcal, lr},
                cortex {brain, thickness, sulcal, lr}: blocks 1, 1, 5, 4 (11 units per set)
  crops_whole   the whole-brain pair reading all seven at 7 units, and the same four pairs (18 units per set)
  controlW      two whole views reading all seven, one encoder of width W per view (W = 11, 18)
Readouts on the 3,000 test subjects per set, as S11, on the code itself. Set A: the a views' blocks; set B: the b
views'. Ceiling readings: one per factor and side, from the whole view when the arm has one, else from READER's crop.
Described: each block's contents, and the one block step these crops order causally (burden's block residualized on
the ventricle's, burden's only parent), with the readouts again.

    python crop_views.py grid OUT_DIR [--arms ...] [--seeds 0 1 2 3 4 5] [--jobs 6] [--threads 2]
    python crop_views.py report OUT_DIR
    python crop_views.py smoke
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bank_like_sim as B
import overlap_views as O
import partial_views as P
import spectral_sim as S

GLOBAL = ["brain", "thickness", "sulcal", "lr"]
CROPS = {"ventricle": ["ventricle"], "lesion": ["burden"], "temporal": ["temporal"] + GLOBAL, "cortex": list(GLOBAL)}
READER = {"ventricle": "ventricle", "burden": "lesion", "temporal": "temporal", "brain": "cortex",
          "thickness": "cortex", "sulcal": "cortex", "lr": "cortex"}
ARMS = ("crops", "crops_whole", "control11", "control18")
MATCH = {"crops": "control11", "crops_whole": "control18"}


def design(arm):
    """Each pair's crop name, each view's factor names (two views per pair), each pair's shared factors, widths."""
    if arm.startswith("control"):
        return ["whole"], [list(B.NAMES), list(B.NAMES)], [list(B.NAMES)], [int(arm[len("control"):])]
    crops = ({"whole": list(B.NAMES)} if arm == "crops_whole" else {}) | CROPS
    names = list(crops)
    views = [list(crops[c]) for c in names for _ in (0, 1)]
    shared = [list(crops[c]) for c in names]
    return names, views, shared, [len(s) for s in shared]


def set_readings(reads, views, crops, side):
    """One reading per factor for a set: the whole view's when there is one, else READER's crop's."""
    out = []
    for f in B.NAMES:
        k = crops.index("whole" if "whole" in crops else READER[f])
        out.append(reads[2 * k + side][:, views[2 * k + side].index(f)])
    return torch.stack(out, 1)


def local_step(train, test, spans, crops):
    """Burden's block residualized on the ventricle's (fitted on training subjects); the other blocks unchanged."""
    (lb, hb), (lv, hv) = spans[crops.index("lesion")], spans[crops.index("ventricle")]
    out = test.copy()
    out[:, lb:hb] = test[:, lb:hb] - P.kfit(train[:, lv:hv], train[:, lb:hb]).predict(test[:, lv:hv]).reshape(
        len(test), -1)
    return out


def run(arm, seed, steps=None):
    B.OWN_SCALE = O.SCALE
    steps = steps or B.STEPS
    crops, views, shared, widths = design(arm)
    max_in = max(len(v) for v in views) + B.STYLE
    width = max(widths)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    mixes = [S.mixing(len(names) + B.STYLE, 400 + v) for v, names in enumerate(views)]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = B.content(B.TRAIN, data)
    x_train, _ = O.make_views(z_train, data, mixes, views, max_in)
    pairs = len(shared)
    enc = O.Encoders(len(views), max_in, width)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    w_t = torch.tensor(widths, dtype=torch.float32)
    mask = (torch.arange(width)[None, :] < w_t[:, None]).float()
    target = torch.arange(B.BATCH).repeat(pairs)
    perm, pos, trace = torch.randperm(B.TRAIN, generator=gen), 0, []
    for step in range(steps):  # overlap_views.run's loop, unchanged
        if pos + B.BATCH > B.TRAIN:
            perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
        idx = perm[pos : pos + B.BATCH]
        pos += B.BATCH
        u = enc(x_train[:, idx])
        u = (u - u.mean(1, keepdim=True)) / (u.std(1, keepdim=True) + 1e-6)
        a, b = u[0::2], u[1::2]
        d = (((a[:, :, None, :] - b[:, None, :, :]) ** 2) * mask[:, None, None, :]).sum(-1) / w_t[:, None, None]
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
    spans = O.spans_of(widths)
    result = {"arm": arm, "seed": seed, "scale": O.SCALE, "steps": steps, "crops": crops, "widths": widths,
              "shared": shared, "loss": trace, "sets": {}}
    for name, side in (("A", 0), ("B", 1)):
        tr = np.concatenate([e_train[2 * k + side, :, : widths[k]] for k in range(pairs)], 1)
        te = np.concatenate([e_test[2 * k + side, :, : widths[k]] for k in range(pairs)], 1)
        m, s = tr.mean(0), tr.std(0)
        tr, te = (tr - m) / s, (te - m) / s
        rte = set_readings(r_test, views, crops, side).numpy().astype(np.float64)
        rte = (rte - rte.mean(0)) / rte.std(0)
        ceiling = B.kernel_r2(rte, own)
        entry = {"ceiling": ceiling, "units": P.readout(te, own, ceiling),
                 "blocks": O.block_measures(te, spans, shared, z_test)}
        if "lesion" in crops:
            entry["local"] = P.readout(local_step(tr, te, spans, crops), own, ceiling)
        result["sets"][name] = entry
    for key in ("units", "local"):
        if key in result["sets"]["A"]:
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


def report(folder):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*_s*.json"))]
    print("== Check S12: the crops this bank allows (S11's setting at .4; 6 seeds per arm; on the code itself:")
    print("   complete = every own part's kernel R2 >= .7 of the readings' ceiling in both sets; holds = the linear")
    print("   rule in both sets). Per own part: kernel R2 / ceiling and linear R2, each the worse set, seed mean.")
    counts = {}
    for arm in ARMS:
        sel = [r for r in rows if r["arm"] == arm]
        if not sel:
            continue
        n = len(sel)
        blocks = ", ".join(f"{c} {w}" for c, w in zip(sel[0]["crops"], sel[0]["widths"]))
        print(f"\n   {arm} ({sum(sel[0]['widths'])} units per set; blocks {blocks}; {n} seeds)")
        keys = [("units", "the code")] + ([("local", "burden on ventricle")] if "local" in sel[0] else [])
        for key, label in keys:
            comp, hold = sum(r[key]["complete"] for r in sel), sum(r[key]["holds"] for r in sel)
            if key == "units":
                counts[arm] = (comp, hold, n)
            ratio = np.mean([[min(r["sets"][s][key]["kernel_r2"][j] / max(r["sets"][s]["ceiling"][j], 1e-6)
                                  for s in "AB") for j in range(len(B.NAMES))] for r in sel], 0)
            lin = np.mean([[min(r["sets"][s][key]["own_r2"][j] for s in "AB") for j in range(len(B.NAMES))]
                           for r in sel], 0)
            last = [min(r["sets"][s][key]["last"] for s in "AB") for r in sel]
            print(f"     {label:20s} complete {comp}/{n}, holds {hold}/{n}, last {min(last):.2f}-{max(last):.2f}")
            print("       kernel/ceiling " + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, ratio)))
            print("       linear R2      " + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, lin)))
        for k, (crop, names) in enumerate(zip(sel[0]["crops"], sel[0]["shared"])):
            contains = np.mean([[r["sets"][s]["blocks"][k]["contains"] for s in "AB"] for r in sel], (0, 1))
            pure = np.mean([np.mean(r["sets"][s]["blocks"][k]["pure"]) for r in sel for s in "AB"])
            print(f"       block {crop:9s} shares {'/'.join(nm[:5] for nm in names):34s} factors' R2 from it "
                  + " ".join(f"{x:.2f}" for x in contains) + f"; units explained by them {pure:.2f}")
        print("     final loss " + " ".join(f"{r['loss'][-1][1]:.3f}" for r in sel))
    print()
    for arm in ARMS:
        if arm in counts:
            c, h, n = counts[arm]
            short = "" if n == 6 else f" (only {n} runs: no verdict)"
            print(f"S12, {arm}: complete {c} of {n} {P.verdict(c, 5, 3)}; holds {h} of {n} {P.verdict(h, 5, 3)}{short}")
    print()
    proposed = False
    for arm, ctrl in MATCH.items():
        if arm in counts and ctrl in counts:
            for i, what in enumerate(("complete", "holds")):
                a, c = P.verdict(counts[arm][i], 5, 3), P.verdict(counts[ctrl][i], 5, 3)
                credit = ("the views' doing" if a == "works" and c == "fails" else
                          "the loss and width do it" if c == "works" else "not attributable")
                print(f"attribution, {arm} against {ctrl}, {what}: arm {a}, control {c}: {credit}")
            proposed |= P.verdict(counts[arm][1], 5, 3) == "works" and P.verdict(counts[ctrl][1], 5, 3) != "works"
    if all(a in counts and counts[a][2] == 6 for a in ARMS):
        print("\ndecision (fixed before): region crops on images "
              + ("are proposed: a crop arm holds and its control does not" if proposed else
                 "are not proposed: no crop arm holds where its control does not"))


def smoke():
    B.TRAIN, B.TEST = 300, 450
    for arm in ARMS:
        crops, views, shared, widths = design(arm)
        r = run(arm, 0, steps=30)
        print(arm, crops, "widths", widths, "units", r["units"], "local", r.get("local"),
              "ceiling", [round(x, 2) for x in r["sets"]["A"]["ceiling"]])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["grid", "report", "smoke"])
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--seeds", nargs="*", type=int, default=list(B.SEEDS))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    if a.cmd == "grid":
        grid(a.folder, a.arms, a.seeds, a.jobs, a.threads)
    elif a.cmd == "report":
        report(a.folder)
    else:
        smoke()


if __name__ == "__main__":
    main()
