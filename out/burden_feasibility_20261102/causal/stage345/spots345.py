"""Stage 345 (rules: NOTES.md), step 2 of stage 343: region g02 of the real 1 mm scans with 4 spots drawn in, for stage 330's region network.

  python spots345.py plant OUT.json --adni A --place STAGE343_PLACE.json --reads STAGE343_READ.json     the region's cuts with the spots (CPU, once), and their gates
  python spots345.py train ARM CUTS CLEAN_CUTS PLACE BANK_2MM BANK RUN cold STEPS EVERY ...              stage 301's warm.py, reading CUTS through stage 330's window
  python spots345.py curve REPORT.json LOG ARM KIND SEED STEPS EVERY OUT.json                            a run's curve; prints its stopping point

ARM: F16 (the 1 mm scans) or B16 (blurred to 2 mm). KIND: alike (batches of similar people) or random. The export is stage 330's own (window330.py export) on CUTS.
The spots are drawn before the blurring, as in stage 343. What is printed or saved here is about groups; the cuts stay on the cluster.
"""

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np

import window330 as W

REGION, COUNT, SPOTS = "g02", 16, 4
SPLITS, VIEWS = ("train", "val", "test"), ("t1", "flair")
KINDS = {"alike": {"uniform": "False", "code_neighbours": "31"}, "random": {"uniform": "True", "code_neighbours": "None", "code_batches": "0"}}


def refuse(why):
    raise SystemExit(f"REFUSED: {why}")


def spot_boxes(spot):
    """The 5 x 5 x 5 voxels around each of the spots, inside the region's box."""
    _, mask = W.region_mask(COUNT, REGION)
    box = W.box_of(mask)
    at = np.array(spot["voxels"][:SPOTS]) - [s.start for s in box]
    return mask[box], [tuple(slice(int(a) - 2, int(a) + 3) for a in v) for v in at], at


# --- the cuts with the spots -----------------------------------------------------------------------------------------


def plant(out, adni, place_file, reads_file):
    """Stage 343's own lines (spots343.read) for 4 spots, written to files; then its reader on those files must give its numbers."""
    from scipy.stats import norm

    import spot340 as S
    import spots343 as R

    spot = json.loads(place_file.read_text())
    if spot["region"] != REGION:
        refuse(f"the spots lie in {spot['region']}")
    S.SEED = R.SEED
    n, volume, own, value = S.people_of(adni)
    amount, shape = norm.cdf(value), S.ball()
    inside, here, at = spot_boxes(spot)
    touched = np.zeros(inside.shape, dtype=bool)
    for h in here:
        if touched[h].any():
            refuse("two spots overlap")
        touched[h] |= shape > 0
    if not inside[touched].all():
        refuse("a spot leaves the region")
    cuts, first = Path(out).parent / "boxes", 0
    cuts.mkdir(parents=True, exist_ok=True)
    result = {"region": REGION, "voxels": spot["voxels"][:SPOTS], "voxels_changed": int(touched.sum()), "people": [], "files": {}, "reader": {}}
    for split in SPLITS:
        people = len(np.load(adni / f"bank_n4_192/{split}_ids.npy", allow_pickle=True))
        for view in VIEWS:
            clean = np.load(W.cut_file(adni / "stage330/boxes", COUNT, REGION, split, view))
            if clean.shape != (people, *inside.shape):
                refuse(f"stage 330's cut of {split} {view} is {clean.shape}")
            x, share, full = clean.copy(), amount[first : first + people], S.SIGN[view] * spot[view][1]
            for h in here:
                x[(slice(None), *h)] = (x[(slice(None), *h)].astype(np.float32) + full * share[:, None, None, None] * shape).astype(x.dtype)
            if not np.array_equal(x[:, ~touched], clean[:, ~touched]):
                refuse("a voxel outside the spots changed")
            for h in here:  # and inside them by the amount, up to the scans' own rounding
                want = full * share[:, None, None, None] * shape
                error = np.abs(x[(slice(None), *h)].astype(np.float64) - clean[(slice(None), *h)] - want)
                if error.max() > 0.01:
                    refuse(f"a spot is off by {error.max():.3f}")
            path = W.cut_file(cuts, COUNT, REGION, split, view)
            with open(f"{path}.part", "wb") as f:
                np.save(f, x)
            os.replace(f"{path}.part", path)
            result["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
            print(f"PLANTED {split} {view}: {people} scans, {int(touched.sum())} voxels changed in each, the mean change of the middle voxels "
                  f"{np.mean([(x[(slice(None), *v)].astype(np.float64) - clean[(slice(None), *v)]).mean() for v in at]):+.3f}", flush=True)
        result["people"].append(people)
        first += people
    if first != len(own) or result["people"][0] != n:
        refuse("other people than stage 343's")
    saved = json.loads(reads_file.read_text())["reads"]
    rows = np.arange(len(own) - n)[None]
    cubes = [tuple(slice(int(a) - S.CUBE, int(a) + S.CUBE + 1) for a in v) for v in at]
    for view in VIEWS:
        x = np.concatenate([np.load(W.cut_file(cuts, COUNT, REGION, split, view)) for split in SPLITS])
        for kind in ("sharp", "blurred"):
            if kind == "blurred":
                for i in range(len(x)):
                    x[i] = W.blurred(x[i])
            look = [x[(slice(None), *c)].reshape(len(x), -1).astype(np.float64) for c in cubes]
            kernels = {"same": S.kernel_parts(np.mean(look, 0), n), "each": S.kernel_parts(np.hstack(look), n), "region": S.kernel_parts(x[:, inside].astype(np.float32), n)}
            got, was = float(S.r2(own[n:], R.fit(kernels, volume, own, n)[0], rows)[0]), saved[f"{view}; {kind}; {SPOTS}"]["r2"][0]
            result["reader"][f"{view}; {kind}"] = got
            print(f"READER {view} {kind}: {got:.4f}, stage 343 {was:.4f}", flush=True)
            if not abs(got - was) <= 1e-3:
                refuse("the files do not hold the spots that stage 343 read")
    Path(out).write_text(json.dumps(result, indent=1) + "\n")
    print("PLANT DONE", flush=True)


# --- the training ----------------------------------------------------------------------------------------------------


def spot_gate(before, after, root, t1key, device, place_file, shift, turn):
    """The windows with and without spots, on 8 training and 8 validation people: they differ at the spots only (in a blurred arm: in the 2 mm blocks that hold them),
    and there T1 is darker and FLAIR brighter. The largest random shift (voxels) and turns (degrees, about three axes) can't move a spot out of the window."""
    inside, here, _ = spot_boxes(json.loads(Path(place_file).read_text()))
    import spot340 as S

    may = np.zeros(inside.shape, dtype=bool)
    for h in here:
        may[h] |= S.ball() > 0
    if after.blur:
        may = W.block_means(may.astype(np.float32) + 2).repeat(2, 0).repeat(2, 1).repeat(2, 2) > 2  # + 2: every voxel counts as brain
    window = np.zeros((after.edge,) * 3, dtype=bool)
    window[after.place] = may
    at = np.argwhere(window)
    moves = shift + 3 * math.radians(turn) * np.linalg.norm(at - (after.edge - 1) / 2, axis=1)
    if not (np.minimum(at, after.edge - 1 - at).min(1) > moves).all():
        refuse("gate S: a random shift or turn can move a spot out of the window")
    people, change = 0, {}
    for split in ("train", "val"):
        banks = [b(root, split, t1key, None, False, real=True) for b in (before, after)]
        rows = np.unique(np.linspace(0, len(banks[0]) - 1, 8).astype(int))
        a, b = (bank.images(rows, device)[:, 0].cpu().numpy() for bank in banks)
        for v, (view, sign) in enumerate(S.SIGN.items()):
            d = (b - a)[v * len(rows) : (v + 1) * len(rows)]
            if d[:, ~window].any():
                refuse(f"gate S: {split} {view} differs outside the spots")
            mean = sign * d[:, window].mean(1)
            if (mean < 0).any() or not mean.mean() > 0:  # a person with almost no amount may round to no change
                refuse(f"gate S: the spots are missing or of the wrong sign in {split} {view}")
            change.setdefault(view, []).extend(mean)
        people += len(rows)
    return people, {view: float(np.mean(x)) for view, x in change.items()}


def train(arm, cuts, clean, place_file, root_2mm, arguments):
    import warm

    have = hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12]
    if have != W.TRAINER_SHA:
        refuse(f"{warm.__file__} is {have}, not stage 301's {W.TRAINER_SHA}")
    bank, run = arguments[0], arguments[1]
    if not W.named(run, arm, REGION) or f"_spots{SPOTS}_" not in Path(run).name:
        refuse(f"{Path(run).name} is not named for {arm} {REGION} with {SPOTS} spots")
    t1key, device = arguments[arguments.index("--t1key") + 1], warm.pick_device()
    scans, ae_arm = warm.Bank, warm.ae_arm
    W.replace(warm, clean, arm, REGION)
    people, lowest, empty = W.check(warm.Bank, bank, root_2mm, t1key, device)  # stage 330's gate M, on its own cuts
    before, warm.Bank, warm.ae_arm = warm.Bank, scans, ae_arm
    W.replace(warm, cuts, arm, REGION)  # the same window, on the cuts with the spots
    seen, change = spot_gate(before, warm.Bank, bank, t1key, device, place_file, *(float(arguments[arguments.index(x) + 1]) for x in ("--jitter", "--rotate")))
    before.held.clear()
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.empty_cache()
    print(f"arm {arm} region {REGION}, {SPOTS} spots: {int(warm.Bank.mask.sum())} voxels in a window of {warm.Bank.edge},"
          f" {'blurred to 2 mm detail' if warm.Bank.blur else '1 mm detail'}; gate M passes on {people} people without the spots"
          f" (lowest r with the 2 mm scans {lowest:.4f}; {empty} of their scans hold no brain there); gate S passes on {seen} people"
          f" (mean change at the spots: T1 {-change['t1']:+.3f}, FLAIR {change['flair']:+.3f})", flush=True)
    sys.argv = [warm.__file__, *arguments]
    return warm.main()


# --- a run's curve ---------------------------------------------------------------------------------------------------


def curve(report, log, arm, kind, seed, steps, every, out):
    """Stage 330's curve330.py for both kinds of batch: the lowest held-out loss among the checkpoints, the earlier on a tie."""
    steps, every = int(steps), int(every)
    loaded = json.load(open(report))
    args = loaded["args"]
    want = {"content_units": "32", "cut_residual": "True", "backbone": "ae", "seed": seed, "steps": str(steps), "t1key": "t1", "residual": "False", "real": "True",
            "jitter": "3", "rotate": "3", "patch_weight": "0", "predict_weight": "0", "contrastive_loss_type": "infonce", "recon_only": "False", **KINDS[kind]}
    wrong = {k: args.get(k) for k, v in want.items() if str(args.get(k)).removesuffix(".0") != v}
    if kind == "alike" and args["code_batches"] == "0":
        wrong["code_batches"] = "0"
    if wrong or f"_{arm}_{REGION}_spots{SPOTS}_{kind}_" not in args["out"] or not args["bank"].rstrip("/").endswith("bank_n4_192"):
        sys.exit(f"the report is of another command: {wrong or (args['out'], args['bank'])}")
    rows = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "top1": r["heldout"]["top1"]["mean"], "train_top1": r["heldout"]["train_top1"]["mean"],
             "subjects": r["heldout"]["subjects"], "effective_rank": r["heldout"]["effective_rank"]} for r in loaded["history"]]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)):
        sys.exit(f"evaluations at {[r['step'] for r in rows]}")
    if not all(math.isfinite(r["heldout_loss"]) for r in rows):
        sys.exit("a held-out loss is not finite")
    loss = {int(m[1]): float(m[2]) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)", open(log, errors="replace").read(), re.M)}
    if not {50, steps} <= loss.keys():
        sys.exit("the log lacks the training loss at step 50 or at the end")
    stop = min((r["heldout_loss"], r["step"]) for r in rows if r["step"] > 0)[1]
    json.dump({"arm": arm, "kind": kind, "seed": int(seed), "stop": stop, "curve": rows, "training_loss": {"first": loss[50], "last": loss[steps]}}, open(out, "w"), indent=1)
    print(stop)


if __name__ == "__main__":
    what, rest = (sys.argv[1:2] or [""])[0], sys.argv[2:]
    if what == "plant":
        import argparse

        p = argparse.ArgumentParser()
        p.add_argument("out", type=Path)
        for name in ("--adni", "--place", "--reads"):
            p.add_argument(name, type=Path, required=True)
        a = p.parse_args(rest)
        plant(a.out, a.adni, a.place, a.reads)
    elif what == "train":
        sys.exit(train(*rest[:5], rest[5:]))
    elif what == "curve":
        curve(*rest)
    else:
        sys.exit(__doc__)
