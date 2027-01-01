"""Stage 420 (rules: causal/stage420/NOTES.md): the two new kinds of network, on stage 333's whole 2 mm scans.

  python whole420.py train HOW LOOK BANK RUN cold STEPS EVERY ...      HOW: w4, w0 (gate P) or share=NUMBER; LOOK: second or same. stage 420's warm.py first on PYTHONPATH, then stages 415, 305, 333
  python whole420.py same OLD_LOG OLD_REPORT REPEAT_LOG OUT.json       gate P: weight 0 against the partner's own first 500 steps (stage 333's or 344's)
  python whole420.py share RUN OUT.json [BATCHES]                      the small matches' part of the gradient at the code in one of stage 415's runs, over its ten saved networks
  python whole420.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY SETTINGS OUT.json      gate T: the run is its partner's but for the small matches; writes its curves
Totals only.
"""
import json
import math
import os
import re
import sys
from pathlib import Path

TRAINER_SHA = "554f7c5bbcae"  # stage 420's warm.py
NAMES = {"w4": "_own256w4_", "w0": "_own256w0_", "share": "_own256share_"}
OWN = {"out", "small_matches"}  # what may differ from the partner's arguments
CLOSE, START, NEAR = (.005, .02), .002, float(os.environ.get("S420_NEAR", .3))  # another number in a test only: made-up people are learned within a few steps


def train(how, look, *arguments):
    import local420
    import whole333 as W

    kind = how.split("=")[0]
    if NAMES[kind] not in Path(arguments[1]).name:
        raise SystemExit(f"REFUSED: {arguments[1]} is not named for {how}")
    local420.LOOK = look
    if kind == "share":
        local420.SHARE = float(how.split("=")[1])
    else:
        local420.WEIGHT = float(kind[1:])
    W.TRAINER_SHA = TRAINER_SHA
    return W.train(list(arguments))


def losses(log):
    """{step: {name: value}} of the trainer's lines."""
    out = {}
    for m in re.finditer(r"^step +(\d+) (global .*?) [0-9.]+s/step", Path(log).read_text(errors="replace"), re.M):
        x = m[2].split()
        out[int(m[1])] = dict(zip(x[::2], map(float, x[1::2])))
    return out


def same(old_log, old_report, repeat_log, out):
    old, new = losses(old_log), losses(repeat_log)
    steps, names = range(50, 501, 50), sorted(set(old[50]) if 50 in old else [])
    if not names or any(k not in x for x in (old, new) for k in steps) or not set(names) <= set(new[50]):
        sys.exit("a loss line is missing")
    first = [json.loads(Path(old_report).read_text())["history"][0]["heldout"]["heldout_loss"], float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", Path(repeat_log).read_text(errors="replace"), re.M)[1])]
    far = [(n, k) for n in names for k in steps if abs(old[k][n] - new[k][n]) > max(CLOSE[0], CLOSE[1] * old[k][n])]
    good = not far and abs(first[0] - first[1]) <= START
    Path(out).write_text(json.dumps({"losses": {n: {str(k): [old[k][n], new[k][n]] for k in steps} for n in names}, "before training": first, "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate P fails: {far}, before training {first}")
    print("gate P passes: " + "; ".join(n + " " + ", ".join(f"{k}: {old[k][n]:.3f} {new[k][n]:.3f}" for k in steps[::3]) for n in names))


def share(run, out, batches=20):
    """Per saved network: the size of 4 x the small matches' gradient at the code over the usual match's, on the trainer's own kind of batches (look-alikes by the current code, both scans moved)."""
    import itertools
    import tempfile

    import numpy as np
    import region305 as R
    import torch

    import local415 as L
    import local420
    import warm

    run, device = Path(run), warm.pick_device()
    report = json.loads((run / "report.json").read_text())
    a = report["args"]
    if a.get("small_matches") != "4.0" or a.get("recon_only") == "True":
        raise SystemExit("REFUSED: not one of stage 415's runs")
    logged = {r["step"]: r["loss"] for r in report["history"]}
    everything = np.ones(np.load(f"{a['bank']}/train_t1.npy", mmap_mode="r").shape[1:], bool)
    warm.Bank = R.region_bank(warm.Bank, everything)
    train_bank = warm.Bank(a["bank"], "train", "t1", None, False, real=True)
    args = warm.run_args()
    args.content_channels, args.contrastive_loss_type = int(a["content_units"]), "infonce"
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    weight = L.shares(np.load(os.environ["S415_BOXES"])["GEO256"])
    rows = []
    for step in sorted(k for k in logged if k):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report.json").symlink_to((run / "report.json").resolve())
            (Path(d) / "model.pt").symlink_to((run / f"model_{step:05d}.pt").resolve())
            _, model, pool, _, at = warm.load_ae_run(d, device)
            state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")["small"]
        small = L.SmallMatches(args.content_channels, model.encoder.net[L.LAYER - 1].out_channels, weight).to(device)
        small.load_state_dict(state)
        small.watch((model.encoder, model.encoder_v1))
        near = warm.cb.nearest_neighbours(np.concatenate(warm.features(model, train_bank, device, pool=pool)["code"], 1), int(a["code_neighbours"]))
        sampler, rng, got = itertools.chain.from_iterable(itertools.repeat(warm.cb.NeighbourhoodBatchSampler(near, args.batch_size, 420 + step, 0.0))), np.random.default_rng([420, step]), []
        for _ in range(int(batches)):
            x = warm.jitter(train_bank.images(np.asarray(next(sampler)), device), float(a["jitter"]), float(a["rotate"]), rng)
            small.on = True
            code = pool(model._encode(x, 2, None))
            small.on = False
            main, term = warm.T.contrastive_loss(code, model, args, sim, crit, None), small(torch.stack(code.chunk(2)))
            got.append((local420.ratio(4 * term, main, code), float(main), float(term)))
        r, m, t = np.array(got).T
        rows.append({"step": at, "ratio": float(np.exp(np.log(r).mean())), "usual match": m.mean(), "small matches": t.mean(), "logged": [logged[step]["global"], logged[step]["small"]]})
        print(rows[-1], flush=True)
    ours, theirs = (np.array([[r["usual match"], r["small matches"]] for r in rows]).mean(0), np.array([r["logged"] for r in rows]).mean(0))
    good = bool((np.abs(np.log(ours / theirs)) <= NEAR).all()) and len(rows) == 10
    value = float(np.exp(np.mean([np.log(r["ratio"]) for r in rows])))
    Path(out).write_text(json.dumps({"share": value, "steps": rows, "mean losses here and as logged in training": [ours.tolist(), theirs.tolist()], "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate S fails: losses {ours} here, {theirs} in training, {len(rows)} networks")
    print(f"SHARE {value:.6g}")


def check(report, log, partner, seed, steps, every, settings, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != settings or "small_matches" in b or str(a.get("seed")) != seed or "_j1p5_" not in b["out"]:
        sys.exit(f"the run differs from its partner in more than the small matches: {wrong}, {a.get('small_matches')}, seed {a.get('seed')}")
    rows = mine["history"]
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(start[0] - start[1]) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out loss before training {start}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"], "heldout_recon": r.get("heldout_recon"), "small": r["small"]} for r in rows]
    line = losses(log)
    if not all(math.isfinite(r["heldout_loss"]) and math.isfinite(r["small"]["validation"]["loss"]) for r in curve) or steps not in line or "small" not in line[steps]:
        sys.exit("a loss is missing or not finite")
    partners = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "heldout_recon": r.get("heldout_recon")} for r in other["history"]]
    Path(out).write_text(json.dumps({"seed": int(seed), "settings": settings, "curve": curve, "partner": partners, "training": {str(k): line[k] for k in (50, steps // 2, steps)}}, indent=1))
    print("; ".join(f"step {r['step']}: weight {r['small']['weight now']:.3g}, right {r['small']['validation']['right']:.3f} (training people {r['small']['training']['right']:.3f})" for r in curve[::5]))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "same": same, "share": share, "check": check}[what](*rest))
