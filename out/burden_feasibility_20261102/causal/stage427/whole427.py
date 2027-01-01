"""Stage 427 (rules: causal/stage427/NOTES.md): stage 313's 1 mm autoencoder with 256 small matches answered by the scan's own unmoved picture.

  python whole427.py train HOW BANK RUN cold STEPS EVERY ...           HOW: share=NUMBER, or w0 (gate P). stage 427's warm.py first on PYTHONPATH, then stage 415; S421_BOXES names the 1 mm boxes
  python whole427.py share RUN OUT.json [BATCHES]                      the small matches' part of the gradient at the code in one of stage 421's runs, over its ten saved networks
  python whole427.py same OLD_LOG OLD_REPORT REPEAT_LOG OUT.json       gate P: weight 0 against the plain autoencoder's own first 500 steps
  python whole427.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY SETTINGS OUT.json      gate T: the run is the plain autoencoder's but for the small matches; writes its curves
Totals only.
"""
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

TRAINER_SHA = "c12a65a660a3"  # stage 427's warm.py
NAMES = {"share": "_own256share_", "w0": "_own256w0_"}
OWN = {"out", "small_matches"}  # what may differ from the partner's arguments
CLOSE, START, NEAR = (.005, .02), .002, float(os.environ.get("S427_NEAR", .3))  # another number in a test only: made-up people are learned within a few steps


def train(how, *arguments):
    import torch

    import local427
    import warm

    run, kind = Path(arguments[1]), how.split("=")[0]
    if NAMES[kind] not in run.name or "_j3_" not in run.name or arguments[arguments.index("--jitter") + 1] != "3" or not {"--fifth-conv", "--recon-only", "--one-scan-type-at-a-time"} <= set(arguments):
        raise SystemExit(f"REFUSED: {run} is not named for {how} and shifts of 3 voxels, or it is not stage 313's autoencoder")
    if hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12] != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is not stage 427's trainer")
    if kind == "share":
        local427.SHARE = float(how.split("=")[1])
    else:
        local427.WEIGHT = 0.
    sys.argv = [warm.__file__, *arguments]
    done = warm.main()
    if torch.cuda.is_available():
        print(f"most memory of the card in use: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
    return done


def share(run, out, batches=20):
    """Stage 420's gate S at 1 mm. Per saved network: the size of 4 x the small matches' gradient at the code over the usual match's, on the trainer's own kind of batches (look-alikes by the current code,
    both scans moved)."""
    import itertools
    import tempfile

    import numpy as np
    import torch

    import local421
    import warm

    L = local421.L
    run, device = Path(run), warm.pick_device()
    report = json.loads((run / "report.json").read_text())
    a = report["args"]
    if a.get("small_matches") != "4.0" or a.get("recon_only") == "True" or a.get("fifth_conv") != "True" or a.get("cut_residual") != "True" or not a["out"].endswith(run.name):
        raise SystemExit("REFUSED: not one of stage 421's runs")
    logged = {r["step"]: r["loss"] for r in report["history"]}
    train_bank = warm.Bank(a["bank"], "train", "t1", None, False, real=True)
    args = warm.run_args()
    args.content_channels, args.contrastive_loss_type = int(a["content_units"]), "infonce"
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    weight = L.shares(np.load(os.environ["S421_BOXES"])["GEO256"], local421.EDGE)
    size = lambda x, code: torch.autograd.grad(x, code, retain_graph=True)[0].float().square().mean().sqrt()
    rows = []
    for step in sorted(k for k in logged if k):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report.json").symlink_to((run / "report.json").resolve())
            (Path(d) / "model.pt").symlink_to((run / f"model_{step:05d}.pt").resolve())
            _, model, pool, _, at = warm.load_ae_run(d, device)
            state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")["small"]
        if at != step:
            raise SystemExit(f"REFUSED: model_{step:05d}.pt is of step {at}")
        small = L.SmallMatches(args.content_channels, model.encoder.net[L.LAYER - 1].out_channels, weight).to(device)
        small.load_state_dict(state)
        small.watch((model.encoder, model.encoder_v1))
        near = warm.cb.nearest_neighbours(np.concatenate(warm.features(model, train_bank, device, pool=pool)["code"], 1), int(a["code_neighbours"]))
        sampler, rng, got = itertools.chain.from_iterable(itertools.repeat(warm.cb.NeighbourhoodBatchSampler(near, args.batch_size, 420 + step, 0.0))), np.random.default_rng([420, step]), []
        for _ in range(int(batches)):
            x = warm.jitter(train_bank.images(np.asarray(next(sampler)), device), float(a["jitter"]), float(a["rotate"]), rng)
            small.on = True
            with torch.no_grad():  # only the gradient AT the code is asked for, so no network's graph is kept (at 1 mm two of them do not fit the card)
                code = pool(model._encode(x, 2, None))
            small.on = False
            code.requires_grad_()
            main, term = warm.T.contrastive_loss(code, model, args, sim, crit, None), small(torch.stack(code.chunk(2)))
            got.append((float(size(4 * term, code) / size(main, code)), float(main), float(term)))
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


def losses(log):
    """{step: {name: value}} of the trainer's lines."""
    out = {}
    for m in re.finditer(r"^step +(\d+) (global .*?) [0-9.]+s/step", Path(log).read_text(errors="replace"), re.M):
        x = m[2].split()
        out[int(m[1])] = dict(zip(x[::2], map(float, x[1::2])))
    return out


def same(old_log, old_report, repeat_log, out):
    """The trained loss (rebuilding) at every 50 steps, and both held-out losses before training. The matching loss is not trained in an autoencoder: it is written down, not asked for."""
    old, new = losses(old_log), losses(repeat_log)
    steps = range(50, 501, 50)
    if any("recon" not in x.get(k, {}) for x in (old, new) for k in steps):
        sys.exit("a loss line is missing")
    row, said = json.loads(Path(old_report).read_text())["history"][0], Path(repeat_log).read_text(errors="replace")
    first = {"matching": [row["heldout"]["heldout_loss"], float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", said, re.M)[1])],
             "rebuilding": [row["heldout_recon"], float(re.search(r"^step +0 held-out reconstruction loss ([0-9.]+)", said, re.M)[1])]}
    far = [k for k in steps if abs(old[k]["recon"] - new[k]["recon"]) > max(CLOSE[0], CLOSE[1] * old[k]["recon"])]
    good = not far and all(abs(a - b) <= START for a, b in first.values())
    Path(out).write_text(json.dumps({"losses": {n: {str(k): [old[k][n], new[k][n]] for k in steps} for n in ("recon", "global")}, "before training": first, "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate P fails: {far}, before training {first}")
    print("gate P passes: rebuilding " + ", ".join(f"{k}: {old[k]['recon']:.3f} {new[k]['recon']:.3f}" for k in steps[::3]))


def check(report, log, partner, seed, steps, every, settings, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != settings or "small_matches" in b or str(a.get("seed")) != seed or "aerecon5" not in b["out"]:
        sys.exit(f"the run differs from the plain autoencoder in more than the small matches: {wrong}, {a.get('small_matches')}, seed {a.get('seed')}")
    rows = mine["history"]
    start = [[x["history"][0]["heldout"]["heldout_loss"], x["history"][0]["heldout_recon"]] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or max(abs(p - q) for p, q in zip(*start)) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out losses before training {start}")
    curve = [{"step": r["step"], "heldout_recon": r["heldout_recon"], "matched": r["heldout"]["top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"], "small": r["small"]} for r in rows]
    line = losses(log)
    if not all(math.isfinite(r["heldout_recon"]) and math.isfinite(r["small"]["validation"]["loss"]) and math.isfinite(r["small"]["weight now"]) for r in curve) or steps not in line or not {"small", "recon"} <= set(line[steps]):
        sys.exit("a loss is missing or not finite")
    if not all(r["small"]["weight now"] > 0 for r in curve[1:]):
        sys.exit("the small matches were switched off")
    partners = [{"step": r["step"], "heldout_recon": r["heldout_recon"], "matched": r["heldout"]["top1"]["mean"]} for r in other["history"]]
    Path(out).write_text(json.dumps({"seed": int(seed), "settings": settings, "curve": curve, "partner": partners, "training": {str(k): line[k] for k in (50, steps // 2, steps)}}, indent=1))
    print("; ".join(f"step {r['step']}: weight {r['small']['weight now']:.3g}, right {r['small']['validation']['right']:.3f} (training people {r['small']['training']['right']:.3f}), rebuilding {r['heldout_recon']:.3f}" for r in curve[::5]))


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "share": share, "same": same, "check": check}[what](*rest))
