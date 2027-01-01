"""Stage 464 (rules: causal/stage464/NOTES.md): stage 421's 1 mm contrastive run, its small matches answered by the scan's own unmoved picture (stage 421's program otherwise).

  python whole464.py train WEIGHT BANK RUN cold STEPS EVERY ...        stage 464's warm.py first on PYTHONPATH, then stages 427 and 415; S421_BOXES names the 1 mm boxes
  python whole464.py same OLD_LOG OLD_REPORT REPEAT_LOG OUT.json       gate P: weight 0 against stage 276's own first 500 steps
  python whole464.py check REPORT LOG PARTNER_REPORT SEED STEPS EVERY OUT.json      gate T: the run is stage 276's but for the small matches; writes its curves
  python whole464.py share RUN OUT.json      described only: the small matches' part of the gradient at the code, over the ten saved networks (as stage 427's gate S)
Totals only.
"""
import hashlib
import json
import math
import re
import sys
from pathlib import Path

TRAINER_SHA = "42366abc6007"  # stage 464's warm.py
NAMES = {"_unmoved256w4_": 4.0, "_unmoved256w0_": 0.0}
OWN = {"out", "small_matches"}  # what may differ from the partner's arguments
CLOSE, START = (.005, .02), .002


def train(weight, *arguments):
    import torch

    import local464
    import warm

    run = Path(arguments[1])
    if [v for k, v in NAMES.items() if k in run.name] != [float(weight)] or "_j3_" not in run.name or arguments[arguments.index("--jitter") + 1] != "3" or "--fifth-conv" not in arguments:
        raise SystemExit(f"REFUSED: {run} is not named for weight {weight} and shifts of 3 voxels, or no fifth convolution")
    if hashlib.sha256(Path(warm.__file__).read_bytes()).hexdigest()[:12] != TRAINER_SHA:
        raise SystemExit(f"REFUSED: {warm.__file__} is not stage 464's trainer")
    local464.U.WEIGHT = float(weight)
    sys.argv = [warm.__file__, *arguments]
    done = warm.main()
    if torch.cuda.is_available():
        print(f"most memory of the card in use: {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, reserved {torch.cuda.max_memory_reserved() / 2**30:.1f} GB", flush=True)
    return done


def losses(log):
    return {int(m[1]): (float(m[2]), float(m[3]) if m[3] else None) for m in re.finditer(r"^step +(\d+) global ([0-9.eE+-]+)(?: small ([0-9.eE+-]+))?", Path(log).read_text(errors="replace"), re.M)}


def same(old_log, old_report, repeat_log, out):
    old, new = losses(old_log), losses(repeat_log)
    steps = range(50, 501, 50)
    if any(k not in x for x in (old, new) for k in steps):
        sys.exit("a loss line is missing")
    first = [json.loads(Path(old_report).read_text())["history"][0]["heldout"]["heldout_loss"], float(re.search(r"^step +0 val .*?held-out loss ([0-9.]+)", Path(repeat_log).read_text(errors="replace"), re.M)[1])]
    far = [k for k in steps if abs(old[k][0] - new[k][0]) > max(CLOSE[0], CLOSE[1] * old[k][0])]
    good = not far and abs(first[0] - first[1]) <= START
    Path(out).write_text(json.dumps({"losses": {str(k): [old[k][0], new[k][0]] for k in steps}, "before training": first, "passes": good}, indent=1))
    if not good:
        sys.exit(f"gate P fails: steps {far}, before training {first}")
    print("gate P passes: " + ", ".join(f"{k}: {old[k][0]:.3f} {new[k][0]:.3f}" for k in steps))


def check(report, log, partner, seed, steps, every, out):
    steps, every = int(steps), int(every)
    mine, other = (json.loads(Path(f).read_text()) for f in (report, partner))
    a, b = mine["args"], other["args"]
    wrong = {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if k not in OWN and str(a.get(k)) != str(b.get(k))}
    if wrong or a.get("small_matches") != "own scan, unmoved, weight 4.0" or "small_matches" in b or str(a.get("seed")) != seed or "aeenc5" not in b["out"]:
        sys.exit(f"the run differs from stage 276's in more than the small matches: {wrong}, {a.get('small_matches')}, seed {a.get('seed')}")
    rows = mine["history"]
    start = [x["history"][0]["heldout"]["heldout_loss"] for x in (mine, other)]
    if [r["step"] for r in rows] != list(range(0, steps + 1, every)) or abs(start[0] - start[1]) > START:
        sys.exit(f"evaluations at {[r['step'] for r in rows]}, held-out loss before training {start}")
    curve = [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"], "effective_rank": r["heldout"]["effective_rank"], "small": r["small"]} for r in rows]
    line = losses(log)
    if not all(math.isfinite(r["heldout_loss"]) and math.isfinite(r["small"]["validation"]["loss"]) for r in curve) or steps not in line or line[steps][1] is None:
        sys.exit("a loss is missing or not finite")
    Path(out).write_text(json.dumps({"seed": int(seed), "curve": curve, "partner": [{"step": r["step"], "heldout_loss": r["heldout"]["heldout_loss"], "matched": r["heldout"]["top1"]["mean"]} for r in other["history"]],
                                     "training": {str(k): line[k] for k in (50, steps // 2, steps)}}, indent=1))
    print("; ".join(f"step {r['step']}: right in a small match {r['small']['validation']['right']:.3f} (training people {r['small']['training']['right']:.3f})" for r in curve[::5]))


def share(run, out, batches=20):
    """Stage 427's measurement (whole427.share) with this stage's answers: per saved network, the size of 4 x the small matches' gradient at the code over the usual match's."""
    import itertools
    import os
    import tempfile

    import numpy as np
    import torch

    import local464
    import warm

    run, device, L = Path(run), warm.pick_device(), local464.L
    report = json.loads((run / "report.json").read_text())
    a, logged = report["args"], {r["step"]: r["loss"] for r in report["history"]}
    if a.get("small_matches") != "own scan, unmoved, weight 4.0":
        raise SystemExit("REFUSED: not one of stage 464's runs")
    local464.U.WEIGHT = 4.0
    bank, args = warm.Bank(a["bank"], "train", "t1", None, False, real=True), warm.run_args()
    args.content_channels, args.contrastive_loss_type = int(a["content_units"]), "infonce"
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    weight = L.shares(np.load(os.environ["S421_BOXES"])["GEO256"], local464.EDGE)
    size = lambda x, code: torch.autograd.grad(x, code, retain_graph=True)[0].float().square().mean().sqrt()
    rows = []
    for step in sorted(k for k in logged if k):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report.json").symlink_to((run / "report.json").resolve())
            (Path(d) / "model.pt").symlink_to((run / f"model_{step:05d}.pt").resolve())
            _, model, pool, _, at = warm.load_ae_run(d, device)
            state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")["small"]
        small = local464.U.Unmoved(args.content_channels, local464.CHANNELS, weight).to(device)
        small.load_state_dict(state)
        near = warm.cb.nearest_neighbours(np.concatenate(warm.features(model, bank, device, pool=pool)["code"], 1), int(a["code_neighbours"]))
        sampler, rng, got = itertools.chain.from_iterable(itertools.repeat(warm.cb.NeighbourhoodBatchSampler(near, args.batch_size, 420 + step, 0.0))), np.random.default_rng([420, step]), []
        for _ in range(int(batches)):
            clean = bank.images(np.asarray(next(sampler)), device)
            with torch.no_grad():
                code = pool(model._encode(warm.jitter(clean, float(a["jitter"]), float(a["rotate"]), rng), 2, None))
                seen = [net.net[: L.LAYER + 1](x) for net, x in zip((model.encoder, model.encoder_v1), clean.chunk(2))]
            code.requires_grad_()
            pair = torch.stack(code.chunk(2))
            main = warm.T.contrastive_loss(code, model, args, sim, crit, None)
            term = sum(small.one(v, pair[v], Given(seen[v]), None)[0].mean() for v in range(2)) / 2
            got.append((float(size(4 * term, code) / size(main, code)), float(main), float(term)))
        r, m, t = np.array(got).T
        rows.append({"step": at, "ratio": float(np.exp(np.log(r).mean())), "usual match": m.mean(), "small matches": t.mean(), "logged": [logged[step]["global"], logged[step]["small"]]})
        print(rows[-1], flush=True)
    value = float(np.exp(np.mean([np.log(r["ratio"]) for r in rows])))
    Path(out).write_text(json.dumps({"share": value, "steps": rows}, indent=1))
    print(f"SHARE {value:.6g}")


class Given:
    """Stands for an encoder in local427's function, with its 8 mm layer already made."""

    def __init__(self, layer):
        self.layer = layer

    @property
    def net(self):
        return self

    def __getitem__(self, _):
        return lambda _: self.layer


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"train": train, "same": same, "check": check, "share": share}[what](*rest))
