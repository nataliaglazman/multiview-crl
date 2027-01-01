"""Stage 462. Keep stage 420's two independent movements and change only the objective."""
import hashlib
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import local415 as boxes
import local420 as local
import whole420 as previous


def schedule(rows, step):
    x = [r["step"] for r in rows]
    y = [r["ratio"] for r in rows]
    return float(np.exp(np.interp(step, x, np.log(y))))


def norms(loss, code, early):
    gc, *ge = torch.autograd.grad(loss, (code, *early), retain_graph=True)
    return [float(gc.float().square().mean().sqrt()),
            float(torch.cat([t.flatten() for t in ge]).float().square().mean().sqrt())]


def early_weights(model):
    return [net.net[0].weight for net in (model.encoder, model.encoder_v1)]


def measure(run, out, seed, batches=20):
    """Rebuild 420's own-scan loss on training batches only, once per saved checkpoint."""
    import region305
    import warm

    run, device = Path(run), warm.pick_device()
    report = json.loads((run / "report.json").read_text())
    a = report["args"]
    if (a["small_matches"] != "own scan, second look, weight 4.0"
            or int(a["seed"]) != int(seed) or str(a["recon_only"]) != "False"):
        raise ValueError("wrong reference")
    shape = np.load(f"{a['bank']}/train_t1.npy", mmap_mode="r").shape[1:]
    bank = region305.region_bank(warm.Bank, np.ones(shape, bool))(a["bank"], "train", "t1", None, False, real=True)
    args = warm.run_args()
    args.content_channels, args.contrastive_loss_type = int(a["content_units"]), "infonce"
    if args.batch_size != 32:
        raise ValueError("wrong batch size")
    sim, crit = torch.nn.CosineSimilarity(dim=-1), torch.nn.CrossEntropyLoss()
    weight = boxes.shares(np.load(os.environ["S415_BOXES"])["GEO256"])
    rows = []
    for entry in report["history"][1:]:
        step = entry["step"]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "report.json").symlink_to((run / "report.json").resolve())
            ckpt = run / f"model_{step:05d}.pt"
            (Path(d) / "model.pt").symlink_to(ckpt.resolve())
            _, model, pool, _, at = warm.load_ae_run(d, device)
            state = torch.load(ckpt, map_location="cpu")["small"]
        if at != step or float(state["now"]) != 4:
            raise ValueError("wrong checkpoint")
        small = local.OwnMatches(args.content_channels, model.encoder.net[boxes.LAYER - 1].out_channels, weight).to(device)
        small.load_state_dict(state)
        near = warm.cb.nearest_neighbours(np.concatenate(warm.features(model, bank, device, pool=pool)["code"], 1), 31)
        sampler = itertools.chain.from_iterable(itertools.repeat(warm.cb.NeighbourhoodBatchSampler(near, 32, 420 + step, 0.0)))
        rng, rng2 = [np.random.default_rng([i, step]) for i in (420, 42000)]
        stats = []
        for _ in range(int(batches)):
            clean = bank.images(np.asarray(next(sampler)), device)
            code = pool(model._encode(warm.jitter(clean, 1.5, 3., rng), 2, None))
            small.second((model.encoder, model.encoder_v1), warm.jitter(clean, 1.5, 3., rng2))
            main = warm.T.contrastive_loss(code, model, args, sim, crit, None)
            term = small(torch.stack(code.chunk(2)))
            early = early_weights(model)
            stats.append([float(main.detach()), float(term.detach()), *norms(main, code, early), *norms(4 * term, code, early)])
            del main, term, code
        vals = np.asarray(stats)
        if not (np.isfinite(vals).all() and (vals > 0).all()):
            raise ValueError("nonpositive or nonfinite reference numbers")
        ratio = np.exp(np.log(vals[:, 4] / vals[:, 2]).mean())
        rows.append(dict(step=step, ratio=float(ratio), measurements=vals.mean(0).tolist(),
                         logged=[entry["loss"]["global"], entry["loss"]["small"]]))
        print("reference", step, ratio, flush=True)
    discrepancy = np.abs(np.log(np.mean([r["measurements"][:2] for r in rows], 0) / np.mean([r["logged"] for r in rows], 0)))
    if len(rows) != 10 or not (discrepancy <= previous.NEAR).all():
        raise ValueError(f"reference losses disagree {discrepancy}")
    Path(out).write_text(json.dumps(dict(seed=int(seed), steps=rows, log_error=discrepancy.tolist()), indent=1))


def control(arm, ref, *arguments):
    import warm

    if arm not in ("auto", "local") or ("--recon-only" in arguments) != (arm == "auto"):
        raise ValueError("wrong objective")
    seed = int(arguments[arguments.index("--seed") + 1])
    if arm == "auto":
        file = Path(ref)
        record = json.loads(file.read_text())
        rows = record["steps"]
        if record["seed"] != seed or len(rows) != 10 or rows[-1]["step"] != int(arguments[3]):
            raise ValueError("wrong reference schedule")
        descriptor = "reconstruction, schedule " + hashlib.sha256(file.read_bytes()).hexdigest()[:16]
    else:
        descriptor = "local only, weight 4.0"
    original_add, original_prepare = local.OwnMatches.add, local.prepare
    early = []

    def prepare(model, units, args):
        early.extend(early_weights(model))
        return original_prepare(model, units, args)

    def add(self, main, term, code, step):
        if arm == "local":
            loss = self.now * term
        else:
            local.SHARE = schedule(rows, step)
            loss = original_add(self, main, term, code, step)
        if step == 1 or step % local.EVERY == 0:
            if step == 1 or step % 1000 == 0:
                signal = norms(self.now * term, code, early)
                base = norms(main, code, early) if arm == "auto" else None
                print("early462", step, signal, base, flush=True)
            if arm == "auto":
                achieved = local.ratio(self.now * term, main, code)
                print("ratio462", step, local.SHARE, achieved, flush=True)
        return loss

    nearest = warm.cb.nearest_neighbours
    def track(*args, **kwargs):
        near = nearest(*args, **kwargs)
        print("neighbours462", hashlib.sha256(np.asarray(near).tobytes()).hexdigest(), flush=True)
        return near

    warm.cb.nearest_neighbours = track
    local.prepare, local.OwnMatches.add = prepare, add
    local.settings = lambda: "own scan, second look, " + descriptor
    return previous.train("share=1" if arm == "auto" else "w4", "second", *arguments)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    sys.exit({"measure": measure, "train": control}[command](*args))
