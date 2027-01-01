"""Same-minibatch gradient geometry. Write group summaries, never individual codes."""

import itertools
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

METRICS = (
    "cosine",
    "negative",
    "weighted_ratio",
    "reverses_local",
    "reverses_recon",
    "local_norm",
    "reconstruction_norm",
    "relative_local_progress",
)


def geometry(model, code, local, reconstruction, w, alpha):
    # Asking for the intermediate tensor AND every upstream parameter leaves both
    # paths through the first two convolutions in the local gradient.
    tensors, groups = [code], {"code": [0], "encoder": [], "early": [], "late": [], "t1": [], "flair": []}
    for view, net in (("t1", model.encoder), ("flair", model.encoder_v1)):
        for layer, module in enumerate(net.net):
            for p in module.parameters():
                for g in ("encoder", view, "early" if layer <= 3 else "late"):
                    groups[g].append(len(tensors))
                tensors.append(p)
    gl = torch.autograd.grad(local, tensors, retain_graph=True)
    gr = torch.autograd.grad(reconstruction, tensors, retain_graph=True)
    moments = (
        torch.stack([torch.stack([a.square().sum(), b.square().sum(), (a * b).sum()]) for a, b in zip(gl, gr)])
        .detach()
        .double()
        .cpu()
        .numpy()
    )
    out = {}
    for name, idx in groups.items():
        aa, bb, ab = moments[idx].sum(0)
        if min(aa, bb) <= 0:
            raise ValueError(f"zero gradient at {name}")
        cos = ab / np.sqrt(aa * bb)
        ratio = (alpha / w) * np.sqrt(bb / aa)
        if not (np.isfinite(cos) and abs(cos) < 1.00001 and np.isfinite(ratio)):
            raise ValueError(f"invalid gradient at {name}")
        # A step down w*L + alpha*R has local progress relative to w*L alone.
        out[name] = [
            cos,
            float(cos < 0),
            ratio,
            float(1 + ratio * cos < 0),
            float(ratio + cos < 0),
            np.sqrt(aa),
            np.sqrt(bb),
            1 + ratio * cos,
        ]
    return out


def batch(model, pool, small, decoders, clean, rng, rng2, alpha):
    import warm

    code = pool(model._encode(warm.jitter(clean, 1.5, 3.0, rng), 2, None))
    small.second((model.encoder, model.encoder_v1), warm.jitter(clean, 1.5, 3.0, rng2))
    local = small(torch.stack(code.chunk(2)))
    recon = (
        sum(
            warm.recon_loss(net(z), target[:, :1])
            for net, z, target in zip(decoders, code.chunk(2), clean.chunk(2))
        )
        / 2
    )
    return geometry(model, code, local, recon, float(small.now), alpha), [
        float(local.detach()),
        float(recon.detach()),
    ]


def probe(run, dest, seed, eighths, batches=20):
    import local415 as boxes
    import local420
    import region305
    import warm

    run, dest, seed, eighths, batches = Path(run), Path(dest), int(seed), int(eighths), int(batches)
    device = warm.pick_device()
    report = json.loads((run / "report.json").read_text())
    a = report["args"]
    assert int(a["seed"]) == seed and a["recon_only"] == "True" and int(a["content_units"]) == 512
    assert eighths in (1, 2, 4, 8) and (("auto462_" if eighths == 8 else f"r475x{eighths}_") in run.name)
    shape = np.load(Path(a["bank"]) / "train_t1.npy", mmap_mode="r").shape[1:]
    bank = region305.region_bank(warm.Bank, np.ones(shape, bool))(a["bank"], "train", "t1", None, False, real=True)
    weight = boxes.shares(np.load(os.environ["S415_BOXES"])["GEO256"])
    rows = []
    for entry in report["history"][1:]:
        step = entry["step"]
        ckpt = run / f"model_{step:05d}.pt"
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in (("report.json", run / "report.json"), ("model.pt", ckpt)):
                (Path(tmp) / name).symlink_to(path.resolve())
            _, model, pool, _, at = warm.load_ae_run(tmp, device)
        state = torch.load(ckpt, map_location="cpu")
        assert step == at and float(state["recon"]["weight"]) == 1.0
        small = local420.OwnMatches(512, model.encoder.net[boxes.LAYER - 1].out_channels, weight).to(device)
        small.load_state_dict(state["small"])
        decoders = torch.nn.ModuleList(warm.ReconDecoder(512, shape[-1]) for _ in range(2)).to(device)
        decoders.load_state_dict(state["recon"]["decoders"])
        del state
        assert np.isclose(float(small.now), entry["small"]["weight now"], rtol=1e-6)
        near = warm.cb.nearest_neighbours(
            np.concatenate(warm.features(model, bank, device, pool=pool)["code"], 1), 31
        )
        sampler = itertools.chain.from_iterable(
            itertools.repeat(warm.cb.NeighbourhoodBatchSampler(near, 32, 475 + step, 0.0))
        )
        rng, rng2 = [np.random.default_rng([s, step]) for s in (475, 47500)]
        model.train()
        pool.train()
        values = [
            batch(
                model,
                pool,
                small,
                decoders,
                bank.images(np.asarray(next(sampler)), device),
                rng,
                rng2,
                eighths / 8,
            )
            for _ in range(batches)
        ]
        stats = {}
        for name in values[0][0]:
            mat = np.array([v[0][name] for v in values])
            stats[name] = dict(zip(METRICS, mat.mean(0).tolist()))
            stats[name]["median_cosine"] = float(np.median(mat[:, 0]))
            stats[name]["median_ratio"] = float(np.median(mat[:, 2]))
        losses = np.mean([v[1] for v in values], axis=0)
        logged = entry["loss"] if step >= 50 else report["history"][5]["loss"]
        rows.append(
            dict(
                step=step,
                stats=stats,
                losses=losses.tolist(),
                w=float(small.now),
                logged=[logged["small"], logged["recon"]],
            )
        )
        print(
            "GRADIENT", seed, eighths, step, stats["encoder"]["cosine"], stats["encoder"]["negative"], flush=True
        )
        del model, pool, small, decoders
    err = np.abs(np.log(np.mean([r["losses"] for r in rows], 0) / np.mean([r["logged"] for r in rows], 0)))
    if len(rows) != 10 or not (err <= float(os.environ.get("S420_NEAR", 0.3))).all():
        raise ValueError(f"unexpected probe losses {err}")
    tmp = dest.with_suffix(".new")
    tmp.write_text(
        json.dumps(
            dict(seed=seed, eighths=eighths, batches=batches, log_error=err.tolist(), rows=rows),
            allow_nan=False,
            indent=1,
        )
    )
    tmp.replace(dest)


if __name__ == "__main__":
    probe(*sys.argv[1:])
