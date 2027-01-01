"""Stage 385 (rules in causal/stage385/NOTES.md, written before this code): stage 123's reconstruction trainer with the contrastive recipe's shifts and turns.
The ENCODER's input is moved by warm.jitter (every person and scan type its own draw, the residual channel with its scan; rng seeded with seed + 1, as
warm.py's `aug`). The DECODER still rebuilds the unmoved scan. Everything else is imported from stage 123's ae_bank.py, unchanged; the loop is stage 306's
copy of ae_bank's, for its exact resume. With --jitter 0 --rotate 0 it is ae_bank.py's computation.

    python train385.py BANK RUN STEPS EVERY --content-units N --seed S --jitter V --rotate D [--resume-every N]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import ae_bank as A
import numpy as np
import torch
import warm
from torch import nn


def shifted_reconstruction(model, pool, decoders, x, units, shift, degrees, aug):
    """ae_bank.reconstruction, but the code is read from the moved x and each decoder's target is the unmoved x."""
    moved = warm.jitter(x, shift, degrees, aug) if shift or degrees else x
    code = pool(model._encode(moved, 2, None))[:, :units]
    return [A.weighted(dec(z), target) for dec, z, target in zip(decoders, code.chunk(2), x[:, :1].chunk(2))]


def versions():
    return {Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:12] for f in (__file__, A.__file__, warm.__file__)}


def gpu(device):
    """The GPU's kind: every A100 counts as one kind, any other GPU by its name."""
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    return "A100" if "A100" in name else name


def write(state, path):
    part = path.with_name(path.name + ".part")
    torch.save(state, part)
    os.replace(part, path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bank")
    p.add_argument("run", type=Path)
    p.add_argument("steps", type=int)
    p.add_argument("every", type=int)
    p.add_argument("--content-units", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--t1key", default="t1_04")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--jitter", type=float, required=True)
    p.add_argument("--rotate", type=float, required=True)
    p.add_argument("--resume-every", type=int)
    a = p.parse_args()
    device, resume = torch.device(a.device), a.run / "resume.pt"
    same = {"args": {k: str(v) for k, v in vars(a).items()}, "gpu": gpu(device), "trainer": versions()}
    state = None
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        wrong = [k for k in same if state[k] != same[k]]
        if wrong:
            print(f"resume refused: another {' and '.join(wrong)} wrote {resume}", flush=True)
            sys.exit(3)
    elif a.run.exists():
        raise SystemExit(f"{a.run} exists")
    # from here to the loop: ae_bank.main's order, so every random draw is the same
    units = a.content_units
    args, model, pool = A.build(a.bank, units, a.seed)
    torch.manual_seed(a.seed + 1)  # the decoders' start, drawn after the encoder's
    decoders = nn.ModuleList([A.Decoder(units) for _ in range(2)])
    model, pool, decoders = model.to(device), pool.to(device), decoders.to(device)
    train = warm.Bank(a.bank, "train", a.t1key, residual=True)
    val = warm.Bank(a.bank, "val", a.t1key, residual=True)
    optimizer = torch.optim.AdamW([*model.parameters(), *pool.parameters(), *decoders.parameters()], lr=args.lr)
    rng = np.random.default_rng(a.seed)
    aug = np.random.default_rng(a.seed + 1)  # warm.py's stream for the moves
    record = A.run_args_record(a)
    if a.jitter or a.rotate:
        record.update(objective="reconstruction of the unmoved scan (stage 385's train385.py)", jitter=str(a.jitter), rotate=str(a.rotate))
    report = {"args": record, "history": []}
    parts = {"model": model, "pool": pool, "decoders": decoders}
    first, running, spent = 0, [], 0.0
    if state is None:
        a.run.mkdir(parents=True)
        print(f"reconstruction baseline: {units} units, seed {a.seed}, lr {args.lr}, batch {a.batch}, {len(train)} train / "
              f"{len(val)} val subjects, interior cells {int(pool.keep.sum())}; {a.steps} steps, encoder input moved "
              f"by up to {a.jitter} voxels and {a.rotate} degrees, target unmoved, trainer {versions()}, {same['gpu']}", flush=True)
    else:
        for k, m in parts.items():
            m.load_state_dict(state[k])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        aug.bit_generator.state = state["aug"]
        first, running, spent, report["history"] = state["step"], state["running"], state["spent"], state["history"]
        print(f"resumed at step {first}", flush=True)
    start = time.time() - spent

    def save(step, mean):
        t1, flair = A.validation(model, pool, decoders, val, units, device)
        report["history"].append({"step": step, "loss": {"train": mean, "t1": t1, "flair": flair}})
        out = {k: m.state_dict() for k, m in parts.items()} | {"step": step}
        for folder in [a.run]:
            folder.mkdir(exist_ok=True)
            write(out, folder / "model.pt")
            (folder / "report.json").write_text(json.dumps(report, indent=1))
        print(f"step {step:5d} train {mean if mean is None else round(mean, 4)} validation "
              f"T1 {t1:.4f} FLAIR {flair:.4f} ({time.time() - start:.0f} s)", flush=True)

    model.train()
    pool.train()
    if state is None:
        save(0, None)
    for step in range(first + 1, a.steps + 1):
        x = train.images(np.sort(rng.choice(len(train), a.batch, replace=False)), device)
        loss = sum(shifted_reconstruction(model, pool, decoders, x, units, a.jitter, a.rotate, aug))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        running.append(float(loss))
        if step % 50 == 0 and step % a.every:
            print(f"step {step:5d} loss {np.mean(running[-50:]):.4f}", flush=True)
        if step % a.every == 0 or step == a.steps:
            save(step, float(np.mean(running)))
            running = []
        if a.resume_every and step % a.resume_every == 0 and step < a.steps:
            write({**same, **{k: m.state_dict() for k, m in parts.items()}, "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state, "aug": aug.bit_generator.state,
                   "step": step, "running": running, "spent": time.time() - start, "history": report["history"]}, resume)
    print("DONE", flush=True)
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
