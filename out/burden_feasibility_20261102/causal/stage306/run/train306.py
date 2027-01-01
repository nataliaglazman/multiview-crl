"""Stage 306 (rules in causal/stage306/NOTES.md, written before this code): stage 123's reconstruction trainer with a longer schedule, a kept copy and exact
resume. Everything that makes the recipe (encoder, TailCode head, decoders, loss, validation, how batches and starts are drawn) is imported from ae_bank.py,
unchanged; only its main loop is repeated here. With the new options off this is the same computation as ae_bank.py (gate P).

  --flat N          the learning rate stays at the recipe's for N steps, then falls in a straight line to zero at the last step
  --keep N          at step N also save the run as RUN/step_N/{model.pt, report.json}, in the same format
  --resume-every N  write RUN/resume.pt every N steps; the same command then continues from it (used through stage 301's run_resumable.sh)

    python train306.py BANK RUN STEPS EVERY --content-units N --seed S [--flat N] [--keep N] [--resume-every N]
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


def rate(step, base, flat, steps):
    """The learning rate of a step (1 to steps): the base rate up to step flat, then a straight line that ends at zero just after the last step."""
    return base if flat is None or step <= flat else base * (steps - step + 1) / (steps - flat)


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
    p.add_argument("--flat", type=int)
    p.add_argument("--keep", type=int)
    p.add_argument("--resume-every", type=int)
    a = p.parse_args()
    if a.flat is not None and not 0 <= a.flat < a.steps:
        raise SystemExit("--flat must be below the number of steps")
    if a.keep is not None and (a.keep % a.every or not 0 < a.keep < a.steps):
        raise SystemExit("--keep must be one of the evaluated steps before the last")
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
    record = A.run_args_record(a)
    if a.flat is not None or a.keep is not None:
        record.update(objective="reconstruction (stage 306's train306.py on stage 123's ae_bank.py)", lr_flat=str(a.flat), keep=str(a.keep))
    report = {"args": record, "history": []}
    parts = {"model": model, "pool": pool, "decoders": decoders}
    first, running, spent = 0, [], 0.0
    if state is None:
        a.run.mkdir(parents=True)
        print(f"reconstruction baseline: {units} units, seed {a.seed}, lr {args.lr}, batch {a.batch}, {len(train)} train / "
              f"{len(val)} val subjects, interior cells {int(pool.keep.sum())}; {a.steps} steps, rate falls after {a.flat}, "
              f"copy at {a.keep}, trainer {versions()}, {same['gpu']}", flush=True)
    else:
        for k, m in parts.items():
            m.load_state_dict(state[k])
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
        first, running, spent, report["history"] = state["step"], state["running"], state["spent"], state["history"]
        print(f"resumed at step {first}", flush=True)
    start = time.time() - spent

    def save(step, mean):
        t1, flair = A.validation(model, pool, decoders, val, units, device)
        report["history"].append({"step": step, "loss": {"train": mean, "t1": t1, "flair": flair}})
        out = {k: m.state_dict() for k, m in parts.items()} | {"step": step}
        for folder in [a.run] + ([a.run / f"step_{step}"] if step == a.keep else []):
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
        loss = sum(A.reconstruction(model, pool, decoders, x, units))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if a.flat is not None:
            for group in optimizer.param_groups:
                group["lr"] = rate(step, args.lr, a.flat, a.steps)
        optimizer.step()
        running.append(float(loss))
        if step % 50 == 0 and step % a.every:
            print(f"step {step:5d} loss {np.mean(running[-50:]):.4f}", flush=True)
        if step % a.every == 0 or step == a.steps:
            save(step, float(np.mean(running)))
            running = []
        if a.resume_every and step % a.resume_every == 0 and step < a.steps:
            write({**same, **{k: m.state_dict() for k, m in parts.items()}, "optimizer": optimizer.state_dict(), "rng": rng.bit_generator.state,
                   "step": step, "running": running, "spent": time.time() - start, "history": report["history"]}, resume)
    print("DONE", flush=True)
    resume.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
