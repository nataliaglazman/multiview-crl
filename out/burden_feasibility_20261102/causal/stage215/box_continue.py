"""Stage 215 (rules in causal/stage215/NOTES.md, written 15 Dec 07:10 before any code or result): stage 213's per-box
T1-FLAIR InfoNCE runs continued from their step-20,000 networks to --steps.

Everything is stage 213's (box_infonce.py, imported unchanged; every setting read from the run's config.json). The batch,
box and shift streams continue exactly: the first steps' draws are replayed before training on. Stage 213 saved no
optimiser or loss-scaler state, so Adam's moments and the scaler restart at the first new step. The new run folder
holds config.json, model_start.pt (the step-20,000 network), log.jsonl, model.pt and DONE, so box_infonce.py's export
reads it as it reads a stage 213 run.

    python box_continue.py SOURCE_RUN NEW_RUN [--steps 40000] [--every 1000] [--device cuda]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import box_infonce as B  # stage 213's, unchanged


def replay(cfg, n, start):
    """The batch-order and shift generators after `start` steps of stage 213's draws."""
    order = np.random.default_rng(cfg["seed"] + 10000)
    shift = np.random.default_rng(cfg["seed"] + 1)
    k, nb, ns, j = cfg["boxes"], cfg["boxes_per_step"], cfg["subjects_per_step"], cfg["jitter"]
    for _ in range(start):
        order.choice(k, nb, replace=False)
        order.choice(n, ns, replace=False)
        for _ in range(2):
            shift.integers(-j, j + 1, (nb, ns, 3))
    return order, shift


def train(a):
    src = Path(a.source)
    cfg = json.loads((src / "config.json").read_text())
    if not (src / "DONE").exists():
        raise SystemExit(f"{src} has no finished training")
    start = cfg["steps"]
    if a.steps <= start:
        raise SystemExit(f"--steps {a.steps} is not beyond the source's {start}")
    if B.sha256(cfg["parcels"]) != cfg["parcels_sha256"]:
        raise SystemExit("the parcels file changed since the source trained")
    device = torch.device(a.device)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    amp = device.type == "cuda"
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    new = dict(cfg, stage=215, source=str(src), start_step=start, steps=a.steps, torch=torch.__version__,
               precision="float16 autocast" if amp else "float32", restarted="Adam moments and loss scaler")
    (run / "config.json").write_text(json.dumps(new, indent=1) + "\n")
    labels_np = np.load(cfg["parcels"])[cfg["key"]].astype(np.int64)
    k = cfg["boxes"]
    labels = torch.from_numpy(labels_np).to(device)
    centres = torch.from_numpy(B.box_centres(labels_np, k)).to(device)
    (t1, fl), ids = B.load_split(cfg["bank"], "train", device)
    (vt1, vfl), vids = B.load_split(cfg["bank"], "val", device)
    n = len(ids)
    torch.manual_seed(cfg["seed"])
    model = B.BoxCode(k, cfg["units"], cfg["window"]).to(device)
    model.load_state_dict(torch.load(src / "model.pt", map_location=device))
    torch.save(model.state_dict(), run / "model_start.pt")
    opt = torch.optim.Adam(model.parameters(), lr=B.LR)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    order, shift = replay(cfg, n, start)
    watch_fit = torch.from_numpy(np.random.default_rng(cfg["seed"]).choice(n, min(B.MONITOR, n), replace=False)).to(device)
    watch_val = torch.from_numpy(np.arange(min(B.MONITOR, len(vids)))).to(device)
    nb, ns, j, w = cfg["boxes_per_step"], cfg["subjects_per_step"], cfg["jitter"], cfg["window"]
    first = B.monitor(model, (vt1, vfl), labels, centres, watch_val, w, k)
    print(f"continuing {src.name} from step {start} to {a.steps}; val at the start: loss {first[0]:.3f}, top-1 "
          f"{first[1]:.3f}", flush=True)
    log = open(run / "log.jsonl", "a")
    t0, running = time.time(), []
    for step in range(start + 1, a.steps + 1):
        boxes = torch.from_numpy(order.choice(k, nb, replace=False)).to(device)
        subj = torch.from_numpy(order.choice(n, ns, replace=False)).to(device)
        s1, s2 = (torch.from_numpy(shift.integers(-j, j + 1, (nb, ns, 3))).to(device) for _ in range(2))
        opt.zero_grad(set_to_none=True)
        loss = B.step_backward(model, t1, fl, labels, centres, boxes, subj, s1, s2, w, cfg["chunks"], amp, scaler)
        if not torch.isfinite(loss):
            raise SystemExit(f"stage 215 training: the loss is not finite at step {step}")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), B.CLIP)
        scaler.step(opt)
        scaler.update()
        running.append(float(loss))
        if step % a.every == 0 or step == a.steps:
            fit = B.monitor(model, (t1, fl), labels, centres, watch_fit, w, k)
            val = B.monitor(model, (vt1, vfl), labels, centres, watch_val, w, k)
            rec = {"step": step, "train_loss": float(np.mean(running)), "fit_loss": fit[0], "fit_top1": fit[1],
                   "val_loss": val[0], "val_top1": val[1], "seconds": round(time.time() - t0, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            running = []
    torch.save(model.state_dict(), run / "model.pt")
    (run / "DONE").write_text(f"{a.steps}\n")
    print(f"trained steps {start + 1}-{a.steps} in {time.time() - t0:.0f} s", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source")
    p.add_argument("run")
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args(sys.argv[1:] if argv is None else argv))


if __name__ == "__main__":
    main()
