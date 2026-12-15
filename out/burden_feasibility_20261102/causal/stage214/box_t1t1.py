"""Stage 214 (rules in causal/stage214/NOTES.md, written 15 Dec 06:57 before any code or result): stage 213's per-box
InfoNCE code with each box's T1 paired with a second, separately augmented copy of the same T1 instead of FLAIR.

Everything is stage 213's (box_infonce.py, imported unchanged: the windows, the trunk's layers, the head and box
embedding, the recipe's InfoNCE, the step's boxes and subjects, the shifts, steps, optimiser, mixed precision and the
step in two parts) except:
  - both views are the box's T1 window, and one trunk serves both;
  - each view, on its own: shifted by up to 3 voxels per axis; its values inside the box multiplied by 1 + N(0, 0.1^2)
    and moved by N(0, 0.1^2) (one draw per window); Gaussian noise N(0, 0.1^2) added to every voxel inside the box.
    Voxels outside the box stay 0 and the mask channel is unchanged. Augmentation seed S + 2.
  - records read the loss and top-1 between two augmented, unshifted copies (a fixed draw at every record);
  - the export writes each bank subject's T1 codes only, unshifted and not augmented.

    python box_t1t1.py train BANK PARCELS_NPZ RUN_DIR --seed S [--key GEO256] [--steps 20000] [--boxes 16]
        [--subjects 64] [--units 32] [--jitter 3] [--every 1000] [--window 26] [--chunks 2] [--device cuda]
    python box_t1t1.py export RUN_DIR OUT.npz [--untrained] [--device cuda]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

import box_infonce as B  # stage 213's, unchanged

SCALE, OFFSET, NOISE = 0.1, 0.1, 0.1
RECORD_SEED = 214


def load_t1(bank, split, device):
    """A split's T1 images on the device (float16) and its ids; FLAIR is not loaded."""
    x = torch.from_numpy(np.array(np.load(Path(bank) / f"{split}_t1.npy", mmap_mode="r"), dtype=np.float16)).to(device)
    return x, np.load(Path(bank) / f"{split}_ids.npy", allow_pickle=True).astype(str)


class BoxCodeT1(nn.Module):
    """Stage 213's BoxCode with one trunk for both views."""

    def __init__(self, boxes, units, size):
        super().__init__()
        self.trunk = B.Trunk(size)
        self.embed = nn.Embedding(boxes, B.EMBED)
        self.head = nn.Sequential(nn.Linear(self.trunk.width + B.EMBED, B.HIDDEN), nn.GELU(),
                                  nn.Linear(B.HIDDEN, units))

    def forward(self, x, box_ids):
        return self.head(torch.cat([self.trunk(x), self.embed(box_ids)], 1))


def augment(x, gen):
    """Windows (M, 2, S, S, S), values then mask: each window's values inside the box multiplied by 1 + N(0, SCALE^2)
    and moved by N(0, OFFSET^2), plus N(0, NOISE^2) per voxel; 0 outside the box; the mask unchanged."""
    m = x[:, 1:2]
    k = x.shape[0]
    a = 1 + SCALE * torch.randn((k, 1, 1, 1, 1), generator=gen, device=x.device)
    b = OFFSET * torch.randn((k, 1, 1, 1, 1), generator=gen, device=x.device)
    e = NOISE * torch.randn(m.shape, generator=gen, device=x.device)
    return torch.cat([(x[:, :1] * a + b + e) * m, m], 1)


def step_backward(model, t1, labels, centres, boxes, subjects, s1, s2, size, chunks, amp, scaler, gen):
    """Stage 213's step_backward with both views from T1, each augmented on its own."""
    loss = 0.0
    k, b = len(boxes), len(subjects)
    for part in torch.arange(k, device=boxes.device).chunk(chunks):
        bx = boxes[part]
        ids = bx.repeat_interleave(b)
        w1 = augment(B.windows(t1, labels, centres, bx, subjects, s1[part], size), gen)
        w2 = augment(B.windows(t1, labels, centres, bx, subjects, s2[part], size), gen)
        with torch.autocast(device_type=boxes.device.type, dtype=torch.float16, enabled=amp):
            z1, z2 = model(w1, ids), model(w2, ids)
        part_loss = B.infonce(z1.float().view(len(bx), b, -1), z2.float().view(len(bx), b, -1))[0] * len(bx) / k
        scaler.scale(part_loss).backward()
        loss = loss + part_loss.detach()
    return loss


@torch.no_grad()
def all_codes(model, t1, labels, centres, subjects, size, k, gen=None, box_chunk=16, subject_chunk=64):
    """Every box's T1 code in `subjects`, unshifted: (K, B, units). With `gen`, each window is augmented first."""
    rows = []
    for s0 in range(0, len(subjects), subject_chunk):
        subj = subjects[s0:s0 + subject_chunk]
        part = []
        for b0 in range(0, k, box_chunk):
            boxes = torch.arange(b0, min(b0 + box_chunk, k), device=t1.device)
            shifts = torch.zeros((len(boxes), len(subj), 3), dtype=torch.long, device=t1.device)
            x = B.windows(t1, labels, centres, boxes, subj, shifts, size)
            if gen is not None:
                x = augment(x, gen)
            part.append(model(x, boxes.repeat_interleave(len(subj))).view(len(boxes), len(subj), -1))
        rows.append(torch.cat(part, 0))
    return torch.cat(rows, 1)


def monitor(model, t1, labels, centres, subjects, size, k):
    """The loss and top-1 between two augmented, unshifted copies, the same draw at every record."""
    model.eval()
    gen = torch.Generator(device=t1.device).manual_seed(RECORD_SEED)
    z1 = all_codes(model, t1, labels, centres, subjects, size, k, gen)
    z2 = all_codes(model, t1, labels, centres, subjects, size, k, gen)
    model.train()
    with torch.no_grad():
        return float(B.infonce(z1, z2)[0]), float(B.top1(z1, z2).mean())


def train(a):
    device = torch.device(a.device)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    amp = device.type == "cuda"
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    labels_np = np.load(a.parcels)[a.key].astype(np.int64)
    k = int(labels_np.max()) + 1
    config = {"stage": 214, "pair": "t1-t1", "bank": str(a.bank), "parcels": str(a.parcels),
              "parcels_sha256": B.sha256(a.parcels), "key": a.key, "boxes": k, "seed": a.seed, "steps": a.steps,
              "boxes_per_step": a.boxes, "subjects_per_step": a.subjects, "units": a.units, "jitter": a.jitter,
              "window": a.window, "scale": SCALE, "offset": OFFSET, "noise": NOISE, "tau": B.TAU, "lr": B.LR,
              "clip": B.CLIP, "channels": B.CHANNELS, "embed": B.EMBED, "hidden": B.HIDDEN,
              "precision": "float16 autocast" if amp else "float32", "chunks": a.chunks, "torch": torch.__version__}
    (run / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    labels = torch.from_numpy(labels_np).to(device)
    centres = torch.from_numpy(B.box_centres(labels_np, k)).to(device)
    t1, ids = load_t1(a.bank, "train", device)
    vt1, vids = load_t1(a.bank, "val", device)
    n = len(ids)
    print(f"train {n} subjects, val {len(vids)}; {k} boxes; window {a.window}^3; T1 against T1; device {device}",
          flush=True)
    torch.manual_seed(a.seed)
    model = BoxCodeT1(k, a.units, a.window).to(device)
    torch.save(model.state_dict(), run / "model_0.pt")
    opt = torch.optim.Adam(model.parameters(), lr=B.LR)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    order = np.random.default_rng(a.seed + 10000)
    shift = np.random.default_rng(a.seed + 1)
    gen = torch.Generator(device=device).manual_seed(a.seed + 2)
    watch_fit = torch.from_numpy(np.random.default_rng(a.seed).choice(n, min(B.MONITOR, n), replace=False)).to(device)
    watch_val = torch.from_numpy(np.arange(min(B.MONITOR, len(vids)))).to(device)
    log = open(run / "log.jsonl", "a")
    start, running = time.time(), []
    for step in range(1, a.steps + 1):
        boxes = torch.from_numpy(order.choice(k, a.boxes, replace=False)).to(device)
        subj = torch.from_numpy(order.choice(n, a.subjects, replace=False)).to(device)
        s1, s2 = (torch.from_numpy(shift.integers(-a.jitter, a.jitter + 1, (a.boxes, a.subjects, 3))).to(device)
                  for _ in range(2))
        opt.zero_grad(set_to_none=True)
        loss = step_backward(model, t1, labels, centres, boxes, subj, s1, s2, a.window, a.chunks, amp, scaler, gen)
        if not torch.isfinite(loss):
            raise SystemExit(f"stage 214 training: the loss is not finite at step {step}")
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), B.CLIP)
        scaler.step(opt)
        scaler.update()
        running.append(float(loss))
        if step % a.every == 0 or step == a.steps:
            fit = monitor(model, t1, labels, centres, watch_fit, a.window, k)
            val = monitor(model, vt1, labels, centres, watch_val, a.window, k)
            rec = {"step": step, "train_loss": float(np.mean(running)), "fit_loss": fit[0], "fit_top1": fit[1],
                   "val_loss": val[0], "val_top1": val[1], "seconds": round(time.time() - start, 1)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(json.dumps(rec), flush=True)
            running = []
    torch.save(model.state_dict(), run / "model.pt")
    (run / "DONE").write_text(f"{a.steps}\n")
    print(f"trained {a.steps} steps in {time.time() - start:.0f} s", flush=True)


def export(run, out, untrained=False, device=None):
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if not untrained and not (run / "DONE").exists():
        raise SystemExit(f"{run} has no finished training")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if B.sha256(cfg["parcels"]) != cfg["parcels_sha256"]:
        raise SystemExit("the parcels file changed since training")
    labels_np = np.load(cfg["parcels"])[cfg["key"]].astype(np.int64)
    k = cfg["boxes"]
    labels = torch.from_numpy(labels_np).to(device)
    centres = torch.from_numpy(B.box_centres(labels_np, k)).to(device)
    model = BoxCodeT1(k, cfg["units"], cfg["window"]).to(device)
    model.load_state_dict(torch.load(run / ("model_0.pt" if untrained else "model.pt"), map_location=device))
    model.eval()
    arrays = {}
    for split in B.SPLITS:
        t1, ids = load_t1(cfg["bank"], split, device)
        z = all_codes(model, t1, labels, centres, torch.arange(len(ids), device=device), cfg["window"], k)
        arrays[f"{split}_t1"] = z.permute(1, 0, 2).cpu().numpy().astype(np.float32)  # (subjects, boxes, units)
        arrays[f"{split}_ids"] = ids
        del t1
        if device.type == "cuda":
            torch.cuda.empty_cache()
    meta = {"run": str(run), "pair": "t1-t1", "untrained": bool(untrained), "boxes": k, "units": cfg["units"],
            "seed": cfg["seed"]}
    np.savez(out, meta=json.dumps(meta), **arrays)
    print(f"exported {sum(len(arrays[f'{s}_ids']) for s in B.SPLITS)} subjects x {k} boxes x {cfg['units']} units "
          f"to {out}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "export":
        p = argparse.ArgumentParser()
        p.add_argument("cmd")
        p.add_argument("run")
        p.add_argument("out")
        p.add_argument("--untrained", action="store_true")
        p.add_argument("--device", default=None)
        a = p.parse_args(argv)
        export(a.run, a.out, a.untrained, a.device)
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("train",))
    p.add_argument("bank")
    p.add_argument("parcels")
    p.add_argument("run")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--key", default="GEO256")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--boxes", type=int, default=16)
    p.add_argument("--subjects", type=int, default=64)
    p.add_argument("--units", type=int, default=32)
    p.add_argument("--jitter", type=int, default=3)
    p.add_argument("--every", type=int, default=1000)
    p.add_argument("--window", type=int, default=26)
    p.add_argument("--chunks", type=int, default=2)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
