"""Check S16 (HANDOFF section 5; rules written 7 Dec 2026 before this code ran): do the batch's negatives decide which
own parts InfoNCE keeps? CPU only, synthetic, no ADNI data.

S6's setting, from bank_like_sim.py and spectral_sim.py imported unchanged: the bank's SCM, every factor read with
noise .15 in both views (burden in T1 included), 3 style inputs, mixing seeds 300 and 301, MLP (256, 256), Adam 1e-3,
the recipe's InfoNCE (tau .1 on the sphere, cross-view negatives only, both directions), 20,000 steps, width 10.
Every step draws new subjects from the run's own generator (seed 40,000 + seed), so no subject is seen twice. Arms:

  batch32    InfoNCE over 32 subjects (31 negatives).
  batch2048  InfoNCE over 2,048 subjects (2,047 negatives); a probe only.
  queue      batches of 32. Each view's keys come from a momentum copy of its encoder (m .99, no gradient), updated
             before the keys are computed (MoCo's order). Each query's negatives are the other view's 31 batch keys and
             the 2,016 keys before them in that view's queue, 2,047 in all once the queue is full (it fills from empty
             over the first 63 steps). The current keys join the queue after the step.

Every code is standardized over the batch it was computed in and put on the sphere (spectral_sim.on_sphere); queued
keys keep that standardization. The online encoders are read. Readout, S6's (bank_like_sim.kernel_r2), on the same
3,000 test subjects (seed 20,005): an own part is kept when the code's kernel R2 is at least .7 of the readings'
ceiling in both views, and a code is complete when it keeps all 7. The bank's linear hold rule is described beside it.

Described only (added before any run): a code early in training can be complete (a 300-step queue run was; the
untrained networks are not), so completeness alone cannot tell a trained code from one that barely trained. Every
code, and the untrained network of each seed (the floor, shared by every arm), also reports its two views' agreement on
the test subjects: top-1 retrieval of each subject's other view among all 3,000, and the InfoNCE loss on test batches
of 32.

    python resolution_sim.py replica [--threads 2]   # S6's ordinary_w10_s0 through this loop, on its fixed training set
    python resolution_sim.py run OUT.json --arm queue --scale 0.4 --seed 0 [--threads 2]
    python resolution_sim.py grid OUT_DIR [--jobs 6] [--threads 2]
    python resolution_sim.py report OUT_DIR
"""

import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import bank_like_sim as B
import spectral_sim as S

HERE = Path(__file__).resolve().parent
ARMS = {"batch32": 32, "batch2048": 2048, "queue": 32}  # subjects per step
CELLS = (("batch2048", 0.4), ("batch2048", 0.8), ("queue", 0.4), ("queue", 0.8), ("batch32", 0.4))  # long runs first
FLOORS = (0.4, 0.8)
SEEDS = tuple(range(6))
WIDTH, STEPS, TAU = 10, 20_000, 0.1
READ_NOISE = 0.15  # every factor in both views, burden in T1 included (S6)
MOMENTUM, QUEUE = 0.99, 2048 - 32
FRESH_SEED = 40_000
S6_REFERENCE = HERE / "s6" / "scale0.4_batch32" / "ordinary_w10_s0.json"
TOLERANCE = 1e-6


def set_scale(scale):
    """bank_like_sim reads these module values when it draws, as its own _job sets them."""
    B.FAINT, B.OWN_SCALE = READ_NOISE, scale


def fresh(n, gen, gs):
    """n new subjects' two inputs."""
    z, _ = B.content(n, gen)
    xs, _ = B.views(z, gen, gs)
    return xs


def queue_infonce(u, k, queues, tau=TAU):
    """The recipe's two-direction InfoNCE, each view's queries against the other view's keys: the batch's keys (the
    positive and the batch's negatives), then that view's queue."""
    target = torch.arange(u.shape[1])
    return sum(F.cross_entropy(u[v] @ torch.cat([k[w], queues[w]]).T / tau, target) for v, w in ((0, 1), (1, 0)))


def negatives(arm, queue_size=QUEUE):
    return ARMS[arm] - 1 + (queue_size if arm == "queue" else 0)


def run(arm, scale, seed, steps=STEPS, width=WIDTH, fixed=False, momentum=MOMENTUM, queue_size=QUEUE, evaluate=True,
        record=None, watch=None):
    """One code. ``fixed`` trains on S6's 2,000 fixed subjects in shuffled epochs instead of fresh draws (the replica).
    For the tests: ``record`` collects every step's loss, ``watch(step, keys, queues)`` sees each queue step before its
    loss, and ``evaluate=False`` stops after training."""
    set_scale(scale)
    batch = ARMS[arm]
    start = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    gs = [S.mixing(len(B.NAMES) + B.STYLE, s) for s in B.MIX_SEEDS]
    if fixed:
        data = torch.Generator().manual_seed(30_005)
        z_train, _ = B.content(B.TRAIN, data)
        x_train, _ = B.views(z_train, data, gs)
    encs = [B.encoder(width) for _ in range(2)]
    opt = torch.optim.Adam([p for e in encs for p in e.parameters()], lr=1e-3)
    if fixed:
        perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
    draw = torch.Generator().manual_seed(FRESH_SEED + seed)
    if arm == "queue":
        key_encs = [copy.deepcopy(e).requires_grad_(False) for e in encs]
        queues = [torch.zeros(0, width) for _ in range(2)]
    trace = []
    for step in range(steps):
        if fixed:
            if pos + batch > B.TRAIN:
                perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
            idx = perm[pos : pos + batch]
            pos += batch
            xs = [x[idx] for x in x_train]
        else:
            xs = fresh(batch, draw, gs)
        u = S.on_sphere(torch.stack([e(x) for e, x in zip(encs, xs)]))
        if arm == "queue":
            with torch.no_grad():
                for key_enc, enc in zip(key_encs, encs):
                    for pk, pq in zip(key_enc.parameters(), enc.parameters()):
                        pk.mul_(momentum).add_(pq, alpha=1 - momentum)
                k = S.on_sphere(torch.stack([key_enc(x) for key_enc, x in zip(key_encs, xs)]))
            if watch:
                watch(step, k, queues)
            loss = queue_infonce(u, k, queues)
        else:
            loss = S.infonce(u, TAU)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if arm == "queue" and queue_size:
            queues = [torch.cat([q, kv])[-queue_size:] for q, kv in zip(queues, k)]
        if record is not None:
            record.append(float(loss))
        if step % 2000 == 0 or step == steps - 1:
            trace.append([step, round(float(loss), 4)])
    result = {
        "check": "S16",
        "arm": arm,
        "scale": scale,
        "seed": seed,
        "width": width,
        "steps": steps,
        "batch": batch,
        "negatives": negatives(arm, queue_size),
        "fresh": not fixed,
        "momentum": momentum if arm == "queue" else None,
        "queue": queue_size if arm == "queue" else 0,
        "read_noise": READ_NOISE,
        "loss": trace,
        "train_seconds": round(time.time() - start, 1),
        "threads": torch.get_num_threads(),
    }
    if not evaluate:
        return result
    result.update(read(encs, gs))
    result["seconds"] = round(time.time() - start, 1)
    return result


def read(encs, gs):
    """S6's readout on the 3,000 test subjects (bank_like_sim.run's, unchanged), and the views' agreement there."""
    test = torch.Generator().manual_seed(20_005)
    z_test, own = B.content(B.TEST, test)
    x_test, readings = B.views(z_test, test, gs)
    with torch.no_grad():
        raw = [e(x) for e, x in zip(encs, x_test)]
        codes = [B.standardize(c).numpy().astype(np.float64) for c in raw]
        u = S.on_sphere(torch.stack(raw))
        sim = u[0] @ u[1].T
        diag = torch.arange(len(sim))
        top1 = [float((sim.argmax(1) == diag).float().mean()), float((sim.argmax(0) == diag).float().mean())]
        test_loss = float(np.mean([float(S.infonce(S.on_sphere(torch.stack([c[i : i + 32] for c in raw])), TAU))
                                   for i in range(0, len(raw[0]) - 31, 32)]))
    own = own.numpy().astype(np.float64)
    reads = [B.last_r2(c, own) for c in codes]
    held = [last >= B.HOLD for _, last in reads]
    code_k = [B.kernel_r2(c, own) for c in codes]
    ceiling = [B.kernel_r2(B.standardize(r.numpy().astype(np.float64)), own) for r in readings]
    kept = [all(code_k[v][j] >= B.KEEP * ceiling[v][j] for v in range(2)) for j in range(len(B.NAMES))]
    return {
        "own_r2": [per for per, _ in reads],
        "last": [last for _, last in reads],
        "views_hold": held,
        "holds": all(held),
        "kernel_r2_code": code_k,
        "kernel_r2_ceiling": ceiling,
        "kept": kept,
        "complete": all(kept),
        "test_top1": top1,
        "test_loss_b32": test_loss,
    }


def floor(scale, seed, width=WIDTH):
    """The untrained network of this seed: every arm's encoders before their first step."""
    set_scale(scale)
    start = time.time()
    torch.manual_seed(seed)
    gs = [S.mixing(len(B.NAMES) + B.STYLE, s) for s in B.MIX_SEEDS]
    encs = [B.encoder(width) for _ in range(2)]
    result = {"check": "S16", "arm": "floor", "scale": scale, "seed": seed, "width": width, "steps": 0,
              "read_noise": READ_NOISE, "loss": [], "threads": torch.get_num_threads()}
    result.update(read(encs, gs))
    result["seconds"] = round(time.time() - start, 1)
    return result


def replica(threads, out=None):
    """S16's precondition: batch 32 on S6's fixed training set reproduces S6's ordinary_w10_s0 (s .4), every kernel
    R2 and the complete flag within 1e-6."""
    torch.set_num_threads(threads)
    ref = json.loads(S6_REFERENCE.read_text())
    setting = (ref["arm"], ref["width"], ref["seed"], ref["batch"], ref["own_scale"], ref["faint_t1"])
    if setting != ("ordinary", WIDTH, 0, 32, 0.4, READ_NOISE):
        raise SystemExit(f"the reference is not S6's ordinary_w10_s0 at s .4 and noise .15: {setting}")
    r = run("batch32", 0.4, 0, fixed=True)
    if out:
        Path(out).write_text(json.dumps(r, indent=1))
    diffs = [abs(a - b) for key in ("kernel_r2_code", "kernel_r2_ceiling")
             for va, vb in zip(r[key], ref[key]) for a, b in zip(va, vb)]
    same_flag = r["complete"] == ref["complete"]
    same_trace = r["loss"] == ref["loss"]
    ok = max(diffs) <= TOLERANCE and same_flag
    print(f"replica of S6's ordinary_w10_s0: largest kernel R2 difference {max(diffs):.2e} over {len(diffs)} values; "
          f"complete {r['complete']} (S6 {ref['complete']}); loss trace {'identical' if same_trace else 'differs'}; "
          f"{r['seconds']:.0f} s on {threads} threads -> {'passes' if ok else 'FAILS'}", flush=True)
    return ok


def name(arm, scale, seed):
    return f"{arm}_s{scale}_seed{seed}.json"


def _job(job):
    arm, scale, seed, out, threads = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    r = floor(scale, seed) if arm == "floor" else run(arm, scale, seed)
    out.write_text(json.dumps(r, indent=1))
    loss = f"loss {r['loss'][-1][1]:.3f}; " if r["loss"] else ""
    return (f"{arm} s{scale} seed {seed}: {'complete' if r['complete'] else 'incomplete'}, keeps {sum(r['kept'])} of 7; "
            f"last {min(r['last']):.2f}; top-1 {min(r['test_top1']):.2f}; {loss}{r['seconds']:.0f} s")


def grid(folder, jobs, threads, cells=CELLS, seeds=SEEDS):
    """The cells' runs, long ones first, then each seed's floor at both scales."""
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(arm, scale, seed, folder / name(arm, scale, seed), threads) for arm, scale in cells for seed in seeds]
    todo += [("floor", scale, seed, folder / name("floor", scale, seed), threads) for scale in FLOORS for seed in seeds]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(f"{time.strftime('%H:%M')} {line}", flush=True)


def s16b(b32, big, queue):
    """S16b's verdict from the complete counts at s .4 (queue None when it failed S16-0)."""
    if big <= b32 + 1:
        return "they do not (fails)"
    if queue is None:
        return "unresolved: the queue failed S16-0, so it is not read"
    if big >= 4 and big >= b32 + 3 and queue >= 4 and queue >= b32 + 3:
        return "negatives decide (works)"
    if big >= 4 and big >= b32 + 3 and queue <= b32 + 1:
        return "samples or stale keys: the split arm decides, with its rules written first"
    return "unresolved"


def report(folder):
    rows = [json.loads(p.read_text()) for p in sorted(Path(folder).glob("*_s*_seed*.json"))]

    def cell(arm, scale):
        return [r for r in rows if r["arm"] == arm and abs(r["scale"] - scale) < 1e-9]

    def complete(arm, scale):
        return sum(r["complete"] for r in cell(arm, scale))

    print("== Check S16: do the batch's negatives decide which own parts InfoNCE keeps? Fresh subjects at every step;")
    print("   width 10; complete = every own part's kernel R2 at least .7 of the readings' ceiling in both views;")
    print("   the bank's linear hold rule (last >= .40) beside it, described")
    rows_shown = (("batch32", 0.4), ("batch2048", 0.4), ("queue", 0.4), ("batch2048", 0.8), ("queue", 0.8),
                  ("floor", 0.4), ("floor", 0.8))
    print("   arm        s    negatives  complete  holds | own parts' code/ceiling ratio (min over views, mean over seeds)")
    for arm, scale in rows_shown:
        sel = cell(arm, scale)
        if not sel:
            print(f"   {arm:10s} {scale:<4} (no runs)")
            continue
        ratio = np.mean([[min(r["kernel_r2_code"][v][j] / max(r["kernel_r2_ceiling"][v][j], 1e-6) for v in range(2))
                          for j in range(len(B.NAMES))] for r in sel], 0)
        negs = f"{sel[0]['negatives']:<10d}" if "negatives" in sel[0] else f"{'untrained':10s}"
        print(f"   {arm:10s} {scale:<4} {negs} {complete(arm, scale)}/{len(sel):<7} "
              f"{sum(r['holds'] for r in sel)}/{len(sel):<4} | "
              + " ".join(f"{n[:5]} {x:.2f}" for n, x in zip(B.NAMES, ratio)))
    print("\n   described: the views' agreement on the 3,000 test subjects (mean over seeds; top-1 = each subject's other")
    print("   view retrieved first among all 3,000, the lower of the two directions), the final training loss, time")
    print("   arm        s    top-1   test loss (batches of 32)  training loss  seconds")
    for arm, scale in rows_shown:
        sel = cell(arm, scale)
        if sel:
            train = f"{np.mean([r['loss'][-1][1] for r in sel]):.3f}" if sel[0]["loss"] else "-"
            print(f"   {arm:10s} {scale:<4} {np.mean([min(r['test_top1']) for r in sel]):.3f}   "
                  f"{np.mean([r['test_loss_b32'] for r in sel]):<26.3f} {train:<14} "
                  f"{np.mean([r['seconds'] for r in sel]):.0f}")
    s6 = {}
    for scale in (0.4, 0.8):
        ref = [json.loads(p.read_text()) for p in sorted((HERE / "s6" / f"scale{scale}_batch32").glob("ordinary_w10_s*.json"))]
        s6[scale] = (sum(r["complete"] for r in ref), len(ref))
    print(f"   described: S6's batch 32 on 2,000 fixed subjects, width 10: s .4 {s6[0.4][0]}/{s6[0.4][1]}, "
          f"s .8 {s6[0.8][0]}/{s6[0.8][1]}")
    n_runs = sum(len(cell(arm, scale)) for arm, scale in CELLS)
    if n_runs < len(CELLS) * len(SEEDS):
        print(f"\nRules not read: {n_runs} of {len(CELLS) * len(SEEDS)} runs present")
        return
    ok = {arm: complete(arm, 0.8) >= 5 for arm in ("batch2048", "queue")}
    print(f"\nS16-0, nothing breaks (s .8: batch 2,048 {complete('batch2048', 0.8)}/6, queue {complete('queue', 0.8)}/6): "
          + "; ".join(f"{arm} {'holds' if good else 'FAILS, not read at s .4'}" for arm, good in ok.items()))
    b32 = complete("batch32", 0.4)
    if b32 >= 4:
        verdict = "memorisation: S6's failure was memorisation, not the negatives; S16b is not read"
    elif b32 <= 2:
        verdict = "not memorisation: go on to S16b"
    else:
        verdict = "unresolved; S16b is read with that caveat"
    print(f"S16a, memorisation? (batch 32 at s .4, fresh subjects: {b32}/6): {verdict}")
    if b32 >= 4:
        return
    if not ok["batch2048"]:
        print("S16b, do the negatives decide: not read (batch 2,048 failed S16-0)")
        return
    big, queue = complete("batch2048", 0.4), complete("queue", 0.4) if ok["queue"] else None
    shown = queue if queue is not None else "not read"
    print(f"S16b, do the negatives decide? (s .4: batch 32 {b32}/6, batch 2,048 {big}/6, queue {shown}/6): "
          + s16b(b32, big, queue))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    rp = sub.add_parser("replica")
    rp.add_argument("--threads", type=int, default=2)
    rp.add_argument("--out", type=Path, default=HERE / "s16_replica.json")
    r = sub.add_parser("run")
    r.add_argument("out", type=Path)
    r.add_argument("--arm", choices=list(ARMS), required=True)
    r.add_argument("--scale", type=float, required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--threads", type=int, default=2)
    g = sub.add_parser("grid")
    g.add_argument("out_dir", type=Path)
    g.add_argument("--jobs", type=int, default=6)
    g.add_argument("--threads", type=int, default=2)
    s = sub.add_parser("report")
    s.add_argument("out_dir", type=Path)
    a = p.parse_args()
    if a.command == "replica":
        return 0 if replica(a.threads, a.out) else 1
    if a.command == "run":
        torch.set_num_threads(a.threads)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        result = run(a.arm, a.scale, a.seed)
        a.out.write_text(json.dumps(result, indent=1))
        print(f"{a.arm} s{a.scale} seed {a.seed}: {'complete' if result['complete'] else 'incomplete'}, keeps "
              f"{sum(result['kept'])} of 7; training {result['train_seconds']:.0f} s, in all {result['seconds']:.0f} s",
              flush=True)
    elif a.command == "grid":
        grid(a.out_dir, a.jobs, a.threads)
    else:
        report(a.out_dir)
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    sys.exit(main())
