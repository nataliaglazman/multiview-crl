"""Check S11 (rules in HANDOFF section 5, written 2 Dec before its code ran): S10 with realistic overlap, and the control
S10 lacked. CPU only.

S10's setting at coupling .4, seeds 0-5, with S10's loss except that a block's squared distance is averaged over its
units (S10's one-unit loss is the special case; the temperature per unit stays .2). A block's width is the number of
factors its pair shares. Arms:
  global     S10's fourteen views, each also reading brain: the pair for f shares {f, brain}, brain's pair brain alone
             (13 units per set).
  regions    each pair's two views read the same region {brain, f, n(f)}, each with its own noise, style and mixing
             (20 units per set; brain's pair reads {brain, ventricle}).
  controlW   two views that both read all seven factors, one encoder of width W per view (W = 7, 13, 20).
Readouts on the 3,000 test subjects per set, as S10, on the code itself. Set A: the a views' blocks; set B: the b
views'. For global and regions, also the block additive-noise step: in the true causal order of the pairs' factors,
each block's residual on all earlier blocks (multi-output kernel ridge, penalty and width by 3-fold CV).

    python overlap_views.py grid OUT_DIR [--arms ...] [--seeds 0 1 2 3 4 5] [--jobs 6] [--threads 2]
    python overlap_views.py report OUT_DIR [--s10 s10]
    python overlap_views.py smoke
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import bank_like_sim as B
import partial_views as P
import spectral_sim as S

TAU, SCALE = 0.2, 0.4
NEIGHBOUR = {"brain": "ventricle", "ventricle": "burden", "burden": "ventricle", "thickness": "temporal",
             "temporal": "thickness", "lr": "sulcal", "sulcal": "temporal"}
ARMS = ("global", "regions", "control7", "control13", "control20")
MATCH = {"global": "control13", "regions": "control20"}


def design(arm):
    """Each view's factor names (the pair's own factor first), each pair's shared factors, and each block's width."""
    if arm.startswith("control"):
        return [list(B.NAMES), list(B.NAMES)], [list(B.NAMES)], [int(arm[len("control"):])]
    views = []
    for f in B.NAMES:
        for side in (0, 1):
            if arm == "global":
                names = list(P.REGIONS[f][side])
                names += [] if "brain" in names else ["brain"]
            else:
                names = [f] + [g for g in ("brain", NEIGHBOUR[f]) if g != f]
            views.append(names)
    shared = [[g for g in views[2 * k] if g in views[2 * k + 1]] for k in range(len(B.NAMES))]
    for k, f in enumerate(B.NAMES):
        want = {f, "brain"} if arm == "global" else {f, "brain", NEIGHBOUR[f]}
        assert set(shared[k]) == want, (arm, f, shared[k])
    return views, shared, [len(s) for s in shared]


class Encoders(nn.Module):
    """One MLP per view (max_in -> 256 -> 256 -> width, GELU), run as one batched computation; inputs zero-padded."""

    def __init__(self, views, max_in, width, hidden=256):
        super().__init__()
        sizes = [max_in, hidden, hidden, width]
        self.w, self.b = nn.ParameterList(), nn.ParameterList()
        for a, c in zip(sizes[:-1], sizes[1:]):
            bound = 1 / np.sqrt(a)
            self.w.append(nn.Parameter(torch.empty(views, a, c).uniform_(-bound, bound)))
            self.b.append(nn.Parameter(torch.empty(views, 1, c).uniform_(-bound, bound)))

    def forward(self, x):
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            x = torch.baddbmm(b, x, w)
            if i < len(self.w) - 1:
                x = F.gelu(x)
        return x


def make_views(z, gen, mixes, views, max_in):
    xs, reads = [], []
    for v, names in enumerate(views):
        cols = [B.NAMES.index(f) for f in names]
        r = z[:, cols] + B.READ_NOISE * torch.randn(z.shape[0], len(cols), generator=gen)
        x = mixes[v](torch.cat([r, torch.randn(z.shape[0], B.STYLE, generator=gen)], 1))
        xs.append(F.pad(x, (0, max_in - x.shape[1])))
        reads.append(r)
    return torch.stack(xs), reads


def set_readings(reads, side, control):
    """One reading per factor for a set: its own view's (control) or each pair's view on that side."""
    if control:
        return reads[side]
    return torch.stack([reads[2 * k + side][:, 0] for k in range(len(B.NAMES))], 1)


def spans_of(widths):
    ends = np.cumsum(widths)
    return [(int(e - w), int(e)) for e, w in zip(ends, widths)]


def anm_blocks(train, test, spans, order):
    """Each block's residual on all blocks earlier in the order, fitted on training subjects."""
    out = test.copy()
    for i in range(1, len(order)):
        k, prev = order[i], order[:i]
        cols = np.concatenate([np.arange(*spans[j]) for j in prev])
        own = np.arange(*spans[k])
        pred = P.kfit(train[:, cols], train[:, own]).predict(test[:, cols])
        out[:, own] = test[:, own] - pred.reshape(len(test), -1)
    return out


def block_measures(code, spans, shared, z):
    out = []
    for (lo, hi), names in zip(spans, shared):
        blk = code[:, lo:hi]
        cols = [B.NAMES.index(g) for g in names]
        contains = B.kernel_r2(blk, z[:, cols])
        pure = B.kernel_r2(B.standardize(z[:, cols]), blk)
        out.append({"shared": names, "contains": contains, "pure": pure})
    return out


def run(arm, seed, steps=None):
    B.OWN_SCALE = SCALE
    steps = steps or B.STEPS
    control = arm.startswith("control")
    views, shared, widths = design(arm)
    max_in = max(len(v) for v in views) + B.STYLE
    width = max(widths)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(10_000 + seed)
    mixes = [S.mixing(len(names) + B.STYLE, 400 + v) for v, names in enumerate(views)]
    data = torch.Generator().manual_seed(30_005)
    z_train, _ = B.content(B.TRAIN, data)
    x_train, r_train = make_views(z_train, data, mixes, views, max_in)
    pairs = len(shared)
    enc = Encoders(len(views), max_in, width)
    opt = torch.optim.Adam(enc.parameters(), lr=1e-3)
    w_t = torch.tensor(widths, dtype=torch.float32)
    mask = (torch.arange(width)[None, :] < w_t[:, None]).float()
    target = torch.arange(B.BATCH).repeat(pairs)
    perm, pos, trace = torch.randperm(B.TRAIN, generator=gen), 0, []
    for step in range(steps):
        if pos + B.BATCH > B.TRAIN:
            perm, pos = torch.randperm(B.TRAIN, generator=gen), 0
        idx = perm[pos : pos + B.BATCH]
        pos += B.BATCH
        u = enc(x_train[:, idx])
        u = (u - u.mean(1, keepdim=True)) / (u.std(1, keepdim=True) + 1e-6)
        a, b = u[0::2], u[1::2]
        d = (((a[:, :, None, :] - b[:, None, :, :]) ** 2) * mask[:, None, None, :]).sum(-1) / w_t[:, None, None]
        logits = -d / TAU
        loss = F.cross_entropy(logits.reshape(-1, B.BATCH), target) + F.cross_entropy(
            logits.transpose(1, 2).reshape(-1, B.BATCH), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 2000 == 0 or step == steps - 1:
            trace.append([step, round(float(loss), 4)])
    test = torch.Generator().manual_seed(20_005)
    z_test, own = B.content(B.TEST, test)
    x_test, r_test = make_views(z_test, test, mixes, views, max_in)
    with torch.no_grad():
        e_train, e_test = enc(x_train).numpy().astype(np.float64), enc(x_test).numpy().astype(np.float64)
    own, z_test = own.numpy().astype(np.float64), z_test.numpy().astype(np.float64)
    spans = spans_of(widths)
    result = {"arm": arm, "seed": seed, "scale": SCALE, "steps": steps, "widths": widths, "shared": shared,
              "loss": trace, "sets": {}}
    for name, side in (("A", 0), ("B", 1)):
        tr = np.concatenate([e_train[2 * k + side, :, : widths[k]] for k in range(pairs)], 1)
        te = np.concatenate([e_test[2 * k + side, :, : widths[k]] for k in range(pairs)], 1)
        m, s = tr.mean(0), tr.std(0)
        tr, te = (tr - m) / s, (te - m) / s
        rte = set_readings(r_test, side, control).numpy().astype(np.float64)
        rte = (rte - rte.mean(0)) / rte.std(0)
        ceiling = B.kernel_r2(rte, own)
        entry = {"ceiling": ceiling, "units": P.readout(te, own, ceiling),
                 "blocks": block_measures(te, spans, shared, z_test)}
        if not control:
            entry["anm"] = P.readout(anm_blocks(tr, te, spans, P.TRUE_ORDER), own, ceiling)
        result["sets"][name] = entry
    for key in ("units", "anm"):
        if key in result["sets"]["A"]:
            result[key] = {k: all(result["sets"][s][key][k] for s in "AB") for k in ("holds", "complete")}
    return result


def _job(job):
    arm, seed, out, threads = job
    torch.set_num_threads(threads)
    if out.exists():
        return f"{out.name} exists"
    r = run(arm, seed)
    out.write_text(json.dumps(r, indent=1))
    last = min(r["sets"][s]["units"]["last"] for s in "AB")
    return f"{arm} seed {seed}: complete {r['units']['complete']}, holds {r['units']['holds']}, last {last:.2f}"


def grid(folder, arms, seeds, jobs, threads):
    folder.mkdir(parents=True, exist_ok=True)
    todo = [(arm, sd, folder / f"{arm}_s{sd}.json", threads) for arm in arms for sd in seeds]
    with Pool(jobs) as pool:
        for line in pool.imap_unordered(_job, todo):
            print(line, flush=True)


def s10_counts(folder):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("scale0.4_s*.json"))]
    if not rows:
        return None
    return {"n": len(rows), "complete": sum(r["units"]["complete"] for r in rows),
            "holds": sum(r["units"]["holds"] for r in rows),
            "last": [min(r["sets"][s]["units"]["last"] for s in "AB") for r in rows]}


def report(folder, s10):
    rows = [json.loads(p.read_text()) for p in sorted(folder.glob("*_s*.json"))]
    print("== Check S11: S10 with realistic overlap, and its control (S10's setting at .4; 6 seeds per arm; on the code")
    print("   itself: complete = every own part's kernel R2 >= .7 of the readings' ceiling in both sets; holds = the")
    print("   linear rule in both sets)")
    counts = {}
    ref = s10_counts(s10)
    if ref:
        counts["s10"] = (ref["complete"], ref["holds"], ref["n"])
        print(f"\n   S10 (7 units, one factor per pair), its code before the step: complete {ref['complete']}/{ref['n']}, "
              f"holds {ref['holds']}/{ref['n']}, last {min(ref['last']):.2f}-{max(ref['last']):.2f}")
    for arm in ARMS:
        sel = [r for r in rows if r["arm"] == arm]
        if not sel:
            continue
        n = len(sel)
        print(f"\n   {arm} ({sum(sel[0]['widths'])} units per set; blocks {sel[0]['widths']}; {n} seeds)")
        keys = (("units", "the code"), ("anm", "after the block step")) if "anm" in sel[0] else (("units", "the code"),)
        for key, label in keys:
            comp, hold = sum(r[key]["complete"] for r in sel), sum(r[key]["holds"] for r in sel)
            if key == "units":
                counts[arm] = (comp, hold, n)
            ratio = np.mean([[min(r["sets"][s][key]["kernel_r2"][j] / max(r["sets"][s]["ceiling"][j], 1e-6)
                                  for s in "AB") for j in range(len(B.NAMES))] for r in sel], 0)
            last = [min(r["sets"][s][key]["last"] for s in "AB") for r in sel]
            print(f"     {label:21s} complete {comp}/{n}, holds {hold}/{n}, last {min(last):.2f}-{max(last):.2f} | "
                  + " ".join(f"{nm[:5]} {x:.2f}" for nm, x in zip(B.NAMES, ratio)))
        for k in range(len(sel[0]["shared"])):
            names = sel[0]["shared"][k]
            contains = np.mean([[r["sets"][s]["blocks"][k]["contains"] for s in "AB"] for r in sel], (0, 1))
            pure = np.mean([np.mean(r["sets"][s]["blocks"][k]["pure"]) for r in sel for s in "AB"])
            tag = B.NAMES[k] if len(sel[0]["shared"]) > 1 else "all"
            print(f"       block {tag:9s} shares {'/'.join(n[:5] for n in names):40s} factors' R2 from it "
                  + " ".join(f"{x:.2f}" for x in contains) + f"; units explained by them {pure:.2f}")
        print("     final loss " + " ".join(f"{r['loss'][-1][1]:.3f}" for r in sel))
    print()
    for arm, label in (("global", "S11a, global"), ("regions", "S11b, regions"), ("control7", "S11c, control 7"),
                       ("control13", "S11c, control 13"), ("control20", "S11c, control 20")):
        if arm in counts:
            c, h, n = counts[arm]
            short = "" if n == 6 else f" (only {n} runs: no verdict)"
            print(f"{label}: complete {c} of {n} {P.verdict(c, 5, 3)}; holds {h} of {n} {P.verdict(h, 5, 3)}{short}")
    print()
    for arm, ctrl in (("s10", "control7"), ("global", "control13"), ("regions", "control20")):
        if arm in counts and ctrl in counts:
            for i, what in enumerate(("complete", "holds")):
                a, c = P.verdict(counts[arm][i], 5, 3), P.verdict(counts[ctrl][i], 5, 3)
                credit = ("the views' doing" if a == "works" and c == "fails" else
                          "the loss and width do it" if c == "works" else "not attributable")
                print(f"attribution, {arm} against {ctrl}, {what}: arm {a}, control {c}: {credit}")


def smoke():
    B.TRAIN, B.TEST = 300, 450
    for arm in ARMS:
        views, shared, widths = design(arm)
        r = run(arm, 0, steps=30)
        print(arm, "widths", widths, "units", r["units"], "anm", r.get("anm"), "sets",
              {s: len(r["sets"][s]["units"]["own_r2"]) for s in "AB"})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["grid", "report", "smoke"])
    p.add_argument("folder", type=Path, nargs="?")
    p.add_argument("--arms", nargs="*", default=list(ARMS))
    p.add_argument("--seeds", nargs="*", type=int, default=list(B.SEEDS))
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--s10", type=Path, default=Path(__file__).parent / "s10")
    a = p.parse_args()
    if a.cmd == "grid":
        grid(a.folder, a.arms, a.seeds, a.jobs, a.threads)
    elif a.cmd == "report":
        report(a.folder, a.s10)
    else:
        smoke()


if __name__ == "__main__":
    main()
