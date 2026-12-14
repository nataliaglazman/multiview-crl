"""Stage 160 (rules in HANDOFF section 6, written 8 Dec 14:54, before this code ran): crop training with learned sharing
(Yao et al., ICLR 2024). One MLP per crop and view (part D's, 64 -> 128 -> 128 -> K), a learned gate per crop and unit
(the same in both views); for every pair of crops, InfoNCE on the units both crops keep (logits = minus the squared
Euclidean distance over the product of their gates), plus a small cost per kept unit. After training, a block is the
set of units with the same signature (the crops whose gate is on).

    python learned.py synthetic OUT.json [--jobs 6]        PC: stage 145's four crops, seeds 160-164 (rule S160)
    python learned.py rules [--synthetic OUT.json] [--summary TXT]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402
import slots as SL  # noqa: E402

G, F, R = RA.G, RA.F, RA.R
VIEWS = RA.VIEWS
K_SYN, K_ADNI = 12, 16
GATE_COST = 0.01
STEPS = 6000
BATCH = 256
LR = 1e-3
TAU = (1.0, 0.05)
SEEDS_SYN = (160, 161, 162, 163, 164)
PART_D_ALL = {"brain": 0.77, "ventricle": 0.13, "thickness + lr + sulcal": 0.40}  # stage 156's medians (rules)
FLOOR_MARGIN = 0.05
FOUND_OF = 4  # of 5 seeds


def pairs(crops):
    return [(r, s) for i, r in enumerate(crops) for s in crops[i:]]


def train(feats, crops, views, K, seed, steps=STEPS, batch=BATCH):
    """Encoders and gates trained on feats ({f"{crop}_{view}": (n, k)}). Returns embed(feats, trained=True) giving each
    crop-view's output times its hard gates, the gate probabilities (crops x K) and a loss trace."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keys = [f"{c}_{v}" for c in crops for v in views]
    stats = {k: (feats[k].mean(0), feats[k].std(0) + 1e-8) for k in keys}

    def net(k):
        return torch.nn.Sequential(torch.nn.Linear(feats[k].shape[1], SL.HIDDEN), torch.nn.SiLU(),
                                   torch.nn.Linear(SL.HIDDEN, SL.HIDDEN), torch.nn.SiLU(),
                                   torch.nn.Linear(SL.HIDDEN, K))
    nets = torch.nn.ModuleDict({k: net(k) for k in keys})
    init = {k: v.clone() for k, v in nets.state_dict().items()}
    logits = torch.nn.Parameter(torch.zeros(len(crops), K))
    index = {c: i for i, c in enumerate(crops)}
    data = {k: torch.as_tensor((feats[k] - stats[k][0]) / stats[k][1], dtype=torch.float32) for k in keys}
    n = len(next(iter(data.values())))
    v1, v2 = views
    terms = []
    for r, s in pairs(crops):
        terms.append((f"{r}_{v1}", f"{s}_{v2}", r, s))
        if r != s:
            terms.append((f"{r}_{v2}", f"{s}_{v1}", r, s))
    opt = torch.optim.Adam(list(nets.parameters()) + [logits], lr=LR)
    trace = []
    for step in range(steps):
        tau = TAU[0] * (TAU[1] / TAU[0]) ** (step / max(steps - 1, 1))
        u = torch.rand(logits.shape).clamp(1e-6, 1 - 1e-6)
        gates = torch.sigmoid((logits + torch.log(u) - torch.log1p(-u)) / tau)
        rows = torch.as_tensor(rng.choice(n, size=min(batch, n), replace=False))
        out = {k: nets[k](data[k][rows]) for k in keys}
        loss = 0.0
        for a, b, r, s in terms:
            w = gates[index[r]] * gates[index[s]]
            d2 = ((out[a][:, None, :] - out[b][None, :, :]) ** 2 * w).sum(-1)
            target = torch.arange(len(d2))
            loss = loss + 0.5 * (torch.nn.functional.cross_entropy(-d2, target)
                                 + torch.nn.functional.cross_entropy(-d2.T, target))
        loss = loss / len(terms) + GATE_COST * torch.sigmoid(logits).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 500 == 0 or step == steps - 1:
            trace.append((step, float(loss)))
    prob = torch.sigmoid(logits).detach().numpy()
    hard = (prob > 0.5).astype(np.float32)
    trained = {k: v.clone() for k, v in nets.state_dict().items()}

    def embed(f, use_trained=True):
        nets.load_state_dict(trained if use_trained else init)
        with torch.no_grad():
            return {k: nets[k](torch.as_tensor((f[k] - stats[k][0]) / stats[k][1], dtype=torch.float32)).numpy()
                    * hard[index[k.rsplit("_", 1)[0]]] for k in keys}
    return embed, prob, trace


def blocks(prob, crops):
    """{signature (tuple of crops): [units]} from the hard gates; units on in no crop are dropped."""
    out = {}
    for k in range(prob.shape[1]):
        sig = tuple(c for i, c in enumerate(crops) if prob[i, k] > 0.5)
        if sig:
            out.setdefault(sig, []).append(k)
    return out


def recovery(emb, sig, units, target, views=VIEWS):
    """Part D's recovery: mean kernel R2 of the target's columns from the block, per crop copy and view, median."""
    vals = []
    for c in sig:
        for v in views:
            x = emb[f"{c}_{v}"][:, units]
            vals.append(float(np.mean([G.kernel_r2(x, target[:, j]) for j in range(target.shape[1])])))
    return float(np.median(vals))


def synthetic_run(seed, train_feats, test_feats, pieces, targets, crops, steps=STEPS):
    import torch

    torch.set_num_threads(1)
    embed, prob, trace = train(train_feats, crops, VIEWS, K_SYN, seed, steps=steps)
    emb, floor = embed(test_feats), embed(test_feats, use_trained=False)
    found = blocks(prob, crops)
    rows = []
    for i, p in enumerate(pieces):
        sig = tuple(c for c in crops if c in p["signature"])
        row = {"factors": p["factors"], "signature": list(sig), "present": sig in found}
        if sig in found:
            row.update(width=len(found[sig]), recovery=recovery(emb, sig, found[sig], targets[i]),
                       floor=recovery(floor, sig, found[sig], targets[i]))
        rows.append(row)
    table = []
    for sig, units in sorted(found.items(), key=lambda kv: (-len(kv[0]), kv[0])):
        table.append({"signature": list(sig), "width": len(units),
                      "recovery": [recovery(emb, sig, units, t) for t in targets]})
    certain = float(np.mean((prob < 0.1) | (prob > 0.9)))
    return {"seed": seed, "pieces": rows, "blocks": table, "gates": prob.tolist(), "certain": certain, "loss": trace}


def is_found(row, name):
    if not row["present"]:
        return False
    line = PART_D_ALL.get(name)
    return (line is None or row["recovery"] >= line / 2) and row["recovery"] - row["floor"] >= FLOOR_MARGIN


def verdict_s160(counts):
    """counts: {shared piece: seeds found (of 5)}."""
    good = [n for n, c in counts.items() if c >= FOUND_OF]
    if len(good) == len(counts):
        return "learned sharing recovers the subset-shared pieces"
    if len(good) <= 1:
        return "it does not"
    return "unresolved"


def synthetic(out, jobs, steps=STEPS):
    from joblib import Parallel, delayed

    z, groups, test_feats, _ = RA.synthetic_problem()
    step = json.loads(R.STEP_A.read_text())
    pieces = step["pieces"]
    targets = [np.load(R.TARGETS, allow_pickle=True)[f"piece{i}"] for i in range(len(pieces))]
    train_feats = RA.synthetic_train_features(HERE.parent / "stage156" / "synthetic" / "crop_train.npz")
    crops = list(F.CROPS)
    runs = Parallel(n_jobs=jobs, backend="loky")(
        delayed(synthetic_run)(s, train_feats, test_feats, pieces, targets, crops, steps) for s in SEEDS_SYN)
    report = {"stage": 160, "part": "synthetic", "crops": crops, "K": K_SYN, "pieces": pieces, "seeds": list(SEEDS_SYN),
              "runs": runs}
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def rules(synthetic_path=None, summary=None):
    lines = ["== Stage 160: crop training with learned sharing (Yao et al.); synthetic first (rule S160)"]
    if synthetic_path and Path(synthetic_path).exists():
        rep = json.loads(Path(synthetic_path).read_text())
        names = [" + ".join(p["factors"]) for p in rep["pieces"]]
        lines.append(f"-- synthetic: crops {' '.join(rep['crops'])}, K = {rep['K']}, seeds {rep['seeds']}")
        for run in rep["runs"]:
            lines.append(f"   seed {run['seed']}: gates certain {run['certain']:.2f}; blocks "
                         + "; ".join(f"{''.join(b['signature'])}×{b['width']}" for b in run["blocks"]))
        counts = {}
        for i, n in enumerate(names):
            rows = [run["pieces"][i] for run in rep["runs"]]
            hits = sum(is_found(r, n) for r in rows)
            shared = len(rep["pieces"][i]["signature"]) > 1
            if shared:
                counts[n] = hits
            rec = " ".join(f"{r['recovery']:+.2f}/{r['floor']:+.2f}" if r["present"] else "  absent  " for r in rows)
            lines.append(f"   {n:24s} ({' '.join(rows[0]['signature'])}): found in {hits} of {len(rows)}"
                         f"{'' if shared else ' (described)'}; recovery/floor per seed {rec}")
        lines.append(f"rule S160: {verdict_s160(counts)}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synthetic")
    s.add_argument("out", type=Path)
    s.add_argument("--jobs", type=int, default=6)
    r = sub.add_parser("rules")
    r.add_argument("--synthetic", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "synthetic":
        synthetic(a.out, a.jobs)
    else:
        rules(a.synthetic, a.summary)


if __name__ == "__main__":
    main()
