"""Stage 321, after the reading (NOTES.md, "Why burden goes"): what explains the far-visit codes without burden? Not one of
the stage's rules: written after the result was seen, on saved runs, no training.

  python why321.py encode    GPU: the codes of the 2,000 training people at both visits -> why/SIZE.npz
  python why321.py read      -> why321.txt:
     A  when each run picks burden up: the trainer's own burden read, logged every 2,000 steps
     B  the training loss of each far-visit code on the same pairs, so that codes with and without burden can be compared
     C  the lesion's place: do the same-visit codes still read burden at the second visit when the lesion has moved?
     D  another reader (boosted trees) on what the far-visit codes at size r00 seem to have lost

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.
"""

import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import score321 as R

S = Path(__file__).resolve().parent
D = S.parents[1]
MAIN = "out/burden_feasibility_20261102/bank_causal_nofield_fixedpos"
VISITS = "/data/natalia/synthetic_banks/stage321"
SIZES = ("r90", "r60", "r30", "r00")  # the order of visit321.py's centres.npy, after the first visit
LEARNT = 0.70  # the trainer's burden read: its causes alone give .55 to .60, a code that holds it .85 to .92
BURDEN = R.NAMES.index("burden")
OTHERS = [0, 1, 5, 6]  # brain, ventricle, thickness, temporal: lasting factors that every code holds
BATCHES, PEOPLE, TAU = 400, 32, 0.1


def cells_at(size):
    return ["F_" + size] + (["S_r00"] if size == "r00" else [])


def encode():
    import code_audit
    import torch
    import warm

    device = torch.device("cuda")

    def in_memory(root):
        """The bank's training people with their scans on the GPU, each file read once and in order (spinning disk)."""
        bank = warm.Bank(root, "train", "t1_04", residual=True)
        few, plain = np.arange(5, 37), bank.images
        wanted = plain(few, device)
        views = [[torch.from_numpy(np.array(a)).to(device) for a in pair]
                 for pair in ((bank.t1, bank.residuals[0]), (bank.flair, bank.residuals[1]))]

        def images(indices, device):
            rows = torch.as_tensor(np.asarray(indices), device=device)
            return torch.cat([torch.stack([a[rows].float() for a in pair], 1) for pair in views])

        if not torch.equal(images(few, device), wanted):
            raise SystemExit(f"{root}: the scans on the GPU are not what the trainer's loader gives")
        bank.images = images
        return bank

    (S / "why").mkdir(exist_ok=True)
    first = in_memory(MAIN)
    for size in SIZES:
        second, out = in_memory(f"{VISITS}/{size}"), {}
        for cell in cells_at(size):
            for seed in R.SEEDS:
                _, model, pool, residual, step = code_audit.load_run(D / "runs" / R.run_name(cell, seed), device)
                if not residual or step != R.STEPS:
                    raise SystemExit(f"{cell} s{seed}: residual {residual}, step {step}")
                codes = [warm.features(model, b, device, pool=pool)["code"] for b in (first, second)]
                out[f"{cell}_s{seed}"] = np.asarray(codes, np.float32)  # visit x view x person x unit
                print(cell, seed, out[f"{cell}_s{seed}"].shape, flush=True)
        np.savez(S / "why" / f"{size}.npz", **out)
        del second


# --- A ---------------------------------------------------------------------------------------------------------------


def burden_trace(text):
    """[(step, the lower view's burden read)] from a run's log."""
    found = re.findall(r"^step +(\d+) code volume R2 T1 ([+-][\d.]+) FLAIR ([+-][\d.]+)", text.replace("\0", ""), re.M)
    return [(int(s), min(float(a), float(b))) for s, a, b in found]


def learnt_at(trace):
    """The step at which the read first reaches LEARNT, on the straight line between two logged steps; None if never."""
    for (s0, r0), (s1, r1) in zip(trace, trace[1:]):
        if r0 < LEARNT <= r1:
            return s0 + (s1 - s0) * (LEARNT - r0) / (r1 - r0)
    return None


# --- B ---------------------------------------------------------------------------------------------------------------


def batches(latents, near):
    """BATCHES sets of 32 people: drawn at random, or a person and the 31 nearest in the lasting factors that every code
    holds, which is what a code without burden would call its neighbours. The same sets for every code."""
    rng = np.random.default_rng(321)
    if not near:
        return np.stack([rng.choice(len(latents), PEOPLE, replace=False) for _ in range(BATCHES)])
    z = latents[:, OTHERS]
    z = (z - z.mean(0)) / z.std(0)
    anchors = rng.choice(len(z), BATCHES, replace=False)
    return np.stack([np.argsort(((z - z[a]) ** 2).sum(1))[:PEOPLE] for a in anchors])


def pair_loss(codes, sets, visit):
    """The trainer's InfoNCE (each view standardized over the batch, cosine, both directions summed), T1 of the drawn visit
    with the FLAIR of the other visit. codes: visit x view x person x unit; visit: 0 or 1 for each person."""
    person = np.arange(codes.shape[2])
    pair = np.stack([codes[visit, 0, person], codes[1 - visit, 1, person]])[:, sets].astype(np.float64)  # view x set x 32 x unit
    pair = (pair - pair.mean(2, keepdims=True)) / (pair.std(2, ddof=1, keepdims=True) + 1e-6)
    pair /= np.linalg.norm(pair, axis=-1, keepdims=True)
    cos = np.einsum("sau,sbu->sab", pair[0], pair[1]) / TAU
    own = np.einsum("saa->sa", cos)
    return float(sum((np.log(np.exp(cos).sum(axis)) - own).mean() for axis in (1, 2)))


# --- C ---------------------------------------------------------------------------------------------------------------


def burden_read(job):
    """The paper's reader, fitted on the 1,000 test people, reads burden's own part of the training people at both visits.
    Returns the predictions, visit x person, in units of the own part's spread."""
    from nonlinear_complete import GRID
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.model_selection import GridSearchCV
    from threadpoolctl import threadpool_limits

    seed, view = job
    bundle = np.load(S / "bundles" / f"S_r00_s{seed}.npz", allow_pickle=True)
    x, y = np.asarray(bundle[f"emb_view{view + 1}"], np.float64), np.asarray(bundle["z_own"][:, BURDEN], np.float64)
    mean, sd = x.mean(0), x.std(0)
    codes = np.load(S / "why" / "r00.npz")[f"S_r00_s{seed}"][:, view]
    with threadpool_limits(limits=1):
        reader = GridSearchCV(KernelRidge(kernel="rbf"), GRID, cv=3).fit((x - mean) / sd, (y - y.mean()) / y.std())
        return np.stack([reader.predict((c - mean) / sd) for c in codes]) * y.std() + y.mean()


def boosted_read(job):
    """Boosted trees (code_audit.py's, 5 folds) on one code: the lower view's R2 of the own parts of burden, lr and sulcal."""
    import code_audit
    from threadpoolctl import threadpool_limits

    bundle = np.load(S / "bundles" / f"{job}.npz", allow_pickle=True)
    own = np.asarray(bundle["z_own"], np.float64)
    with threadpool_limits(limits=1):
        return [min(code_audit.boosted(np.asarray(bundle[k], np.float64), own[:, R.NAMES.index(f)])
                    for k in ("emb_view1", "emb_view2")) for f in ("burden", "lr", "sulcal")]


def read():
    sys.path[:0] = [str(D), str(D / "causal" / "stage96")]
    import own_variation

    lines = []
    say = lines.append
    scores = json.loads((S / "scores.json").read_text())
    holds = {(c, s): float(R.lower(scores[f"{c}_s{s}"])[BURDEN]) for c in R.CELLS for s in R.SEEDS}
    say("A. When does a run pick burden up? The step at which the trainer's burden read passes .70 (its causes alone give "
        ".55 to .60), seeds 66 to 70;")
    say("   in brackets the read at the last step")
    for c in R.CELLS:
        cells = []
        for s in R.SEEDS:
            trace = burden_trace((D / "logs" / f"{R.run_name(c, s)}.log").read_text(errors="replace"))
            at = learnt_at(trace)
            cells.append(f"{'never' if at is None else f'{at:,.0f}':>7s} ({trace[-1][1]:.2f})")
        say(f"   {c:6s}" + " ".join(cells))

    first = np.load(f"{MAIN}/train_zc.npy").astype(np.float64)
    visit = np.random.default_rng(322).integers(0, 2, len(first))
    say("")
    say("B. The training loss of each far-visit code on the same pairs (chance 6.93), with the own-part R2 of burden")
    for size in SIZES:
        codes = np.load(S / "why" / f"{size}.npz")
        for near, title in ((False, "random people"), (True, "neighbours in the four other lasting factors")):
            sets = batches(first, near)
            rows = [(pair_loss(codes[f"F_{size}_s{s}"], sets, visit), holds[f"F_{size}", s], s) for s in R.SEEDS]
            say(f"   {size}, {title}: " + ", ".join(f"s{s} {loss:.2f} (burden {r:.2f})" for loss, r, s in sorted(rows)))

    scm, scale, nonlinearity = own_variation.scm_settings()
    own = own_variation.targets(first, scm, scale, nonlinearity, [2])["own"][:, 0]
    centres, volume = np.load(f"{VISITS}/centres.npy"), np.load(f"{MAIN}/train_vox.npy")
    moved = np.linalg.norm(centres[:, 1 + SIZES.index("r00")] - centres[:, 0], axis=1)
    jobs = [(s, v) for s in R.SEEDS for v in (0, 1)]
    with ProcessPoolExecutor(6) as pool:
        guess = np.stack(list(pool.map(burden_read, jobs))).reshape(len(R.SEEDS), 2, 2, len(own))  # seed x view x visit x person
    groups = {"everyone": np.ones(len(own), bool), "stayed (up to half a voxel)": (moved <= 0.5) & (volume > 1),
              "moved up to 2 voxels": (moved > 0.5) & (moved <= 2) & (volume > 1),
              "moved 2 to 5": (moved > 2) & (moved <= 5) & (volume > 1), "moved more than 5": (moved > 5) & (volume > 1)}
    say("")
    say("C. The same-visit codes' read of burden's own part, by how far the lesion moved between the visits (size r00; mean of "
        "five seeds)")
    say(f"   {'':30s}{'people':>7s}{'first visit T1 / FLAIR':>25s}{'second visit T1 / FLAIR':>26s}{'T1-FLAIR correlation, same / far':>35s}")
    for name, who in groups.items():
        error = ((guess[..., who] - own[who]) ** 2).mean(-1) / own.var()  # against everyone's spread, so rows compare
        r2 = 1 - error.mean(0)  # view x visit
        same, far = [], []
        for g in guess[..., who]:
            same += [np.corrcoef(g[0, v], g[1, v])[0, 1] for v in (0, 1)]
            far += [np.corrcoef(g[0, v], g[1, 1 - v])[0, 1] for v in (0, 1)]
        say(f"   {name:30s}{who.sum():7d}{f'{r2[0, 0]:.2f} / {r2[1, 0]:.2f}':>25s}{f'{r2[0, 1]:.2f} / {r2[1, 1]:.2f}':>26s}"
            f"{f'{np.mean(same):.3f} / {np.mean(far):.3f}':>35s}")
    jobs = [f"{c}_s{s}" for c in ("S_r00", "F_r00") for s in R.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        trees = dict(zip(jobs, pool.map(boosted_read, jobs)))
    say("")
    say("D. Boosted trees instead of the paper's reader: own-part R2, lower of T1 and FLAIR, seeds 66 to 70")
    for c in ("S_r00", "F_r00"):
        say(f"   {c}: " + "; ".join(f + " " + " ".join(f"{trees[f'{c}_s{s}'][i]:.2f}" for s in R.SEEDS)
                                    for i, f in enumerate(("burden", "lr", "sulcal"))))
    (S / "why321.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"encode": encode, "read": read}[sys.argv[1]]()
