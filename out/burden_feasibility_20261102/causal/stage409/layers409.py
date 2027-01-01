"""Stage 409, the job (rules: RULES.md): the drawn ADNI spots in the layers before the code. Nothing is trained.

  python layers409.py quick --adni A --out O       the steps of the three questions once over 8 people; prints no reading
  python layers409.py PART --adni A --out O        one part of the job (PARTS); saves each arm's predictions as they come (one row a person, they stay in O on the cluster)
  python layers409.py rule --adni A --out O        result.json, result.txt from what is there: group results only
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPLITS, VIEWS, SEEDS, STRENGTHS = ("train", "val", "test"), ("t1", "flair"), (42, 1, 2, 3), ("32", "32x4")
LAYERS = {"c3": 6, "last": 9, "code": None}   # how many modules of the encoder are passed
SHORT, LONG, FLAT, FAR, LINE = 512, 2048, 1e-6, 20.0, .40
N, PROCS = int(os.environ.get("S409_TRAIN", 1121)), int(os.environ.get("S409_PROCS", 8))   # S409_*: the trial on made-up people only
CODE_TOL, READ_TOL, NOTHING, DRAWS = 1e-3, 1e-4, .05, 2000
T0 = time.time()
MAIN = [f"32 {k} s{s} c3" for k in ("con", "start") for s in SEEDS]


def say(*a):
    print(f"{time.time() - T0:5.0f} s", *a, flush=True)


def stop(why):
    raise SystemExit(f"STOP: {why}")


# --- people, folds, the reader --------------------------------------------------------------------------------------


def people(adni):
    import spots355

    n, volume, own, _ = spots355.people_of(adni)
    ids = [np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    everyone = np.concatenate(ids)
    if n != N or len(ids[0]) != N or len(set(everyone)) != len(everyone) or len(own) != len(everyone):
        stop("C2: other people")
    for c in STRENGTHS:
        if not all(np.array_equal(np.load(adni / f"stage355/bank_spots{c}/{s}_ids.npy", allow_pickle=True).astype(str), i) for s, i in zip(SPLITS, ids)):
            stop("C2: the scans hold other people, or another order")
    return volume, own, everyone


def shuffled(own):
    return own[np.random.default_rng(409).permutation(len(own))]


def ways(m, n):
    """The five folds of stage 364 over everybody, then the training people alone."""
    import code_to_code as T

    everyone = np.arange(m)
    return [(np.setdiff1d(everyone, held), np.asarray(held)) for held in T.fold_list(m)] + [(everyone[:n], everyone[n:])]


def products(x, fits, device):
    """Products between people of the numbers scaled on each fit's people: [(k, width)], stage 384's way for wide arms."""
    import torch

    out = []
    for fit, _ in fits:
        k, wide, real = torch.zeros((len(x),) * 2, dtype=torch.float64, device=device), x.shape[1] > LONG, 0
        for i in range(0, x.shape[1], 32768):
            z = torch.as_tensor(x[:, i:i + 32768], device=device).double()
            f = z[torch.as_tensor(fit, device=device)]
            mean, sd = f.mean(0), f.std(0, correction=0)
            if wide:
                on = sd > FLAT
                z = ((z[:, on] - mean[on]) / sd[on]).clamp(-FAR, FAR)
                f = z[torch.as_tensor(fit, device=device)]
                mean, sd = f.mean(0), f.std(0, correction=0)
            z = (z - mean) / (sd + 1e-12)
            k += z @ z.T
            real += z.shape[1]
        out.append((k.cpu().numpy() * (SHORT / real if wide else 1), min(real, SHORT) if wide else real))
    return out


def read_arm(job):
    """One arm and scan: predictions of the amounts and of the shuffled amounts, by the folds (everybody) and by the training people's fit (the others)."""
    import score260
    from read384 import kernel_of
    from threadpoolctl import threadpool_limits

    name, ks, volume, y, n = job
    m, grid = len(y), score260.GRIDS["wide"]
    folds, alone, edge = np.full((m, 2), np.nan), np.full((m - n, 2), np.nan), []
    with threadpool_limits(limits=1):
        for w, ((fit, held), (k, width)) in enumerate(zip(ways(m, n), ks)):
            v = (volume - volume[fit].mean()) / (volume[fit].std() + 1e-12)
            kern = kernel_of(k + np.outer(v, v), width + 1, fit, held, grid)
            p, best, first = score260.kprime_columns(kern, y[fit], grid["ridge"])
            if w < 5:
                folds[held] = p
                edge.append([np.isclose(first[0], grid["ridge"][0]), np.isclose(first[0], grid["ridge"][-1]), best[0] % len(grid["alphas"]) == 0, best[0] % len(grid["alphas"]) == len(grid["alphas"]) - 1])
            else:
                alone[held - n] = p
    return name, folds, alone, np.mean(edge, 0)


class Reader:
    """Hands arms to the workers and saves their predictions; no arm is read twice."""

    def __init__(self, out, volume, own, n, device, keep=True):
        self.out, self.volume, self.y, self.n, self.device, self.keep = out, volume, np.c_[own, shuffled(own)], n, device, keep
        self.fits, self.pool, self.jobs = ways(len(own), n), ProcessPoolExecutor(PROCS), []

    def add(self, name, both):
        """both: the two scans' numbers (people x numbers)."""
        if any(not np.isfinite(x).all() for x in both):
            stop(f"{name} is not finite")
        a, b = (products(x, self.fits, self.device) for x in both)
        for scan, ks in (("t1", a), ("flair", b), ("both", [(p + q, i + j) for (p, i), (q, j) in zip(a, b)])):
            file = self.out / f"arms/{name.replace(' ', '_')}_{scan}.npz"
            if not (self.keep and file.exists()):   # a part that was stopped goes on where it was
                self.jobs.append(self.pool.submit(read_arm, (file, ks, self.volume, self.y, self.n)))

    def wait(self, what):
        for j in as_completed(self.jobs):
            file, folds, alone, edge = j.result()
            if not (np.isfinite(folds).all() and np.isfinite(alone).all()):
                stop(f"{file.stem} is not finite")
            tmp = file.with_name(f".{file.name}")
            np.savez(tmp, folds=folds, alone=alone, edge=edge)
            tmp.rename(file)
            say(f"saved {file.stem}")
        self.jobs = []
        say(f"read: {what}")


# --- networks --------------------------------------------------------------------------------------------------------


def files(adni, kind, strength, seed):
    """(checkpoint, saved code, saved reading, its row)."""
    k, step = ("con", 0) if kind == "start" else (kind, 20000)
    tag = f"{k}_{strength}" + ("" if seed == 42 else f"_s{seed}")
    folder = adni / ("stage355" if seed == 42 else "stage364")
    return folder / f"ckpt/{tag}_step{step:05d}/model.pt", folder / f"exports/{tag}_step{step:05d}.npz", folder / f"parts/{tag}.npz", 0 if step == 0 else -1


def network(edge):
    from torch import nn

    layers, last = [], 1
    for wide in (16, 32, 64, 64):
        layers += [nn.Conv3d(last, wide, 4, stride=2, padding=1), nn.GELU()]
        last = wide
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(64 * (edge // 16) ** 3, 512))


def load(path, step, edge, device):
    import torch

    state = torch.load(path, map_location="cpu")
    if int(state["step"]) != step:
        stop(f"{path.parent.name}: a checkpoint of step {state['step']}")
    nets = []
    for p in ("encoder.net.", "encoder_v1.net."):
        net = network(edge)
        net.load_state_dict({k.removeprefix(p): v for k, v in state["model"].items() if k.startswith(p)})
        nets.append(net.to(device).eval())
    return nets


def layers_of(nets, scans, device):
    """layer -> [T1, FLAIR], people x numbers."""
    import torch

    out = {k: [None, None] for k in LAYERS}
    with torch.no_grad():
        for v, net in enumerate(nets):
            for i in range(0, len(scans[v]), 32):
                x = torch.from_numpy(np.asarray(scans[v][i:i + 32])).to(device).float()[:, None]
                third = net[:LAYERS["c3"]](x)
                last = net[LAYERS["c3"]:LAYERS["last"]](third)
                for k, y in (("c3", third.flatten(1)), ("last", last), ("code", net[LAYERS["last"]:](last))):
                    if out[k][v] is None:
                        out[k][v] = np.empty((len(scans[v]), y.shape[1]), np.float32)
                    out[k][v][i:i + len(x)] = y.cpu().numpy()
    return out


def bank(adni, strength, few=None):
    out = []
    for v in VIEWS:
        parts = [np.load(adni / f"stage355/bank_spots{strength}/{s}_{v}.npy", mmap_mode="r") for s in SPLITS]
        out.append(np.concatenate([np.asarray(p) for p in parts]) if few is None else np.concatenate([np.asarray(parts[0][:few[0]]), np.asarray(parts[1][:few[1]])]))
    return out


# --- the scan itself and its loudest patterns ------------------------------------------------------------------------


def voxels(scans, n):
    """The voxels that vary between the training people."""
    out = []
    for x in scans:
        x = x.reshape(len(x), -1)
        out.append(x[:, x[:n].max(0) != x[:n].min(0)].astype(np.float32))
    return out


def loudest(both, n, k, device):
    """Everybody's numbers on the k loudest patterns of the training people's scans, natural size."""
    import torch

    out = []
    for x in both:
        mean, gram, m = x[:n].mean(0, dtype=np.float64).astype(np.float32), 0, len(x)
        for i in range(0, x.shape[1], 32768):
            z = torch.as_tensor(x[:, i:i + 32768] - mean[i:i + 32768], device=device).double()
            gram = gram + z @ z[:n].T
        lam, u = torch.linalg.eigh(gram[:n])
        k = min(k, n - 1)
        lam, u = lam.flip(0)[:k], u.flip(1)[:, :k]
        if not lam[-1] > 1e-9 * lam[0]:
            stop("the scans have fewer patterns than asked for")
        out.append((gram @ u / lam.sqrt()).cpu().numpy())
    return out


def turned(both):
    """Natural size: a random rotation of all numbers, so that the reader's scaling can't make quiet numbers as loud as loud ones."""
    k = both[0].shape[1]
    q = np.linalg.qr(np.random.default_rng(398).standard_normal((k, k)))[0]
    return [x.astype(np.float64) @ q for x in both]


# --- the job ---------------------------------------------------------------------------------------------------------


def pick_device():
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def code_gap(code, saved, everyone, rows=slice(None)):
    with np.load(saved) as d:
        if not np.array_equal(np.concatenate([d[f"ids_{s}"] for s in SPLITS]).astype(str), everyone):
            stop(f"C2: {saved.name} holds other people")
        old = np.concatenate([d[f"code_{s}"] for s in SPLITS], axis=1)
    return max(float((np.abs(code[v] - old[v][rows]) / np.maximum(old[v].std(0), 1e-12)).max()) for v in (0, 1))


# The parts of the job; the job script runs each as a program of its own, with its own time limit. What it saved stays.
PARTS = {"three": "the three questions", "scan": "the scan itself", "last": "the last layer", "patterns": "64 and 128 patterns, natural size", "windows": "stage 398's way: the numbers", "windowsread": "stage 398's way: the reading",
         "windows128": "the same with 128 patterns taken out: the numbers", "windowsread128": "the same with 128 patterns taken out: the reading",
         "ae": "the autoencoder", "x4con": "contrastive, 4 times the contrast", "x4ae": "autoencoder, 4 times the contrast", "x4start": "untrained, 4 times the contrast", "x4patterns": "loudest patterns, 4 times the contrast"}
NETS = {"three": (("con", "start"), ("c3", "code")), "last": (("con", "start"), ("last",)), "ae": (("ae",), tuple(LAYERS)), "x4con": (("con",), tuple(LAYERS)), "x4ae": (("ae",), tuple(LAYERS)), "x4start": (("start",), tuple(LAYERS))}


def part(name, adni, out, few=False):
    """few: 8 people (5 for training) through the steps of the three questions; nothing is read out."""
    volume, own, everyone = people(adni)
    rows, n = (np.r_[:5, N:N + 3], 5) if few else (slice(None), N)
    if name.startswith("windows"):
        return stage398(name, adni, out, volume, own)
    c = "32x4" if name.startswith("x4") else "32"
    r, gaps = Reader(out / "quick" if few else out, volume[rows], own[rows], n, pick_device(), keep=not few), {}
    scans = bank(adni, c, (5, 3) if few else None)
    say("scans read")
    for kind in NETS.get(name, ((), ()))[0]:
        for s in SEEDS:
            path, saved, _, _ = files(adni, kind, c, s)
            got = layers_of(load(path, 0 if kind == "start" else 20000, scans[0].shape[-1], r.device), scans, r.device)
            gaps[f"{c} {kind} s{s}"] = gap = code_gap(got["code"], saved, everyone, rows)
            if not gap <= CODE_TOL:
                stop(f"C3: {kind} {c} s{s} gives its saved code only within {gap:.1e}")
            for k in NETS[name][1]:
                r.add(f"{c} {kind} s{s} {k}", got[k])
            say(f"{c} {kind} s{s} handed over")
    if name in ("three", "scan", "patterns", "x4patterns"):
        vox = voxels(scans, n)
        say(f"voxels that vary: {[x.shape[1] for x in vox]}")
        if name == "scan":
            r.add("32 scan", vox)
        for k in {"three": (512,), "patterns": (128, 64, 512), "x4patterns": (512, 128, 64)}.get(name, ()):
            p = loudest(vox, n, k, r.device)
            if name != "patterns" or k != 512:
                r.add(f"{c} patterns{k}", p)
            if name == "patterns":
                r.add(f"{c} patterns{k} natural", turned(p))
    r.wait(PARTS[name])
    if not few:
        (out / f"parts/gaps_{name}.json").write_text(json.dumps(gaps))
    say("PART DONE")


def stage398(name, adni, out, volume, own):
    more = "128" if name.endswith("128") else ""
    if name.startswith("windowsread"):
        r = Reader(out, volume, own, N, pick_device())
        with np.load(out / f"windows{more}.npz") as z:
            for k in ("loudest2", "pairs2", "pairs4"):
                r.add(f"32 {k}{' 128 out' if more else ''}", turned(list(z[k])))
        r.wait(PARTS[name])
        return say("PART DONE")
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "S409_OUT": more or "64", **{f"{k}_NUM_THREADS": "4" for k in ("OMP", "MKL", "OPENBLAS")}}
    for few in (("5", "3"), ()):   # its own short check on 8 people first
        file = out / f"windows{more}{'_quick' if few else ''}.npz"
        subprocess.run([sys.executable, str(HERE / "windows409.py"), str(adni / "stage355/bank_spots32"), str(file), few[0] if few else str(N), str(min(PROCS, 8)), *few], env=env, check=True)
        if not file.exists():
            stop("the windows were not saved")
    say("PART DONE")


# --- the rules -------------------------------------------------------------------------------------------------------


def r2(y, p):
    return 1 - ((y - p) ** 2).mean(-1) / y.var(-1)


def word(reads):
    """reads: networks x (T1, FLAIR)."""
    t1, flair, enough = reads[:, 0] >= LINE, reads[:, 1] >= LINE, 3 if len(reads) > 1 else 1
    return "HOLDS" if (t1 & flair).sum() >= enough else "IN PART" if flair.sum() >= enough else "NO"


def rule(adni, out):
    volume, own, _ = people(adni)
    y, wrong, arms = own[N:], shuffled(own)[N:], {}
    bad = (out / "parts/checks_failed").read_text().split("\n")[:-1] if (out / "parts/checks_failed").exists() else []   # written by the job script when a part stops at a check
    state = {"codes": {}, "missing": [t for p, t in PARTS.items() if not (out / f"parts/{p}.done").exists()]}
    for f in sorted((out / "parts").glob("gaps_*.json")):
        state["codes"].update(json.loads(f.read_text()))
    for f in sorted((out / "arms").glob("*.npz")):
        name, scan = f.stem.rsplit("_", 1)
        with np.load(f) as z:
            arms.setdefault(name.replace("_", " "), {})[scan] = {k: z[k] for k in z.files}
    if not all(m in arms for m in MAIN) or "32 patterns512" not in arms:
        stop("the main arms are not whole")
    table = {n: {s: {"folds": float(r2(y, a["folds"][N:, 0])), "alone": float(r2(y, a["alone"][:, 0])), "shuffled": [float(r2(wrong, a["folds"][N:, 1])), float(r2(wrong, a["alone"][:, 1]))], "edge": a["edge"].tolist()} for s, a in d.items()} for n, d in arms.items()}
    far = {}
    for c in STRENGTHS:
        for kind in ("con", "ae", "start"):
            for s in SEEDS:
                if f"{c} {kind} s{s} code" in table:
                    _, _, part, row = files(adni, kind, c, s)
                    with np.load(part) as z:
                        far[f"{c} {kind} s{s}"] = max(abs(float(z["r"][row, v, 0]) - table[f"{c} {kind} s{s} code"][x]["folds"]) for v, x in enumerate(VIEWS))
    if not max(far.values()) <= READ_TOL:
        bad.append(f"C3: the codes read {max(far.values()):.1e} away from the saved readings")
    top = max((max(x["shuffled"]), n, s) for n, d in table.items() for s, x in d.items())
    if not top[0] < NOTHING:
        bad.append(f"C4: with shuffled amounts {top[1]} ({top[2]}) reads {top[0]:.3f}")
    result = {"gates": bad, "missing": state["missing"], "people": [N, len(y)], "codes against saved, of a unit's spread": max(state["codes"].values()), "readings of codes against saved": max(far.values()), "shuffled, highest": top, "arms": table}
    for more in ("", "128"):
        if (out / f"parts/windowsread{more}.done").exists():
            with np.load(out / f"windows{more}.npz") as z:
                result.setdefault("windows", {})[f"{more or 64} out"] = json.loads(str(z["notes"]))
    if not bad:
        pred = lambda k: np.stack([[arms[f"32 {k} s{s} c3"][v]["folds"][N:, 0] for v in VIEWS] for s in SEEDS])
        rng, a, b = np.random.default_rng(409), pred("con"), pred("start")
        drawn = []
        for _ in range(DRAWS):
            who, nets = rng.integers(len(y), size=len(y)), rng.integers(len(SEEDS), size=len(SEEDS))
            drawn.append((r2(y[who], a[nets][:, :, who]) - r2(y[who], b[nets][:, :, who])).mean())
        gain = float((r2(y, a) - r2(y, b)).mean())
        low, high = (float(q) for q in np.percentile(drawn, [2.5, 97.5]))
        reads = np.array([[table[f"32 con s{s} c3"][v]["folds"] for v in VIEWS] for s in SEEDS])
        p512 = np.array([[table["32 patterns512"][v]["folds"] for v in VIEWS]])
        result["answers"] = {"main": word(reads), "main reads": reads.tolist(), "learned": "LEARNED" if gain >= .05 and low > 0 else "NOT SHOWN", "gain": [gain, low, high], "without a network": word(p512), "patterns512": p512[0].tolist()}
        if "32 scan" in table:
            result["answers"]["the scan itself"] = [table["32 scan"][v]["folds"] for v in VIEWS]
    (out / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    show(result)


def show(r):
    out = []
    p = out.append
    for x in r["gates"]:
        p(f"CHECK FAILS: {x}")
    p(f"people {r['people']}; codes against saved {r['codes against saved, of a unit' + chr(39) + 's spread']:.1e}; readings of codes against saved {r['readings of codes against saved']:.1e}; shuffled, highest {r['shuffled, highest'][0]:.3f}; missing {r['missing'] or 'nothing'}")
    if "answers" in r:
        a = r["answers"]
        p(f"MAIN, contrastive, real contrast, 3rd convolution: {a['main']}; T1 " + " ".join(f"{x[0]:.2f}" for x in a["main reads"]) + "; FLAIR " + " ".join(f"{x[1]:.2f}" for x in a["main reads"]))
        if "the scan itself" in a:
            t = a["the scan itself"]
            p(f"  the scan itself: T1 {t[0]:.2f}, FLAIR {t[1]:.2f}" + (": 'not from T1' is a limit of such a reader, not only of the network" if t[0] < LINE else ""))
        p(f"LEARNED? {a['learned']}: {a['gain'][0]:+.3f} [{a['gain'][1]:+.3f}, {a['gain'][2]:+.3f}]")
        p(f"WITHOUT A NETWORK, 512 loudest patterns: {a['without a network']}; T1 {a['patterns512'][0]:.2f}, FLAIR {a['patterns512'][1]:.2f}")
        p("arm | five folds: T1, FLAIR, both | training people's fit: T1, FLAIR, both | edge of the grid: ridge low, high, kernel penalty low, high (T1; FLAIR)")
        for n, d in r["arms"].items():
            f = lambda w: ", ".join(f"{d[s][w]:.2f}" for s in ("t1", "flair", "both"))
            p(f"{n} | {f('folds')} | {f('alone')} | " + "; ".join(" ".join(f"{x:.1f}" for x in d[s]["edge"]) for s in VIEWS))
    if "windows" in r:
        p(f"stage 398's way: {json.dumps(r['windows'])}")
    text = "\n".join(out) + "\n"
    Path(ARGS.out, "result.txt").write_text(text)
    print(text + ("RULE STOPS" if r["gates"] else "RULE DONE"), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    q.add_argument("what", choices=("quick", "rule", *PARTS))
    q.add_argument("--adni", type=Path, required=True)
    q.add_argument("--out", type=Path, required=True)
    ARGS = q.parse_args()
    for x in ("arms", "logs", "parts", "quick/arms"):
        (ARGS.out / x).mkdir(parents=True, exist_ok=True)
    if ARGS.what == "rule":
        rule(ARGS.adni, ARGS.out)
    elif ARGS.what == "quick":
        part("three", ARGS.adni, ARGS.out, few=True)
    else:
        part(ARGS.what, ARGS.adni, ARGS.out)
