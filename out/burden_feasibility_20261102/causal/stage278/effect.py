"""Stage 278, part B (rules in causal/stage278/NOTES.md, written before any result). No training, no stored bank.

The image effect of each own part on the main bank's renderer: one factor's latent moves by plus and by minus half
of its own standard deviation just before the renderer draws the anatomy (its children do not move, no random draw
changes), and the two scans are compared.

    python causal/stage278/effect.py OUT.json [--subjects 120] [--workers 6] [--amp NAME=SCALE ...] [--radius R]
                                              [--parts NAME ...] [--t1-value V]

--amp scales a factor's amplitude through the generator's own synthetic_content_amp_scale and --radius sets the
lesion's full radius and --t1-value its T1 value (the main bank: every scale 1, radius 0.1, T1 value 0.4), so stage 279
can size its banks with the same measure.
E: mean over subjects of the summed squared difference of the plus and minus scans. N: the participation ratio of the
squared difference, (sum d^2)^2 / sum d^4, in voxels (median over subjects). Peak: the largest absolute difference.
"""

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
sys.path[:0] = [str(D), str(D.parents[1])]  # bank.py; the repository root, for training.*

FACTORS = {"brain": 0, "ventricle": 1, "burden": 2, "thickness": 5, "temporal": 6, "lr": 7, "sulcal": 8}
ROOTS = ("brain", "lr")
OWN_SD = {name: (1.0 if name in ROOTS else 0.4) for name in FACTORS}  # sample_content_from_scm: noise_scale 0.4
VIEWS = ("T1", "FLAIR")


def amp_scale(amps):
    scale = [1.0] * 9
    for name, value in amps.items():
        scale[FACTORS[name]] = float(value)
    return scale


def dataset(split, n, amps, radius, t1_value=0.4):
    """The main bank's renderer for one split, built as bank.chunk builds it, with a hook that moves one latent."""
    import bank as B
    import training.main_conv_synthetic as T

    def make(which, size):
        args = B.run_args(t1_value, radius, None, False, True)
        if any(v != 1.0 for v in amps.values()):
            args.synthetic_content_amp_scale = amp_scale(amps)
        ds = T.make_dataset(args, which, size)
        ds._inner.scm = B.causal_scm(args.seed)
        B.set_field(ds._inner.renderer, "off")
        B.set_gain(ds._inner.renderer, "on")
        B.set_position(ds._inner.renderer, "fixed")
        return ds

    train = make("train", 2000)
    train[0]
    ds = train if split == "train" else make(split, n)
    ds[0]
    ds._fixed_mean, ds._fixed_scale = train._fixed_mean, train._fixed_scale
    move = {"dim": None, "delta": 0.0}
    real = ds._inner.renderer.render_structure

    def structure(z_content, *a, **k):
        if move["dim"] is not None:
            z_content = z_content.clone()
            z_content[move["dim"]] = z_content[move["dim"]] + move["delta"]
        return real(z_content, *a, **k)

    ds._inner.renderer.render_structure = structure
    return ds, move


def scans(ds, i):
    item = ds[i]
    latents = np.asarray(item["gt_latents"]["z_content"], dtype=np.float64)[:9]
    return [item["image"][v][0].numpy().astype(np.float64) for v in (0, 1)], latents


def chunk(job):
    import torch

    start, stop, amps, radius, zero_check, parts, t1_value = job
    torch.set_num_threads(1)
    rows = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds, move = dataset("test", 1000, amps, radius, t1_value)
        for i in range(start, stop):
            move["dim"] = None
            _, base = scans(ds, i)
            accepted = ds._inner._accepted_attempt[i]  # the dataset remembers which candidate draw it accepted
            row = {"subject": i}
            if zero_check and i == start:
                move["dim"], move["delta"] = FACTORS["burden"], 0.0
                a, _ = scans(ds, i)
                b, _ = scans(ds, i)
                row["zero"] = float(max(np.abs(x - y).max() for x, y in zip(a, b)))
            for name in parts:
                dim = FACTORS[name]
                pair = []
                for sign in (+1.0, -1.0):
                    move["dim"], move["delta"] = dim, sign * OWN_SD[name] / 2
                    ds._inner._accepted_attempt[i] = accepted  # a redraw under one move must not carry to the next
                    images, latents = scans(ds, i)
                    pair.append(images if np.array_equal(latents, base) else None)  # None: the generator redrew it
                if pair[0] is None or pair[1] is None:
                    row[name] = None
                    continue
                cells = {}
                for v, view in enumerate(VIEWS):
                    d2 = (pair[0][v] - pair[1][v]) ** 2
                    total = float(d2.sum())
                    cells[view] = {"E": total, "N": float(total**2 / (d2**2).sum()) if total > 0 else 0.0,
                                   "peak": float(np.sqrt(d2.max()))}
                row[name] = cells
            ds._inner._accepted_attempt[i] = accepted
            rows.append(row)
    return rows


def measure(subjects, workers, amps, radius, parts=tuple(FACTORS), t1_value=0.4):
    step = max(1, subjects // (workers * 2))
    jobs = [(s, min(s + step, subjects), amps, radius, True, tuple(parts), t1_value)
            for s in range(0, subjects, step)]
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for part in pool.map(chunk, jobs):
            rows += part
            print(f"done {len(rows)} of {subjects}", flush=True)
    zero = max(r["zero"] for r in rows if "zero" in r)
    summary = {}
    for name in parts:
        kept = [r[name] for r in rows if r[name] is not None]
        cell = {"kept": len(kept), "redrawn": len(rows) - len(kept)}
        for view in VIEWS:
            cell[view] = {"E": float(np.mean([k[view]["E"] for k in kept])),
                          "N": float(np.median([k[view]["N"] for k in kept])),
                          "peak": float(np.median([k[view]["peak"] for k in kept]))}
        cell["E"] = min(cell[v]["E"] for v in VIEWS)
        cell["N"] = min(cell[v]["N"] for v in VIEWS)
        summary[name] = cell
    return {"settings": {"amps": amps, "radius": radius, "t1_value": t1_value, "subjects": subjects,
                         "own_sd": OWN_SD},
            "zero_move_largest_difference": zero, "parts": summary}


def show(report):
    parts = report["parts"]
    lines = [f"settings: {json.dumps(report['settings']['amps'])} radius {report['settings']['radius']} "
             f"T1 value {report['settings'].get('t1_value', 0.4)}; "
             f"{report['settings']['subjects']} test subjects",
             f"G2: a move of zero changes the scan by at most {report['zero_move_largest_difference']:.1e}; "
             f"fewest subjects kept {min(p['kept'] for p in parts.values())}",
             "part        E T1      E FLAIR   E (smaller)   N T1    N FLAIR   peak T1 / FLAIR   kept"]
    for name in sorted(parts, key=lambda n: parts[n]["E"]):
        p = parts[name]
        lines.append(f"{name:10s} {p['T1']['E']:9.2f} {p['FLAIR']['E']:9.2f} {p['E']:11.2f} {p['T1']['N']:8.0f} "
                     f"{p['FLAIR']['N']:8.0f}     {p['T1']['peak']:.2f} / {p['FLAIR']['peak']:.2f}      {p['kept']}")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--subjects", type=int, default=120)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--amp", nargs="*", default=[], metavar="NAME=SCALE")
    p.add_argument("--radius", type=float, default=None)
    p.add_argument("--parts", nargs="+", default=list(FACTORS), choices=list(FACTORS))
    p.add_argument("--t1-value", type=float, default=0.4, choices=(0.0, 0.4))
    a = p.parse_args()
    amps = {name: 1.0 for name in FACTORS}
    for pair in a.amp:
        name, value = pair.split("=")
        if name not in FACTORS:
            p.error(f"unknown factor {name}")
        amps[name] = float(value)
    report = measure(a.subjects, a.workers, amps, a.radius, a.parts, a.t1_value)
    a.out.write_text(json.dumps(report, indent=1) + "\n")
    text = show(report)
    a.out.with_suffix(".txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
