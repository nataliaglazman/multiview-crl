"""Stage 321, step 1 (rules: NOTES.md): a second visit for each of the main simulated bank's 2,000 training people.

Two factors change, lr and sulcal width; the other five stay exactly the same. What changes is the factor's own part (all
of lr; for sulcal width, what temporal does not explain): second = r x first + sqrt(1 - r^2) x a new draw, at r = .9, .6,
.3 and 0. A person's new draw, scanner contrast and noise are the same at all four sizes.

  python visit321.py render [--workers 4] [--people N] [--out DIR]   the scans, one folder per size; also renders every
                                                                     first visit again and compares it with the bank
  python residual_bank.py DIR/SIZE t1_04 flair --frozen-from MAIN    the second input channel, nothing refitted
  python visit321.py check [--out DIR]                               gate 1 -> DIR/scans.txt and DIR/READY321.json

Run from the repo root with PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:. The rendering
is stage 162's (causal/stage162/longitudinal.py), for the training people and with these changes.
"""

import argparse
import hashlib
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(D), str(HERE.parent / "stage162")]
from longitudinal import MAIN, T1KEY, mechanism, seeds_collide, within_f16  # noqa: E402

OUT = "/data/natalia/synthetic_banks/stage321"
SIZES = {"r90": 0.9, "r60": 0.6, "r30": 0.3, "r00": 0.0}  # correlation between visits
LR, SULCAL = 7, 8  # columns of z_content; no factor has either as a cause
CHANGED = {"lr": LR, "sulcal": SULCAL}
UNCHANGED = [0, 1, 2, 3, 4, 5, 6]  # the five lasting factors, and two columns the bank does not use
SEED = 321
NOISE_BASE = 2**41  # stage 162's second visits start at 2**40
TRIES = 20
REDRAWN_MAX, OFF_TARGET, READ_LOSS = 0.05, 0.05, 0.10  # gate 1; READ_LOSS: the scans show the new value
FILES = [f"train_{k}.npy" for k in (T1KEY, "flair", f"{T1KEY}_res", "flair_res", "zc", "vox")]


def new_parts(person, attempt):
    """A person's new draw of lr's and sulcal width's own parts, in units of the spread between people."""
    return np.random.default_rng([SEED, person, 0, attempt]).standard_normal(2)


def new_styles(person, width):
    return np.random.default_rng([SEED, person, 1]).standard_normal((2, width))


def split_parts(z, column, scm, scale, nonlinearity):
    """(what the causes give, the unit of the own part, the own part) of one factor, for latents (..., 9)."""
    z = np.asarray(z, dtype=np.float64)
    parents = scm["parents"][column]
    if not parents:
        return np.zeros(z.shape[:-1]), 1.0, z[..., column]
    caused = mechanism(z[..., parents] @ np.asarray(scm["weights"][column], dtype=np.float64), nonlinearity)
    return caused, scale, (z[..., column] - caused) / scale


def second_visit(z, new, r, settings):
    """The second visit's latents: the two changed factors' own parts mixed with the new draw, all else as it was."""
    out = np.array(z, dtype=np.float64)
    for column, draw in zip(CHANGED.values(), new):
        caused, unit, own = split_parts(z, column, *settings)
        out[column] = caused + unit * (r * own + np.sqrt(1 - r * r) * draw)
    return out


def renderer():
    """The main bank's training split as bank.py renders it, and the settings of its causal model."""
    import bank as B
    import own_variation
    import torch
    import training.main_conv_synthetic as T

    torch.set_num_threads(1)
    args = B.run_args(0.4, causal=True)
    ds = T.make_dataset(args, "train", len(np.load(f"{MAIN}/train_zc.npy", mmap_mode="r")))
    ds._inner.scm = B.causal_scm(args.seed)
    B.set_field(ds._inner.renderer, "off")
    B.set_gain(ds._inner.renderer, "on")
    B.set_position(ds._inner.renderer, "fixed")
    ds[0]  # sets the population mean and scale that every scan is divided by
    settings = own_variation.scm_settings()
    if any(c in settings[0]["parents"][d] for c in CHANGED.values() for d in range(9)):
        raise SystemExit("a changed factor causes another one: the lasting factors would not last")
    return ds, settings


STATE = {}


def start_worker():
    warnings.simplefilter("ignore")
    ds, STATE["settings"] = renderer()
    STATE["ds"], real = ds, ds._inner.renderer.render_structure

    def structure(*a, **k):
        tissue, STATE["lesion"] = real(*a, **k)
        return tissue, STATE["lesion"]

    ds._inner.renderer.render_structure = structure


def draw(z, d, styles, seed, noise):
    """One visit's normalised T1 and FLAIR (float16), its lesion's volume and its lesion's centre in voxels."""
    import torch

    ds, kind = STATE["ds"], d["z_style_v1"].dtype
    x1, x2, m = ds._inner.render_pseudo_mri(
        torch.as_tensor(z, dtype=d["z_content"].dtype), d["z_deformation"], d["z_fissure"],
        *(torch.as_tensor(s, dtype=kind) for s in styles), seed, z_lesion=d["z_lesion"], noise_seed=noise)
    x1, x2 = ds.normalize_views(x1, x2, m, m.clone())
    lesion = STATE["lesion"].double().numpy()
    volume = lesion.sum()
    centre = [float((np.arange(n) * lesion.sum(tuple(a for a in range(3) if a != k))).sum() / max(volume, 1e-12))
              for k, n in enumerate(lesion.shape)]
    return x1[0].numpy().astype(np.float16), x2[0].numpy().astype(np.float16), volume, centre


def render_chunk(job):
    from eval.synthetic.synthetic_dataset import LesionPlacementError

    out, start, stop = job
    inner, settings = STATE["ds"]._inner, STATE["settings"]
    stored = {k: np.load(f"{MAIN}/train_{k}.npy", mmap_mode="r") for k in (T1KEY, "flair", "zc")}
    arrays = {(s, k): np.load(f"{out}/{s}/train_{k}.npy", mmap_mode="r+")
              for s in SIZES for k in (T1KEY, "flair", "zc", "vox")}
    notes = {k: np.load(f"{out}/{k}.npy", mmap_mode="r+") for k in ("replay", "attempts", "seeds", "centres")}
    for i in range(start, stop):
        seed = inner.sample_seed_for(i)
        d = inner._draw_pseudo_mri(seed)
        z = d["z_content"].numpy()
        t1, flair, _, notes["centres"][i, 0] = draw(z, d, (d["z_style_v1"], d["z_style_v2"]), seed, None)
        notes["seeds"][i] = seed
        notes["replay"][i] = (within_f16(t1, stored[T1KEY][i]) and within_f16(flair, stored["flair"][i])
                              and np.array_equal(z[:9].astype(np.float32), stored["zc"][i]))
        styles = new_styles(i, len(d["z_style_v1"]))
        for attempt in range(TRIES):
            new = new_parts(i, attempt)
            try:  # every size with the same new draw, so a draw that fails at one size is redrawn at all
                made = [(second_visit(z, new, r, settings), s) for s, r in SIZES.items()]
                made = [(s, z2, draw(z2, d, styles, seed, NOISE_BASE + i)) for z2, s in made]
                break
            except LesionPlacementError:
                continue
        else:
            raise SystemExit(f"person {i}: the lesion had no room in {TRIES} new draws")
        notes["attempts"][i] = attempt
        for j, (s, z2, (t1, flair, volume, centre)) in enumerate(made):
            arrays[s, T1KEY][i], arrays[s, "flair"][i] = t1, flair
            arrays[s, "zc"][i], arrays[s, "vox"][i] = z2[:9].astype(np.float32), volume
            notes["centres"][i, j + 1] = centre
    for a in (*arrays.values(), *notes.values()):
        a.flush()
    return start, stop


def render(out, workers, people=None):
    n = len(np.load(f"{MAIN}/train_zc.npy", mmap_mode="r"))
    n = n if people is None else min(n, people)
    shape = (n, *np.load(f"{MAIN}/train_flair.npy", mmap_mode="r").shape[1:])

    def new(path, shape, dtype):
        np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape).flush()

    for s in SIZES:
        Path(out, s).mkdir(parents=True, exist_ok=True)
        for k, at, dtype in ((T1KEY, shape, np.float16), ("flair", shape, np.float16), ("zc", (n, 9), np.float32),
                             ("vox", (n,), np.float32)):
            new(f"{out}/{s}/train_{k}.npy", at, dtype)
    for k, at, dtype in (("replay", (n,), bool), ("attempts", (n,), np.int64), ("seeds", (n,), np.int64),
                         ("centres", (n, 1 + len(SIZES), 3), np.float32)):
        new(f"{out}/{k}.npy", at, dtype)
    step = max(1, min(25, n // workers))
    jobs = [(str(out), a, min(a + step, n)) for a in range(0, n, step)]
    with ProcessPoolExecutor(workers, initializer=start_worker) as pool:
        for start, stop in pool.map(render_chunk, jobs):
            if stop % 200 < step or stop == n:
                print("rendered up to person", stop, flush=True)
    print("RENDER DONE", n, flush=True)


# --- gate 1 ----------------------------------------------------------------------------------------------------------


def coarse(scans, edge=4):
    """Scans averaged over 4 x 4 x 4 voxels, (people, features)."""
    m = scans.shape[1] // edge
    blocks = np.asarray(scans, np.float32).reshape(-1, m, edge, m, edge, m, edge)
    return blocks.mean((2, 4, 6)).reshape(-1, m**3)


def read_file(path, people=50):
    """(name, shape, all finite, sha256, coarse scans or None) of one .npy file, read once from start to end: the scans sit
    on a spinning disk, where a second pass or a second reader costs minutes."""
    digest, finite, rows = hashlib.sha256(), True, []
    scan = path.endswith((f"_{T1KEY}.npy", "_flair.npy"))
    with open(path, "rb") as f:
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f) if np.lib.format.read_magic(f) == (1, 0) else (None,) * 3
        if shape is None or fortran:
            raise SystemExit(f"{path} is not a plain array file")
        start = f.tell()
        f.seek(0)
        digest.update(f.read(start))
        size = people * dtype.itemsize * int(np.prod(shape[1:], dtype=np.int64))
        while block := f.read(size):
            digest.update(block)
            part = np.frombuffer(block, dtype).reshape(-1, *shape[1:])
            finite &= bool(np.isfinite(part).all())
            if scan:
                rows.append(coarse(part))
    return path, tuple(shape), finite, digest.hexdigest(), np.concatenate(rows) if scan else None


def linear_read(x, y, x_new, y_new, penalty=1e-2):
    """R2 on new people of a ridge line fitted from scans x to values y (each column of y)."""
    mean, sd = x.mean(0), x.std(0) + 1e-3
    a, b = (x - mean) / sd, (x_new - mean) / sd
    k = a @ a.T
    weights = np.linalg.solve(k + penalty * np.trace(k) / len(k) * np.eye(len(k)), y - y.mean(0))
    guess = b @ (a.T @ weights) + y.mean(0)
    return 1 - ((y_new - guess) ** 2).sum(0) / ((y_new - y_new.mean(0)) ** 2).sum(0)


def check(out):
    """Gate 1 of NOTES.md; READY321.json is written only if every line passes."""
    import own_variation

    settings, out = own_variation.scm_settings(), Path(out)
    ready = out / "READY321.json"
    ready.unlink(missing_ok=True)
    lines, failed = [], []

    def gate(ok, text):
        lines.append(("pass  " if ok else "FAIL  ") + text)
        if not ok:
            failed.append(text)

    first = np.load(f"{MAIN}/train_zc.npy")
    notes = {k: np.load(out / f"{k}.npy") for k in ("replay", "attempts", "seeds", "centres")}
    n = len(notes["replay"])
    gate(n == len(first), f"{n} people have a second visit ({len(first)} training people)")
    first = first[:n]
    gate(notes["replay"].all(), f"first visits rendered again match the bank: {int(notes['replay'].sum())} of {n}")
    redrawn = float((notes["attempts"] > 0).mean())
    gate(redrawn <= REDRAWN_MAX, f"needed another new draw because the lesion had no room: {redrawn:.1%} of people")
    gate(not seeds_collide([NOISE_BASE + i for i in range(n)], notes["seeds"]), "no noise is used twice")
    paths = [str(out / s / f) for s in SIZES for f in FILES]
    missing = [p for p in paths if not Path(p).exists()]
    gate(not missing, f"all {len(paths)} files are there" + (f"; missing: {missing}" if missing else ""))
    if missing:
        return report(out, lines, failed)
    main_scans = [f"{MAIN}/train_{k}.npy" for k in (T1KEY, "flair")]
    seen = {r[0]: r[1:] for r in map(read_file, paths)}
    base = np.concatenate([read_file(p)[4] for p in main_scans], 1)[:n]
    edge = np.load(main_scans[0], mmap_mode="r").shape[1:]
    want = {f: (n, 9) if f == "train_zc.npy" else (n,) if f == "train_vox.npy" else (n, *edge) for f in FILES}
    gate(all(seen[p][0] == want[Path(p).name] and seen[p][1] for p in paths), "every file has its shape and is finite")
    own1 = np.stack([split_parts(first, c, *settings)[2] for c in CHANGED.values()], 1)
    cut = 3 * n // 4  # the line is fitted on three quarters of the people's first visits and read on the others
    at_first = linear_read(base[:cut], own1[:cut], base[cut:], own1[cut:])
    lines.append("      a linear read of the scans gives the first visit's values at R2 "
                 + ", ".join(f"{k} {v:.2f}" for k, v in zip(CHANGED, at_first)))
    centres, volume = notes["centres"], np.load(f"{MAIN}/train_vox.npy")[:n]
    for j, (s, r) in enumerate(SIZES.items()):
        zc, vox = np.load(out / s / "train_zc.npy"), np.load(out / s / "train_vox.npy")
        gate(np.array_equal(zc[:, UNCHANGED], first[:, UNCHANGED]), f"{s}: the lasting factors are the same at both visits")
        own2 = np.stack([split_parts(zc, c, *settings)[2] for c in CHANGED.values()], 1)
        got = [float(np.corrcoef(own1[:, k], own2[:, k])[0, 1]) for k in range(2)]
        gate(all(abs(g - r) <= OFF_TARGET for g in got), f"{s}: correlation between visits, wanted {r:g}: "
             + ", ".join(f"{k} {g:.3f}" for k, g in zip(CHANGED, got)))
        scans = np.concatenate([seen[str(out / s / f"train_{k}.npy")][3] for k in (T1KEY, "flair")], 1)
        read = linear_read(base[:cut], own1[:cut], scans[cut:], own2[cut:])
        gate(np.all(read >= at_first - READ_LOSS), f"{s}: the same line reads the second visit's values from its scans at R2 "
             + ", ".join(f"{k} {v:.2f}" for k, v in zip(CHANGED, read)))
        change = np.sqrt(((own2 - own1) ** 2).mean(0))
        moved = np.linalg.norm(centres[:, j + 1] - centres[:, 0], axis=1)
        moved = moved[volume > 1]  # a lesion smaller than a voxel has no place to speak of
        lines.append(f"      {s}: typical change {change[0]:.2f}, {change[1]:.2f}; second values' SD {own2[:, 0].std():.2f}, "
                     f"{own2[:, 1].std():.2f}; lesion volume differs by at most {np.abs(vox - volume).max():.2f} voxels; its "
                     f"place moves in {(moved > 0.5).mean():.0%} of people (by {moved.max():.1f} voxels at most)")
    return report(out, lines, failed, {str(Path(p).relative_to(out)): seen[p][2] for p in paths})


def report(out, lines, failed, sums=None):
    lines.append("GATE 1 " + ("FAILS: " + "; ".join(failed) if failed else "passes"))
    (out / "scans.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    if not failed:
        (out / "READY321.json").write_text(json.dumps({"sizes": SIZES, "sha256": sums}, indent=1))
    return bool(failed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("render", "check"))
    p.add_argument("--out", default=OUT)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--people", type=int, default=None, help="only the first N people (tests)")
    a = p.parse_args()
    if a.what == "render":
        return render(a.out, a.workers, a.people)
    return check(a.out)


if __name__ == "__main__":
    sys.exit(main())
