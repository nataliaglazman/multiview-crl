"""Stage 250's bank: the main synthetic bank with more training subjects (rules in NOTES.md).

    python grow_bank.py REFERENCE OUT --train N [--workers W] [--chunk 500]

REFERENCE is a bank written by `bank.py --t1-values 0.4 --causal --field off --lesion-position fixed` and
`residual_bank.py REFERENCE t1_04 flair`. It is only ever read. OUT gets
  - REFERENCE's validation and test arrays, PCA bases and causal graph, as links, so both banks are tested on the same
    files;
  - N training subjects: REFERENCE's own, copied, then the generator's next subject numbers, rendered by bank.chunk;
  - the new subjects' residual channel with REFERENCE's mask, mean image, components and scale (nothing is refitted).
Gates G1 (before rendering) and G2-G4 (after) are NOTES.md's. READY.json is written last and only if all four pass; the
training jobs refuse a bank without it. A restarted job picks up where it stopped (OUT/parts/ holds one marker per
finished piece). The exit code is 0 when the bank is ready or a gate failed, and the last line says which.
"""

import argparse
import hashlib
import json
import os
import shutil
import socket
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np

import bank as B
import residual as R
import residual_bank as RB

KEYS = ("t1_04", "flair")
PLAIN = (*KEYS, "zc", "vox", "cells")
T1_VALUES = [0.4]
COMPONENTS = 16
# the gates' bounds, fixed in NOTES.md before this file existed
FACTOR_TOL, VOLUME_TOL, IMAGE_R, IMAGE_TOL = 1e-4, 1e-3, 0.9999, 0.005
MEAN_SE, SD_TOL, RESIDUAL_TOL = 4.0, 0.10, 0.002


def say(*words):
    print(datetime.now().strftime("%F %T"), *words, flush=True)


def options(train, val, test):
    """The main bank's settings (run_pc.sh, stage 47), as bank.main passes them to bank.chunk."""
    return {
        "sizes": {"train": train, "val": val, "test": test},
        "t1_values": T1_VALUES,
        "radius": None,
        "sigma": None,
        "nuisance": False,
        "causal": True,
        "field": "off",
        "gain": "on",
        "position": "fixed",
    }


def sizes_of(root):
    return {split: len(np.load(f"{root}/{split}_vox.npy", mmap_mode="r")) for split in B.SPLITS}


def link_held_out(reference, out):
    """Validation, test, bases and graph as relative links, so the two folders can move together."""
    for path in sorted(Path(reference).resolve().iterdir()):
        if path.name.startswith(("val_", "test_", "basis_")) or path.name == "causal_adj.npy":
            target = Path(out) / path.name
            if not os.path.lexists(target):
                target.symlink_to(os.path.relpath(path, Path(out).resolve()))


def frozen_residual(reference):
    """residual_bank.py's mask, and each view's mean image, components and scale, all from REFERENCE's training scans."""
    sample = np.asarray(np.load(f"{reference}/train_flair.npy", mmap_mode="r")[:200], dtype=np.float32)
    mask = (sample != 0).mean(0) >= 0.5
    parts = {}
    for key in KEYS:
        data = np.load(f"{reference}/basis_{key}.npz")
        mean, basis = data["mean"], data["basis"][:, :COMPONENTS]
        images = np.load(f"{reference}/train_{key}.npy", mmap_mode="r")
        rows = [RB.remove_anatomy(images[i], mask, mean, basis) for i in range(min(200, len(images)))]
        parts[key] = (mean, basis, float(np.std(rows)))
    return mask, parts


def residual_volume(image, mask, part):
    """residual_bank.job's volume for one image."""
    mean, basis, scale = part
    volume = np.zeros(mask.shape, dtype=np.float32)
    volume[mask] = RB.remove_anatomy(image, mask, mean, basis) / scale
    return volume.astype(np.float16)


def grow(task):
    """Render training subjects start..stop of OUT and write their residuals."""
    root, start, stop, opts, mask, parts = task
    began = time.time()
    B.chunk((root, "train", start, stop, opts))
    for key in KEYS:
        images = np.load(f"{root}/train_{key}.npy", mmap_mode="r")
        out = np.load(f"{root}/train_{key}_res.npy", mmap_mode="r+")
        for i in range(start, stop):
            out[i] = residual_volume(images[i], mask, parts[key])
        out.flush()
    Path(f"{root}/parts/{start}_{stop}").touch()
    return start, stop, time.time() - began


# --- gates -----------------------------------------------------------------------------------------------------------


def compare_subject(reference, again, split, i):
    """One stored subject against its new rendering: the gate's four measures and whether they pass."""
    old = {k: np.load(f"{reference}/{split}_{k}.npy", mmap_mode="r")[i] for k in PLAIN}
    new = {k: np.load(f"{again}/{split}_{k}.npy", mmap_mode="r")[i] for k in PLAIN}
    row = {
        "factors": float(np.abs(old["zc"] - new["zc"]).max()),
        "volume": float(abs(old["vox"] - new["vox"]) / max(float(old["vox"]), 1e-6)),
    }
    for key in KEYS:
        a, b = (x[key].astype(np.float64) for x in (old, new))
        brain = (a != 0) | (b != 0)
        a, b = a[brain], b[brain]
        row[f"{key}_r"] = float(np.corrcoef(a, b)[0, 1])
        row[f"{key}_difference"] = float(np.abs(a - b).mean() / a.std())
    row["passes"] = bool(
        row["factors"] <= FACTOR_TOL
        and row["volume"] <= VOLUME_TOL
        and all(row[f"{k}_r"] >= IMAGE_R and row[f"{k}_difference"] <= IMAGE_TOL for k in KEYS)
    )
    return row


def stored_subjects(sizes):
    n = sizes["train"]
    return [("train", i) for i in sorted({0, 1, min(64, n - 1), n // 2 - 1, n - 1})] + [
        (split, i) for split in ("val", "test") for i in sorted({0, sizes[split] - 1})
    ]


def gate_generator(reference, out, opts, pool):
    """G1: stored subjects rendered again in a folder of their own, with the new bank's settings."""
    again = Path(out) / "again"
    if again.exists():
        shutil.rmtree(again)
    again.mkdir()
    chosen = stored_subjects(sizes_of(reference))
    for split in B.SPLITS:
        B.arrays(str(again), split, opts["sizes"][split], T1_VALUES, "w+")  # sparse: only the chosen rows are written
    list(pool.map(B.chunk, [(str(again), split, i, i + 1, opts) for split, i in chosen]))
    rows = {f"{split} {i + 1}": compare_subject(reference, again, split, i) for split, i in chosen}
    shutil.rmtree(again)
    return {"subjects": rows, "passes": all(r["passes"] for r in rows.values())}


def gate_new(factors):
    """G2: no two subjects share their factors. ``factors`` is every split's, stacked."""
    distinct = len(np.unique(np.round(np.asarray(factors, dtype=np.float64), 5), axis=0))
    return {"subjects": len(factors), "distinct": distinct, "passes": distinct == len(factors)}


def gate_population(old, new, names):
    """G3: each column's mean within MEAN_SE standard errors and its SD within SD_TOL of the first subjects'. The SD
    bound widens to MEAN_SE standard errors when that is larger, which at 2,000 and 18,000 subjects it is not."""
    old, new = np.asarray(old, dtype=np.float64), np.asarray(new, dtype=np.float64)
    rows = {}
    for j, name in enumerate(names):
        a, b = old[:, j], new[:, j]
        se = float(np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
        bound = max(SD_TOL, MEAN_SE * float(np.sqrt(0.5 / len(a) + 0.5 / len(b))))
        shift, ratio = float((b.mean() - a.mean()) / se), float(b.std(ddof=1) / a.std(ddof=1))
        rows[name] = {"shift_in_se": shift, "sd_ratio": ratio, "sd_bound": bound}
        rows[name]["passes"] = bool(abs(shift) <= MEAN_SE and abs(ratio - 1) <= bound)
    return {"columns": rows, "passes": all(r["passes"] for r in rows.values())}


def gate_residual(reference, out, n_old, n_train, mask, parts):
    """G4: stored residuals recomputed, and the new subjects' residual SD beside the stored one's."""
    rows = {}
    for key in KEYS:
        images = np.load(f"{reference}/train_{key}.npy", mmap_mode="r")
        stored = np.load(f"{reference}/train_{key}_res.npy", mmap_mode="r")
        grown = np.load(f"{out}/train_{key}_res.npy", mmap_mode="r")
        some = np.unique(np.linspace(0, n_old - 1, 20).astype(int))
        gap = float(
            np.mean(
                [
                    np.abs(
                        residual_volume(images[i], mask, parts[key])[mask].astype(np.float64)
                        - stored[i][mask].astype(np.float64)
                    ).mean()
                    for i in some
                ]
            )
        )
        sd = [
            float(np.std([np.asarray(x[i], dtype=np.float64)[mask] for i in np.unique(np.linspace(a, b - 1, 200).astype(int))]))
            for x, a, b in ((stored, 0, n_old), (grown, n_old, n_train))
        ]
        rows[key] = {"difference": gap, "sd_stored": sd[0], "sd_new": sd[1]}
        rows[key]["passes"] = bool(gap <= RESIDUAL_TOL and abs(sd[1] / sd[0] - 1) <= SD_TOL)
    return {"views": rows, "passes": all(r["passes"] for r in rows.values())}


# --- the build -------------------------------------------------------------------------------------------------------


def stop(out, gates, name):
    (Path(out) / "FAILED.json").write_text(json.dumps(gates, indent=1) + "\n")
    say(f"BANK STOPPED: gate {name} failed, see {out}/FAILED.json")


def build(reference, out, n_train, workers, chunk):
    reference, out = Path(reference), Path(out)
    if out.resolve() == reference.resolve():
        raise SystemExit("OUT must be another folder than REFERENCE")
    sizes = sizes_of(reference)
    n_old = sizes["train"]
    if n_train <= n_old:
        raise SystemExit(f"--train must be more than the reference's {n_old}")
    if (out / "READY.json").exists():
        say("BANK READY (already built)")
        return True
    parts_dir = out / "parts"
    if out.exists() and not parts_dir.is_dir():
        raise SystemExit(f"{out} exists and is not a bank this script started")
    parts_dir.mkdir(parents=True, exist_ok=True)
    opts = options(n_train, sizes["val"], sizes["test"])
    gates_path = out / "gates.json"
    gates = json.loads(gates_path.read_text()) if gates_path.exists() else {}
    link_held_out(reference, out)
    say(f"growing {reference} ({n_old} training subjects) to {n_train} in {out}; {workers} workers")
    with ProcessPoolExecutor(workers) as pool:
        if not gates.get("G1", {}).get("passes"):
            gates["G1"] = gate_generator(reference, out, opts, pool)
            gates_path.write_text(json.dumps(gates, indent=1) + "\n")
            for name, r in gates["G1"]["subjects"].items():
                say("G1", name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
            if not gates["G1"]["passes"]:
                stop(out, gates, "G1 (the generator no longer gives the main bank)")
                return False
        mask, parts = frozen_residual(reference)
        if not (parts_dir / "created").exists():
            B.arrays(str(out), "train", n_train, T1_VALUES, "w+")
            for key in KEYS:
                np.lib.format.open_memmap(
                    f"{out}/train_{key}_res.npy", mode="w+", dtype=np.float16, shape=(n_train, *mask.shape)
                ).flush()
            (parts_dir / "created").touch()
        if not (parts_dir / "copied").exists():
            for name in (*PLAIN, *(f"{k}_res" for k in KEYS)):
                old = np.load(f"{reference}/train_{name}.npy", mmap_mode="r")
                new = np.load(f"{out}/train_{name}.npy", mmap_mode="r+")
                for s in range(0, n_old, 100):
                    new[s : min(s + 100, n_old)] = old[s : min(s + 100, n_old)]
                new.flush()
            (parts_dir / "copied").touch()
            say(f"copied the reference's {n_old} training subjects")
        tasks = [(str(out), s, min(s + chunk, n_train), opts, mask, parts) for s in range(n_old, n_train, chunk)]
        tasks = [t for t in tasks if not (parts_dir / f"{t[1]}_{t[2]}").exists()]
        for a, b, seconds in pool.map(grow, tasks):
            say(f"rendered subjects {a + 1}-{b} in {seconds:.0f} s")
    new = {k: np.array(np.load(f"{out}/train_{k}.npy", mmap_mode="r")) for k in ("zc", "vox")}
    held = [np.array(np.load(f"{out}/{s}_zc.npy")) for s in ("val", "test")]
    factors = list(B.CAUSAL_FACTORS)
    table = np.column_stack([new["zc"][:, factors], new["vox"]])
    gates["G2"] = gate_new(np.concatenate([new["zc"], *held])[:, factors])
    gates["G3"] = gate_population(table[:n_old], table[n_old:], [*B.CAUSAL_FACTORS.values(), "lesion volume"])
    gates["G4"] = gate_residual(reference, out, n_old, n_train, mask, parts)
    gates_path.write_text(json.dumps(gates, indent=1) + "\n")
    for name in ("G2", "G3", "G4"):
        say(name, json.dumps(gates[name]))
    failed = [g for g in ("G1", "G2", "G3", "G4") if not gates[g]["passes"]]
    if failed:
        stop(out, gates, ", ".join(failed))
        return False
    code = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (B, RB, R)}
    ready = {
        "train": n_train,
        "copied_from": str(reference),
        "copied": n_old,
        "options": opts,
        "residual_scale": {k: parts[k][2] for k in KEYS},
        "code_sha256": code,
        "host": socket.gethostname(),
        "finished": datetime.now().strftime("%F %T"),
    }
    (out / "READY.json").write_text(json.dumps(ready, indent=1) + "\n")
    say("BANK READY")
    return True


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("out")
    p.add_argument("--train", type=int, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk", type=int, default=500)
    a = p.parse_args(argv)
    build(a.reference, a.out, a.train, a.workers, a.chunk)


if __name__ == "__main__":
    main()
