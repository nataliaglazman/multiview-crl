"""Stage 257's network job (rules in causal/stage257/NOTES.md): stage 252's five networks run again by its own code, and
each box's components saved for the reading job (score257.py nets), because stage 252 never saved its features.

Per network and level, every bank subject's 1 mm T1 goes through the frozen network in stage 252's window
(score252.extract); per box the features are reduced to the training subjects' top 64 components
(score252.components), side by side and also averaged over the box. One file per network, level and kind: (boxes, people
in the bank's order, components), float32.
Gates, each stops the job: G4, stage 252's own (weights by checksum, a fixed made-up volume's features); stage 252's bank
checks (same subjects, aligned grids); every number finite.

    python nets257.py OUT_DIR --bank BANK96 --bank1 BANK192 --parcels PARCELS212.NPZ --nets DIR --cached252 JSON [--jobs 8]

OUT_DIR gets the component files (per person: they stay on the cluster) and components257.json (no ID and nothing per
person: sizes, checksums, the subject order as one digest).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import score252 as S52
from score257 import ids_digest, sha256

STAGE = 257


def reduced(train, rows):
    f, kept = S52.components(train, rows)
    return f.astype(np.float32), kept


def main(argv=None):
    import torch
    from joblib import Parallel, delayed

    import nets252 as N
    import score190 as S90
    import score212 as SC2

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out")
    for opt in ("bank", "bank1", "parcels", "nets", "cached252"):
        p.add_argument(f"--{opt}", required=True)
    p.add_argument("--jobs", type=int, default=8)
    a = p.parse_args(argv)
    out, t0 = Path(a.out), time.time()
    out.mkdir(parents=True, exist_ok=True)
    meta = {"stage": STAGE, "part": "components", "files": {}}

    def save():
        (out / "components257.json").write_text(json.dumps(meta, indent=1) + "\n")

    def stop(reason):
        meta["stopped"] = reason
        save()
        raise SystemExit(f"stage {STAGE} network job stops: {reason}")

    def note(text):
        print(f"{text} ({time.time() - t0:.0f} s)", flush=True)

    then = json.loads(Path(a.cached252).read_text())
    if "stopped" in then:
        stop("stage 252's score.json is a stopped report")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    parity = json.loads((Path(a.nets) / "parity252.json").read_text())
    import anatomix_network

    if N.sha256(anatomix_network.__file__) != parity["anatomix_network_sha256"]:
        stop("G4: anatomix_network.py differs from the PC's")
    meta["networks"] = {"torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
                        "gap": {}}
    for name in S52.ORDER:
        wrong, gap = N.check(a.nets, name, parity, device)
        meta["networks"]["gap"][name] = gap
        if wrong:
            stop(f"G4: {wrong}")
    note(f"G4: the five networks are stage 252's (largest difference {max(meta['networks']['gap'].values()):.1e} of a "
         f"map's spread)")

    if not S90.same_subjects(a.bank1, a.bank):
        stop("the 1 mm and 2 mm banks do not hold the same subjects in the same order")
    offsets = S90.grid_offsets(a.bank1, a.bank)
    if not S90.aligned(S90.alignment(a.bank1, a.bank, offsets)):
        stop("the 1 mm and 2 mm banks are not aligned")
    parcels = np.load(a.parcels)
    labels, domain = parcels[S52.SET], parcels["domain"].astype(bool)
    named = SC2.parcel_names(S52.SET, labels)
    win = S52.Window(labels, domain, offsets, json.loads((Path(a.bank1) / "bank_meta.json").read_text())["res"], N.STEP,
                     N.SIDES)
    got = {"start_2mm": win.start.tolist(), "size_mm": win.size1.tolist()}
    if any(then["window"][k] != v for k, v in got.items()):
        stop(f"the window is {got}, not stage 252's")
    meta.update(window=got, boxes=list(named), ids_sha256=ids_digest(a.bank), split_sizes={
        sp: len(np.load(Path(a.bank) / f"{sp}_ids.npy", allow_pickle=True)) for sp in S52.SPLITS})
    save()
    note(f"the banks and the window are stage 252's; {sum(meta['split_sizes'].values())} scans, {len(named)} boxes")

    for name in S52.ORDER:
        levels = N.LEVELS[N.KIND[name]]
        feats, finite = S52.extract(name, a.nets, a.bank1, win, levels, device)
        if not finite:
            stop(f"{name} gives numbers that are not finite")
        note(f"{name}: features of every bank subject")
        for level in levels:
            f = feats.pop(level)
            at = [np.flatnonzero(win.box[level] == v) for v in named.values()]
            for tail, get in (("", lambda sp, i: f[sp][:, :, i].reshape(len(f[sp]), -1)),
                              (f" {S52.AVERAGED}", lambda sp, i: f[sp][:, :, i].astype(np.float32).mean(2))):
                def boxes():
                    for i in at:
                        per = [get(sp, i) for sp in S52.SPLITS]
                        yield per[0], np.concatenate(per)

                res = Parallel(n_jobs=a.jobs, backend="loky", max_nbytes=None)(delayed(reduced)(*x) for x in boxes())
                x = np.stack([r[0] for r in res])
                if not np.isfinite(x).all():
                    stop(f"{name} {level}{tail} has components that are not finite")
                file = f"{name}_{level}{tail.replace(' ', '_')}.npy"
                np.save(out / file, x)
                meta["files"][f"{name} {level}{tail}"] = {"file": file, "width": int(x.shape[2]), "sha256": sha256(out / file),
                                                          "kept_variance": float(np.mean([r[1] for r in res]))}
            del f
            save()
        note(f"{name}: {len(levels)} level(s) of {len(named)} boxes saved")
    meta["seconds"] = round(time.time() - t0)
    meta["done"] = True
    save()
    note("the components are saved")


if __name__ == "__main__":
    main()
