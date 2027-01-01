"""Stage 368's scorer (rules: causal/stage368/NOTES.md, frozen before any run or code).

    python score368.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV [--part 0/3]     # cluster; --part: only that share of the reads
    python score368.py rules SCORE.json [--summary TXT]                                                   # PC

Codes of sixteen regions, seed 42: OLD, stage 330's at step 20,000; NEW48, NEW20 and NEWstop, the four regions trained with the AMIGO people at step
48,000, step 20,000 and their lowest held-out loss, beside OLD's other twelve; F16, stage 330's saved code at its stops, read again as the gate. Reader,
people, tables and resamples are stage 330's (stage 317's reader). Codes and reads stay on the cluster; OUT.json holds aggregates only.
"""

import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

import plain317 as Q
import score305 as P
import score330 as T

SEED, NEW, OLD_STEP, STEPS = 42, ("g02", "g06", "g09", "g10"), 20000, (20000, 48000)
RUN = "adni_n4_192_F16_{region}_codebatch_predict0_c32_48k_j3_aeenc_scanonly_amigo_s{s}"
NAMES = {"NEW48": "with AMIGO, step 48,000", "NEW20": "with AMIGO, step 20,000", "NEWstop": "with AMIGO, lowest matching loss", "OLD": "ADNI only, step 20,000"}
LEFT, RIGHT, PASS, TOL = "ST29SV", "ST88SV", 0.015, 0.002


def new_code(adni, region, step):
    path = Path(adni) / "stage368" / "exports" / f"{RUN.format(region=region, s=SEED)}_step{step:05d}.npz"
    code, ids, meta = P.export_of(path)
    if meta["step"] != step or RUN.format(region=region, s=SEED) not in meta["run"] or code["train"].shape[2] != T.UNITS or not meta["bank"].endswith("bank_n4_192"):
        raise SystemExit(f"{path.name} records step {meta['step']}, run {meta['run']}")
    return path.name, code, ids


def join(adni):
    folder = Path(adni) / "stage368" / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    ids = P.export_of(Path(adni) / P.R_STOP.format(s=SEED, k=P.R_STOPS[SEED] // 1000))[1]
    regions = [f"g{i:02d}" for i in range(16)]
    old = T.joined(adni, "F16", SEED, dict.fromkeys(regions, OLD_STEP), ids)
    stops = {g: json.loads((Path(adni) / "stage368" / "curves" / f"F16_{g}_s{SEED}.json").read_text())["stop"] for g in NEW}
    codes = {"OLD": old}
    for label, steps in (("NEW48", dict.fromkeys(NEW, STEPS[1])), ("NEW20", dict.fromkeys(NEW, STEPS[0])), ("NEWstop", stops)):
        fresh = P.side_by_side([new_code(adni, g, steps[g]) for g in NEW], ids)
        code = {s: x.copy() for s, x in old.items()}
        for k, g in enumerate(NEW):
            at = T.UNITS * regions.index(g)
            for s in code:
                code[s][:, :, at : at + T.UNITS] = fresh[s][:, :, T.UNITS * k : T.UNITS * (k + 1)]
        codes[label] = code
    for label, code in codes.items():
        new = folder / f"{label}_s{SEED}.{os.getpid()}.new.npz"
        np.savez(new, **{f"code_{s}": code[s] for s in P.SPLITS}, **{f"ids_{s}": ids[s] for s in P.SPLITS}, meta=json.dumps({"parts": [T.UNITS] * 16}))
        os.replace(new, folder / f"{label}_s{SEED}.npz")
    return stops


def codes_of(adni):
    adni = Path(adni)
    out = {f"{P.RS}_s{SEED}": (adni / P.R_STOP.format(s=SEED, k=P.R_STOPS[SEED] // 1000), None, [32] * 16),  # the reader takes its people from this one
           f"F16_s{SEED}": (adni / "stage330" / "joined" / f"F16_s{SEED}.npz", None, [32] * 16)}
    return out | {f"{k}_s{SEED}": (adni / "stage368" / "joined" / f"{k}_s{SEED}.npz", None, [32] * 16) for k in NAMES}


class Reader(Q.Reader):
    def __init__(self, a):
        Q.codes_of = codes_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage368" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def mean_of(result, columns, view=None):
    """(R2 averaged over the columns and the views, the same on each resample)."""
    views = [view] if view else list(result["r2h"])
    return (float(np.mean([np.asarray(result["r2h"][v]["kernel"])[columns] for v in views])),
            np.mean([np.asarray(result["boot"][v])[:, columns].mean(1) for v in views], axis=0))


def score(out, a):
    reader = Reader(a)
    labels = [f"{k}_s{SEED}" for k in ("OLD", "NEW48", "F16", "NEW20", "NEWstop")]
    if a.part:
        i, n = map(int, a.part.split("/"))
        for label in labels[i::n]:
            reader.read(label)
            print("read", label, flush=True)
        return print("READ", a.part, flush=True)
    got = {label.rsplit("_s", 1)[0]: reader.read(label)[0] for label in labels}
    past = json.loads((Path(a.adni) / "stage330" / "score_r2.json").read_text())
    m = len(reader.names)
    if reader.names != past["names"] or reader.people != past["people"]:
        raise SystemExit("gate: other people or measures than stage 330's")
    saved = pickle.loads((Path(a.adni) / "stage330" / "parts" / f"F16_s{SEED}.pkl").read_bytes())["result"]
    gap = max(float(np.abs(np.asarray(saved["r2h"][v]["kernel"]) - np.asarray(got["F16"]["r2h"][v]["kernel"])).max()) for v in saved["r2h"])
    if gap > TOL:
        raise SystemExit(f"gate: stage 330's saved code reads {gap:.4f} away from its saved numbers")
    at = {n: i for i, n in enumerate(reader.names)}
    own = lambda names: np.array([m + at[n] for n in names])
    temporal = P.GROUPS["medial temporal"]
    sets = {"hippocampus own part, mean of left and right": own([LEFT, RIGHT]), "hippocampus own part, left": own([LEFT]), "hippocampus own part, right": own([RIGHT]),
            "whole hippocampus, mean of left and right": np.array([at[LEFT], at[RIGHT]]), "12 medial temporal own parts": own(temporal),
            "37 own parts": m + np.array(past["tables"]["own"]["readable"])}
    report = {"people": reader.people, "gate": gap, "stops": a.stops, "sets": {}}
    for name, columns in sets.items():
        block = {"measures": len(columns), "reads": {}, "gains": {}, "gains by scan": {}}
        for view in (None, *got["OLD"]["r2h"]):
            base = mean_of(got["OLD"], columns, view)
            for side in NAMES:
                point, boot = mean_of(got[side], columns, view)
                if view is None:
                    block["reads"][side] = P.interval(point, boot)
                if side != "OLD":
                    block["gains" if view is None else "gains by scan"][side if view is None else f"{side}, {view}"] = P.interval(point - base[0], boot - base[1])
        report["sets"][name] = block
    report["curves"] = {g: json.loads((Path(a.adni) / "stage368" / "curves" / f"F16_{g}_s{SEED}.json").read_text()) for g in NEW}
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, flush=True)


def rules(path, summary=None):
    sc = json.loads(Path(path).read_text())
    main = sc["sets"]["hippocampus own part, mean of left and right"]["gains"]["NEW48"]
    passes = main["point"] >= PASS
    lines = ["== Stage 368, step 1: one copy (seed 42) of the four hippocampus regions with the AMIGO people", f"gate: stage 330's saved code reads within {sc['gate']:.1e} of its saved numbers; {sc['people']}",
             f"STEP 1 {'PASSES' if passes else 'DOES NOT PASS: stop'}: gain {P.fmt(main)} (needs {PASS})"]
    for name, block in sc["sets"].items():
        lines.append(f"-- {name} ({block['measures']}): R2 on the held-out people")
        lines += [f"   {v['point']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]  {NAMES[k]}" for k, v in block["reads"].items()]
        lines += [f"   {P.fmt(v)}  {NAMES[k]}, minus ADNI only" for k, v in block["gains"].items()]
        lines += [f"   {P.fmt(v)}  {k}" for k, v in block["gains by scan"].items() if k.startswith("NEW48")]
    for g, c in sc["curves"].items():
        lines.append(f"-- {g}: held-out matching loss by thousands of steps: " + ", ".join(f"{r['step'] // 1000}: {r['heldout_loss']:.3f}" for r in c["curve"] if r["step"] % 8000 == 0 or r["step"] in (c["stop"], 20000)) + f"; lowest at {c['stop']}")
    print("\n".join(lines))
    if summary:
        Path(summary).write_text("\n".join(lines) + "\n")
    return passes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("join", "score", "rules"))
    p.add_argument("paths", nargs="+")
    for name in ("--part", "--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    if a.what == "rules":
        rules(a.paths[0], a.summary)
        return
    a.adni = a.paths[-1]
    note = Path(a.adni) / "stage368" / "joined.json"
    if a.what == "join":
        note.write_text(json.dumps(join(a.adni)))
        return print("JOINED", flush=True)
    a.stops = json.loads(note.read_text())
    score(a.paths[0], a)




if __name__ == "__main__":
    main()
