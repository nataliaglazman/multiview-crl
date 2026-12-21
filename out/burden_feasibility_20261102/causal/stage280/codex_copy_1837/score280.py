"""Aggregate-only stage 280 scorer. Reuses stage 274's measures unchanged."""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (42, 1, 2)
ARMS = ("H", "C", "F")
STEPS = (10000, 20000)
SPLITS = {"train": 1121, "val": 275, "test": 156}
D_STAR, MARGIN, TOL = .027, .08, .002
BASE = "adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_scanonly_s{}"
SIDES = ("R6k", "R10k", "R20k") + tuple(f"{arm}{step//1000}k" for step in STEPS for arm in ARMS)
CODES = {
    **{f"R{k}k": f"stage272/exports_ckpt/{BASE}_step{k}k.npz" for k in (6, 10, 20)},
    **{f"{arm}{step//1000}k": f"stage280/exports/stage280_{arm}_s{{}}_step{step//1000}k.npz"
       for arm in ARMS for step in STEPS},
    "ae512": "stage175/ae96_u512_s{}/trained.npz",
}
REF_DROPS = {"R6k": (.093, .081, .109), "R10k": (.122985, .110492, .131748),
             "R20k": (.273788, .309993, .304695)}
REF_M = {"R6k": (.2777, .2294), "R20k": (.276294, .230751)}
REF_A = .965500
COUNTS = {"conv": 427184, "head": 7078400}


def active(arm, group):
    return arm == "F" or (arm == "H" and group.endswith("_head")) or (
        arm == "C" and group.endswith("_conv")
    )


def verify_audit(row, arm, at_start=False):
    expected = {f"{v}_{g}" for v in ("T1", "FLAIR") for g in COUNTS}
    if set(row) != expected:
        raise ValueError("missing parameter group")
    for group, info in row.items():
        wanted = active(arm, group)
        if info["trainable"] is not wanted or info["count"] != COUNTS[group.split("_")[1]]:
            raise ValueError(f"{arm} {group}: wrong trainable flag or parameter count")
        delta = info["max_abs_change"]
        unchanged = at_start or not wanted
        if not np.isfinite(delta) or info["unchanged"] is not unchanged or (
            (delta == 0) != unchanged or delta < 0
        ):
            raise ValueError(f"{arm} {group}: parameter update gate failed")


def verify_reports(adni):
    source_sha = {}
    out = {}
    for seed in SEEDS:
        source = adni / "runs" / BASE.format(seed) / "model_06000.pt"
        import hashlib
        sha = hashlib.sha256(source.read_bytes()).hexdigest()
        source_sha[str(seed)] = sha
        for arm in ARMS:
            name = f"stage280_{arm}_s{seed}"
            if not (adni / "stage280" / f"DONE_{arm}_s{seed}").is_file():
                raise ValueError(f"missing completion marker: {name}")
            report = json.loads((adni / "runs" / name / "report.json").read_text())
            branch = report["branch"]
            if (branch["arm"], branch["seed"], branch["start_step"], branch["source_sha256"],
                    branch["fresh_optimizer"]) != (arm, seed, 6000, sha, True):
                raise ValueError(f"{name}: source or restart mismatch")
            history = {r["step"]: r for r in report["history"]}
            if sorted(history) != list(range(6000, 20001, 2000)):
                raise ValueError(f"{name}: incomplete/update schedule")
            verify_audit(branch["start_groups"], arm, at_start=True)
            for step, row in history.items():
                verify_audit(row["branch_audit"], arm, at_start=step == 6000)
            out[name] = {
                "source_sha256": sha,
                "arm": arm, "seed": seed,
                "audits": {str(t): history[t]["branch_audit"] for t in (6000, *STEPS)},
                "loss": {str(t): history[t]["loss"].get("global") for t in (6000, *STEPS)},
                "val_loss": {str(t): history[t]["heldout"]["heldout_loss"] for t in (6000, *STEPS)},
            }
    return out


def paths(adni):
    return {f"{side}_s{s}": adni / CODES[side].format(s) for side in CODES for s in SEEDS}


def validate_exports(found):
    """No row IDs leave this function; the complete matched panel is required."""
    ref_ids = None
    for name, path in found.items():
        side = name.rsplit("_s", 1)[0]
        with np.load(path, allow_pickle=False) as data:
            if side != "ae512":
                step = int(json.loads(str(data["meta"]))["step"])
                if step != int(side[1:-1]) * 1000 or int(json.loads(str(data["meta"]))["units"]) != 512:
                    raise ValueError(f"{name}: checkpoint step or width mismatch")
            ids = []
            for split, count in SPLITS.items():
                code = data[f"code_{split}"]
                id_rows = data[f"ids_{split}"].astype(str)
                if code.shape != (2, count, 512) or id_rows.shape != (count,) or not np.isfinite(code).all():
                    raise ValueError(f"{name}: bad {split} export")
                ids.append(id_rows)
            if ref_ids is None:
                ref_ids = ids
            if any(not np.array_equal(x, y) for x, y in zip(ids, ref_ids)):
                raise ValueError(f"{name}: subject order differs")


def configure_reader(reader):
    # The scoring functions depend only on these side/pair lists.
    reader.MEMORISED = SIDES + ("ae512",)
    reader.TEST_ONLY = ("R6k", "R20k", "H20k", "C20k", "F20k")
    reader.AGREEING = SIDES
    reader.ANATOMY = SIDES
    reader.CROSS = ()
    reader.CELLS = reader.DIFFS = tuple(
        [(f"{arm}{step//1000}k", f"R{step//1000}k") for arm in ARMS for step in STEPS]
        + [(f"{arm}{step//1000}k", f"F{step//1000}k") for arm in ("H", "C") for step in STEPS]
        + [(f"{arm}20k", "R6k") for arm in ARMS] + [("R6k", "R20k")]
    )


def score(a):
    import score274 as reader
    import seeds260

    reports = verify_reports(a.adni)
    found = paths(a.adni)
    validate_exports(found)
    codes, missing, sizes = seeds260.load(found)
    if missing or set(codes) != set(found) or tuple(sizes) != (1121, 431):
        raise ValueError("incomplete or unmatched exports")
    configure_reader(reader)
    mem, mem_test = reader.memorised(codes, 1121, 275)
    agreement, _ = reader.agreement(codes, 1121)
    anatomy = reader.anatomy({k: str(p) for k, p in found.items()
                             if k.rsplit("_s", 1)[0] in SIDES}, a)
    result = {"reports": reports, "memorisation": mem, "memorisation_test": mem_test,
              "agreement": agreement, "anatomy": anatomy}
    a.out.write_text(json.dumps(result, indent=1))
    print("SCORE", a.out, flush=True)


def drops(mem, side):
    return np.array([mem[side][str(s)]["own"]["drop"] for s in SEEDS])


def growth(mem, side):
    per_seed = drops(mem, side) - drops(mem, "R6k")
    median = float(np.median(per_seed))
    return {"by_seed": per_seed.tolist(), "median": median,
            "acquires": median >= MARGIN and int((per_seed >= MARGIN).sum()) >= 2}


def conclusion(g):
    if not g["F"]["acquires"]:
        return "Inconclusive: the matched full-training branch did not acquire further memorisation."
    h, c = g["H"]["acquires"], g["C"]["acquires"]
    if h and c:
        return "Either group alone can acquire further memorisation."
    if h:
        return "The readout alone can acquire further memorisation; convolution-only did not demonstrate it."
    if c:
        return "The convolutions alone can acquire further memorisation; readout-only did not demonstrate it."
    return "Joint adaptation is supported under this schedule; neither frozen branch demonstrated further memorisation."


def point(block):
    return block["heldout"]["point"]


def rules(a):
    import score274 as reader
    import memorisation as M

    sc = json.loads(a.score.read_text())
    mem, an, cells = sc["memorisation"], sc["anatomy"], sc["agreement"]["cells"]
    gates = all(np.allclose(drops(mem, side), expected, atol=TOL, rtol=0)
                for side, expected in REF_DROPS.items())
    gates &= all(abs(point(an[table]["M"][side]) - v) <= TOL
                 for side, expected in REF_M.items() for table, v in zip(("whole", "own"), expected))
    # Stage 274's agreement cells contain both sides and their paired difference.
    gates &= abs(cells["R6k-R20k"]["A"]["kernel"]["a"]["median"] - REF_A) <= TOL
    gates &= M.gate_a(mem["ae512"], D_STAR)
    if not gates:
        raise SystemExit("Reference or autoencoder control gate failed; no ruled reading")
    g = {arm: growth(mem, f"{arm}20k") for arm in ARMS}
    lines = ["Stage 280: reference and freeze gates pass.", conclusion(g),
             "Median drops and paired growth from R6k (seed order 42, 1, 2):"]
    for side in SIDES:
        rec = growth(mem, side)
        lines.append(f"  {side}: drop {np.median(drops(mem, side)):.3f}; growth {rec['median']:+.3f}; "
                     f"{np.round(rec['by_seed'], 4).tolist()}; {M.verdict_m(mem[side], D_STAR)}")
        for table in ("whole", "own"):
            lines.append(f"    held-out {table} anatomy {point(an[table]['M'][side]):.4f}")
    for arm in ("H", "C"):
        side = f"{arm}20k"
        diff = float(np.median(drops(mem, "F20k")) - np.median(drops(mem, side)))
        lines.append(f"{side} vs F20k: {reader.word_b(diff)} (difference {diff:+.3f})")
        for ref in ("F20k", "R6k"):
            for table in ("whole", "own"):
                d = an[table]["diffs"][f"{side}-{ref}"]["heldout"]
                lines.append(f"  vs {ref} {table}: {reader.word_a(d)} ({reader.fmt(d)})")
        d = cells[f"{side}-F20k"]["D"]
        lines.append(f"  agreement vs F20k: {reader.word_s(d)} ({reader.fmt(d)})")
    lines.append(f"F20k vs original R20k: median drop difference "
                 f"{np.median(drops(mem, 'F20k')) - np.median(drops(mem, 'R20k')):+.3f}")
    for table in ("whole", "own"):
        for ref in ("R6k", "R20k"):
            d = an[table]["diffs"][f"F20k-{ref}"]["heldout"]
            lines.append(f"  F20k vs {ref} {table}: {reader.word_a(d)} ({reader.fmt(d)})")
    lines.append("Seed agreement and participation ratios (descriptive):")
    for key, cell in cells.items():
        lines.append(f"  {key}: {cell['C']['kernel']['a']['median']:.3f} vs "
                     f"{cell['A']['kernel']['a']['median']:.3f}; {reader.fmt(cell['D'])}")
    for key, ratio in sc["agreement"]["participation"].items():
        lines.append(f"  {key} participation ratio: {ratio}")
    for side, rows in sc["memorisation_test"].items():
        lines.append(f"  {side} test-only drops: " + ", ".join(
            f"s{s} {rows[str(s)]['own']['drop']:+.3f}" for s in SEEDS))
    for name, report in sc["reports"].items():
        lines.append(f"  {name}: training losses {report['loss']}; validation losses {report['val_loss']}")
    for side in SIDES:
        lines.append(f"{side}: per-seed train/new agreement (own, shared, whole)")
        for s in SEEDS:
            row = mem[side][str(s)]
            lines.append(f"  s{s}: " + "; ".join(f"{p} {row[p]['train']:.3f} -> {row[p]['new']:.3f} "
                                                f"(drop {row[p]['drop']:+.3f})" for p in ("own", "shared", "whole")))
    summary = "\n".join(lines) + "\n"
    a.summary.write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("score")
    p.add_argument("out", type=Path)
    for key in ("adni", "bank2", "anchors", "freesurfer", "manifest"):
        p.add_argument(f"--{key}", required=True, type=Path)
    p = sub.add_parser("rules")
    p.add_argument("score", type=Path)
    p.add_argument("--summary", type=Path, required=True)
    a = parser.parse_args()
    (score if a.command == "score" else rules)(a)
