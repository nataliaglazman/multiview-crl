"""Stage 166's synthetic reading: rules S166 and T166 (HANDOFF section 6, written 8 Dec 19:10, before any run), and
the described measures. Labels only score.

Entries: each (parcel, factor) whose unique R2 in step A (stage 151's geometric/step_a.json: the parcel's 64 fixed-voxel
components reading the factor's unique part, kernel R2) is at least .30 in both views. 57 entries.

S166 (does each parcel's block hold what its parcel shows?): an entry is held in a run when the parcel's 8-unit block
reads the factor's unique part (stage 145's C1 readout: kernel R2, stage 151's targets) at least .70 of u, in both
views. A run passes when it holds at least 90% of the entries and every burden and ventricle entry. 4 or 5 of 5 runs
pass: parcel training gives each parcel's content as a block; 2 or fewer: it does not; 3: unresolved. When the floors
(each run's untrained export) hold at least half the entries (median over floors), the verdict is marked as no evidence
of training.

T166 (does the trained block tolerate misalignment?): on S166's entries, each readout on the test subjects moved by
stage 165's held-out shifts (tag 2: whole voxels, up to 2 per axis, the same in both views) against the unmoved
readout. Per entry the lower view's readout is taken in each condition; drop = median over entries of unmoved minus
moved. For the blocks, the median over runs of each run's drop; for step A's components, stage 165's A0: 64 components
fitted on training subjects moved by tag 1 for the moved reading and on unmoved ones for the unmoved reading. If the
components drop less than .05 the shift does not matter for these parcels (no verdict). Guard (added 9 Dec 08:18 at
the user's request, after the smoke showed weak blocks cannot drop much and before any trained run was read): the
unmoved level is the median over entries of the lower-view unmoved read (for the blocks, the median over runs of each
run's level); if the blocks' level is below half the components', T166 is not read. Otherwise: block drop at most half
the components' drop: the trained blocks tolerate it; block drop at least the components' drop: they do not; otherwise
unresolved.

Described: the floors' counts; per-entry readouts; each block's purity (stage 145's weighted purity, .80 line) and TwoNN
width; the whole 128-unit code's completeness (stage 96's kernel hold); training curves from each run's report.json.
Stage 161's pair sharing and burden's own part against stage 149's M10 codes are left to a later pass.

    python score.py score OUT_JSON EXPORT_DIR [--seeds 166 167 168 169 170] [--jobs 6] [--no-described]
    python score.py rules OUT_JSON [--summary TXT]
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
for p in (HERE.parent / "stage137", HERE.parent / "stage96", HERE.parent / "stage145", HERE.parent / "stage165", D):
    sys.path.insert(0, str(p))
import crop_gate as G  # noqa: E402

STAGE151 = HERE.parent / "stage151"
STEP_A = STAGE151 / "geometric" / "step_a.json"
TARGETS = STAGE151 / "geometric" / "targets.npz"
PARCELS = STAGE151 / "parcels.npz"
PARCELS_SHA = "51c60fb303c7"
NEEDED, COVERAGE, RUN_HOLDS, FLOOR_LINE = 0.30, 0.70, 0.90, 0.50
MUST = ("burden", "ventricle")
PASS_RUNS, FAIL_RUNS = 4, 2
T_NONE, T_HALF, T_LEVEL = 0.05, 0.5, 0.5
PURITY = 0.80
VIEWS = ("T1", "FLAIR")
EMB = {"T1": "emb_view1", "FLAIR": "emb_view2"}
KINDS = {"trained": "", "floor": "untrained", "moved": "shifttag2"}


def entries(step_a):
    """(parcel, factor) pairs whose unique R2 is at least NEEDED in both views, in step A's order."""
    out = []
    for c in step_a["crops"]:
        for f in G.NAMES:
            if all(step_a["regions"][c][v]["unique"][f] >= NEEDED for v in VIEWS):
                out.append((c, f))
    return out


def key(c, f):
    return f"{c}|{f}"


def export_path(folder, seed, kind):
    return Path(folder) / f"geo16_s{seed}_{KINDS[kind] or 'trained'}.npz"


def load_blocks(path, z):
    bundle = np.load(path, allow_pickle=True)
    meta = json.loads(str(bundle["meta"]))
    if not np.allclose(np.asarray(bundle["z_content"], np.float64), z, atol=1e-3):
        raise ValueError(f"{path}: its factors are not the bank's test subjects in order")
    codes = {v: np.asarray(bundle[EMB[v]], np.float64) for v in VIEWS}
    return meta, codes


def read_entry(path, c, f, view, z, unique):
    meta, codes = load_blocks(path, z)
    lo, hi = meta["blocks"][c]
    return str(path), c, f, view, G.kernel_r2(codes[view][:, lo:hi], unique[:, G.NAMES.index(f)])


def gather_all(arr, shifts, masks):
    """Each subject's voxels in each mask after its shift: {name: (n, voxels)}, every volume read once."""
    out = {c: np.empty((len(arr), int(m.sum())), np.float32) for c, m in masks.items()}
    for i in range(len(arr)):
        vol = np.roll(np.asarray(arr[i], np.float32), tuple(int(x) for x in shifts[i]), axis=(0, 1, 2))
        for c, m in masks.items():
            out[c][i] = vol[m]
    return out


def component_features(view, masks):
    """Stage 165's A0 for each parcel and view: 64 components, unmoved (fitted on unmoved training subjects) and moved
    (fitted on training subjects moved by tag 1, test subjects moved by tag 2)."""
    import crop_readout as R

    key_ = G.VIEWS[view]
    train = np.load(G.BANK / f"train_{key_}.npy", mmap_mode="r")
    held = np.load(G.BANK / f"test_{key_}.npy", mmap_mode="r")
    zeros_tr, zeros_he = np.zeros((len(train), 3), int), np.zeros((len(held), 3), int)
    feats = {}
    for cond, (s_tr, s_he) in {"unmoved": (zeros_tr, zeros_he),
                               "moved": (R.shifts(len(train), tag=1), R.shifts(len(held), tag=2))}.items():
        x_tr, x_he = gather_all(train, s_tr, masks), gather_all(held, s_he, masks)
        for c in masks:
            feats[(c, cond)] = R.components(x_tr[c], x_he[c], R.COMPONENTS["A0"])
    return view, feats


def read_component(x, c, f, view, cond, unique):
    return c, f, view, cond, G.kernel_r2(x, unique[:, G.NAMES.index(f)])


def lower(reads, k):
    return min(reads[k][v] for v in VIEWS)


def holds(reads, step_a, ents):
    """Per entry, whether both views read at least COVERAGE of step A's u."""
    return {key(c, f): bool(all(reads[key(c, f)][v] >= COVERAGE * step_a["regions"][c][v]["unique"][f] for v in VIEWS))
            for c, f in ents}


def run_passes(held):
    n = len(held)
    must = [k for k in held if k.split("|")[1] in MUST]
    return bool(sum(held.values()) >= math.ceil(RUN_HOLDS * n) and all(held[k] for k in must))


def verdict_s166(passed, runs):
    if runs != 5:
        return "not read (the rule needs 5 runs)"
    if passed >= PASS_RUNS:
        return "parcel training gives each parcel's content as a block"
    if passed <= FAIL_RUNS:
        return "parcel training does not give each parcel's content as a block"
    return "unresolved"


def drop(unmoved, moved, ents):
    return float(np.median([lower(unmoved, key(c, f)) - lower(moved, key(c, f)) for c, f in ents]))


def verdict_t166(component_drop, block_drop, component_level, block_level):
    if component_drop < T_NONE:
        return "the shift does not matter for these parcels (no verdict)"
    if block_level < T_LEVEL * component_level:
        return "not read: the blocks read less than half the components' unmoved level"
    if block_drop <= T_HALF * component_drop:
        return "the trained blocks tolerate the misalignment that costs the components"
    if block_drop >= component_drop:
        return "the trained blocks do not tolerate it"
    return "unresolved"


def curves(run):
    """Loss at the first and last 50-step window and the record at step 0 and the last step, from report.json."""
    report = json.loads((Path(run) / "report.json").read_text())
    hist = report["history"]
    first = next((h for h in hist if h["loss"]), None)
    return {"steps": hist[-1]["step"], "loss_first": first["loss"]["mean"] if first else None,
            "loss_last": hist[-1]["loss"].get("mean"),
            "cross_view_r_first": hist[0]["test"]["cross_view_r"], "cross_view_r_last": hist[-1]["test"]["cross_view_r"]}


def described_one(path, z, step_a):
    import crop_rules as CR
    import intrinsic_dimension
    import nonlinear_complete

    meta, codes = load_blocks(path, z)
    own_parts = np.asarray(np.load(path)["z_own"], np.float64)
    purity, width = {}, {}
    for v in VIEWS:
        purity[v], width[v] = {}, {}
        for c, (lo, hi) in meta["blocks"].items():
            block = codes[v][:, lo:hi]
            shows = [G.NAMES.index(f) for f in G.NAMES if c in step_a["signatures"][f]]
            own, full = CR.weighted_purity(block, z, shows)
            purity[v][c] = {"own": own, "full": full, "purity": own / full if full >= CR.READ else None}
            width[v][c] = intrinsic_dimension.two_nn(G.standardized(block))
    complete = {v: nonlinear_complete.readouts(codes[v], own_parts) for v in VIEWS}
    return str(path), {"purity": purity, "width": width, "complete": complete,
                       "holds_kernel": bool(all(min(complete[v]["kernel"]) >= nonlinear_complete.HOLD for v in VIEWS))}


def score(out, folder, seeds, jobs, described=True, runs_dir=None):
    from joblib import Parallel, delayed

    import factor_map as F

    import hashlib

    if not hashlib.sha256(PARCELS.read_bytes()).hexdigest().startswith(PARCELS_SHA):
        raise SystemExit("stage 151's parcels are not the file the rules fixed")
    step_a = json.loads(STEP_A.read_text())
    ents = entries(step_a)
    z = F.factors("test")
    unique = np.load(TARGETS)["unique"]
    paths = {(s, k): export_path(folder, s, k) for s in seeds for k in KINDS}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise SystemExit(f"missing exports: {missing}")
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_entry)(p, c, f, v, z, unique) for p in paths.values() for c, f in ents for v in VIEWS)
    reads = {}
    for p, c, f, v, r in rows:
        reads.setdefault(p, {}).setdefault(key(c, f), {})[v] = r
    with np.load(PARCELS) as m:
        labels = m["geometric"]
    masks = {c: labels == int(c[1:]) for c in sorted({c for c, _ in ents})}
    feats = dict(Parallel(n_jobs=min(jobs, 2), backend="loky")(delayed(component_features)(v, masks) for v in VIEWS))
    rows = Parallel(n_jobs=jobs, backend="loky")(
        delayed(read_component)(feats[v][(c, cond)], c, f, v, cond, unique)
        for c, f in ents for v in VIEWS for cond in ("unmoved", "moved"))
    comp = {"unmoved": {}, "moved": {}}
    for c, f, v, cond, r in rows:
        comp[cond].setdefault(key(c, f), {})[v] = r
    report = {"stage": "166", "part": "synthetic", "entries": [key(c, f) for c, f in ents], "seeds": seeds,
              "runs": {}, "components": comp}
    for s in seeds:
        tr, fl, mv = (reads[str(paths[(s, k)])] for k in KINDS)
        h, hf = holds(tr, step_a, ents), holds(fl, step_a, ents)
        report["runs"][str(s)] = {
            "reads": {"trained": tr, "floor": fl, "moved": mv},
            "held": h, "held_n": int(sum(h.values())), "passes": run_passes(h),
            "floor_held": hf, "floor_held_n": int(sum(hf.values())),
            "drop": drop(tr, mv, ents),
        }
        if runs_dir:
            run = Path(runs_dir) / f"ssl_geo16_restail_t104_causal_nofield_fixedpos_codebatch_c8x16_20k_a100_s{s}"
            if (run / "report.json").exists():
                report["runs"][str(s)]["curves"] = curves(run)
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    if described:
        rows = Parallel(n_jobs=jobs, backend="loky")(
            delayed(described_one)(paths[(s, k)], z, step_a) for s in seeds for k in ("trained", "floor"))
        by_path = dict(rows)
        for s in seeds:
            report["runs"][str(s)]["described"] = {k: by_path[str(paths[(s, k)])] for k in ("trained", "floor")}
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
    return report


def summarize(report):
    """The two rules' numbers and verdicts from a score report."""
    runs = report["runs"]
    ents = [tuple(k.split("|")) for k in report["entries"]]
    passed = sum(r["passes"] for r in runs.values())
    floor_frac = float(np.median([r["floor_held_n"] / len(ents) for r in runs.values()]))
    s = verdict_s166(passed, len(runs))
    if floor_frac >= FLOOR_LINE:
        s += " (marked: the floors hold at least half the entries, so no evidence of training)"
    comp_drop = drop(report["components"]["unmoved"], report["components"]["moved"], ents)
    block_drop = float(np.median([r["drop"] for r in runs.values()]))
    comp_level = float(np.median([lower(report["components"]["unmoved"], key(c, f)) for c, f in ents]))
    block_level = float(np.median([np.median([lower(r["reads"]["trained"], key(c, f)) for c, f in ents])
                                   for r in runs.values()]))
    return {"passed": passed, "runs": len(runs), "floor_fraction": floor_frac, "s166": s,
            "component_drop": comp_drop, "block_drop": block_drop, "component_level": comp_level,
            "block_level": block_level, "t166": verdict_t166(comp_drop, block_drop, comp_level, block_level)}


def rules(path, summary_path=None):
    report = json.loads(Path(path).read_text())
    step_a = json.loads(STEP_A.read_text())
    sm = summarize(report)
    ents = report["entries"]
    lines = [f"stage 166, synthetic: {len(ents)} entries (parcel, factor) with step A's unique R2 >= {NEEDED:.2f} in "
             f"both views; held = block reads >= {COVERAGE:.2f} of u in both views"]
    lines.append("-- per run: held of entries (floor), must entries (burden, ventricle), drop under the held-out shift")
    for s, r in report["runs"].items():
        must = " ".join(f"{k}{'' if r['held'][k] else '!'}" for k in ents if k.split("|")[1] in MUST)
        lines.append(f"s{s}: held {r['held_n']}/{len(ents)} (floor {r['floor_held_n']}); must {must}; "
                     f"{'passes' if r['passes'] else 'fails'}; drop {r['drop']:+.3f}")
    lines.append("-- per entry: u (lower view) | components unmoved/moved (lower view) | trained runs' lower-view reads")
    for k in ents:
        c, f = k.split("|")
        u = min(step_a["regions"][c][v]["unique"][f] for v in VIEWS)
        comp = report["components"]
        reads = " ".join(f"{lower(r['reads']['trained'], k):.2f}{'' if r['held'][k] else '!'}" for r in report["runs"].values())
        lines.append(f"{k:16s} u {u:.2f} | comp {lower(comp['unmoved'], k):.2f}/{lower(comp['moved'], k):.2f} | {reads}")
    lines.append(f"rule S166: {sm['passed']} of {sm['runs']} runs pass; floors hold a median "
                 f"{sm['floor_fraction']:.0%} of entries: {sm['s166']}")
    lines.append(f"rule T166: components drop {sm['component_drop']:+.3f}, blocks drop {sm['block_drop']:+.3f} "
                 f"(median over runs): {sm['t166']}")
    lines.append(f"  (guard: unmoved level, median lower-view read over the {len(ents)} entries: components "
                 f"{sm['component_level']:.2f}, blocks {sm['block_level']:.2f} (median over runs); T166 is read only "
                 f"when the blocks reach {T_LEVEL:.0%} of the components' level)")
    for s, r in report["runs"].items():
        d = r.get("described")
        if not d:
            continue
        pur = [x["purity"] for v in VIEWS for x in d["trained"]["purity"][v].values() if x["purity"] is not None]
        wid = [d["trained"]["width"][v][c] for v in VIEWS for c in d["trained"]["width"][v]]
        lines.append(f"described s{s}: purity median {np.median(pur):.2f} ({sum(p >= PURITY for p in pur)}/{len(pur)} "
                     f"blocks >= {PURITY:.2f}); TwoNN width median {np.median(wid):.1f}; whole code holds (kernel) "
                     f"{d['trained']['holds_kernel']}, floor {d['floor']['holds_kernel']}")
        if "curves" in r:
            cv = r["curves"]
            lines.append(f"  curve s{s}: loss {cv['loss_first']:.3f} -> {cv['loss_last']:.3f} over {cv['steps']} steps")
    text = "\n".join(lines)
    print(text)
    if summary_path:
        Path(summary_path).write_text(text + "\n")
    return sm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("folder", type=Path)
    s.add_argument("--seeds", type=int, nargs="+", default=[166, 167, 168, 169, 170])
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--no-described", action="store_true")
    s.add_argument("--runs", type=Path, default=D / "runs")
    r = sub.add_parser("rules")
    r.add_argument("out", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "score":
        score(a.out, a.folder, a.seeds, a.jobs, not a.no_described, a.runs)
    else:
        rules(a.out, a.summary)


if __name__ == "__main__":
    main()
