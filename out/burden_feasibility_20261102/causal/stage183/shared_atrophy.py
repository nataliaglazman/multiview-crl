"""Stage 158 (rules in HANDOFF section 6, written 8 Dec 13:58, before this code ran): stage 156's step A on ADNI with
a less strict own part. Each measure column minus its cross-fitted kernel prediction from the first k shared scores
(principal components of the group-balanced columns), not from every other group. k = 1 is ruled (A158), k = 2 and 3
are described beside stage 156's definition. Everything else is stage 156's code, pinned unchanged in this directory.

    python shared_atrophy.py control OUT.json [--jobs 6]          PC: the synthetic control (stage 145's problem)
    python shared_atrophy.py score OUT.json WORK156 WORK [--jobs 16]
                                                                  cluster, CPU: ADNI from stage 156's cached inputs
    python shared_atrophy.py rules [--adni SCORE.json] [--control CONTROL.json] [--summary TXT]

Everything written to OUT.json is an aggregate over subjects. WORK156 (read only) and WORK stay on the cluster.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import region_adni as RA  # noqa: E402

G = RA.G
K_PRIMARY = 1
LADDER = (1, 2, 3)
MIN_CONTROL = 4


def shared_scores(z, groups, k):
    """The first k principal components of the columns, each standardized and divided by the square root of its
    group's number of columns (so each group carries equal variance); and every component's share of that variance."""
    z = np.asarray(z, np.float64)
    x = (z - z.mean(0)) / np.where(z.std(0) > 0, z.std(0), 1.0)
    w = np.empty(z.shape[1])
    for cols in groups.values():
        w[cols] = 1.0 / np.sqrt(len(cols))
    x = x * w
    u, s, _ = np.linalg.svd(x, full_matrices=False)
    share = s ** 2 / np.sum(s ** 2)
    return u[:, :k] * s[:k], share


def own_parts(z, groups, k, jobs=1):
    """Each column minus its cross-fitted kernel-ridge prediction from the first k shared scores (stage 156's
    G.residual, the same folds)."""
    from joblib import Parallel, delayed

    scores, _ = shared_scores(z, groups, k)
    res = Parallel(n_jobs=jobs, backend="loky")(delayed(G.residual)(z[:, j], scores) for j in range(z.shape[1]))
    return np.column_stack(res)


def public(step):
    return {k: v for k, v in step.items() if not k.startswith("_")}


def best_crops(step):
    """Per group: the crop with the highest own R2 (the lower of the two views) and that R2."""
    out = {}
    for g in step["groups"]:
        vals = {c: RA.lower(step["regions"], c, g) for c in step["crops"]}
        c = max(vals, key=vals.get)
        out[g] = [c, float(vals[c])]
    return out


# --- the synthetic control (PC) ----------------------------------------------------------------------------------------


def control(out, jobs):
    z, groups, feats, voxels = RA.synthetic_problem()
    crops = list(RA.F.CROPS)
    _, share = shared_scores(z, groups, 1)
    rep = {"stage": 158, "part": "synthetic control", "share": [float(x) for x in share[:5]], "ladder": {}}
    for k in LADDER:
        step, _ = RA.step_a(feats, crops, z, groups, voxels, jobs, own_parts(z, groups, k, jobs))
        rep["ladder"][str(k)] = public(step)
        print(f"k = {k}: {len(step['pieces'])} pieces: " + " | ".join(" + ".join(p["factors"]) for p in step["pieces"]),
              flush=True)
    old = json.loads(RA.R.STEP_A.read_text())
    rep["stage145_pieces"] = [p["factors"] for p in old["pieces"]]
    rep["passes"] = len(rep["ladder"][str(K_PRIMARY)]["pieces"]) >= MIN_CONTROL
    Path(out).write_text(json.dumps(rep, indent=1, default=float) + "\n")
    print("control:", "passes" if rep["passes"] else "fails", flush=True)


# --- ADNI (cluster) ----------------------------------------------------------------------------------------------------


def run_set(set_name, z, groups, feats, codes, d, voxels, unique, jobs):
    """Stage 156's adni_score for one set, with this stage's own parts in step A."""
    crops = RA.set_crops(set_name, feats)
    step, _ = RA.step_a(feats, crops, z, groups, voxels, jobs, unique)
    entry = {"step_a": step}
    n = len(step["pieces"])
    print(f"{set_name}: {n} pieces: " + " | ".join(" + ".join(p["factors"]) for p in step["pieces"]), flush=True)
    if set_name in RA.GATED and n >= RA.MIN_PIECES:
        step["_targets"] = RA.lattice_targets(z, groups, step["pieces"])
        cc = RA.ceiling_codes(z, RA.SEED)
        ceiling = RA.run_codes([(f"ceiling ({k})", f"CEILING_{k.upper()}", None, {v: cc[k] for v in RA.VIEWS})
                                for k in ("a", "b", "c")], z, groups, feats, step, jobs)
        kept, passed = RA.gate(ceiling, n)
        entry.update(ceiling=ceiling, kept=kept, passed=passed, need=RA.gate_need(n))
        print(f"{set_name}: gate {'passes' if passed else 'fails'}", flush=True)
        if passed:
            tasks = [(label, RA.family_of(label), RA.seed_of(label), {v: codes[label][i] for i, v in enumerate(RA.VIEWS)})
                     for label in sorted(codes)]
            records = RA.run_codes(tasks, z, groups, feats, step, jobs)
            entry["codes"] = records
            entry["step_c"] = RA.step_c_all(records, codes, d, kept, step)
            entry["geometry"] = RA.geometry_reading(records, codes, d["geometry"])
        if set_name == "ANAT":
            entry["D"] = RA.d_adni(z, groups, feats, step, jobs)
    step.pop("_targets", None)
    return entry


def score(out, work156, work, jobs):
    work156, work = Path(work156), Path(work)
    work.mkdir(parents=True, exist_ok=True)
    z, codes, feats, d = RA.load_work(work156)
    facts = json.loads((work156 / "facts.json").read_text())
    groups = RA.column_groups()
    _, share = shared_scores(z, groups, 1)
    report = {"stage": 158, "subjects": facts["subjects"], "share": [float(x) for x in share[:5]], "sets": {}}
    unique = {}
    for k in LADDER:
        path = work / f"own_k{k}.npy"
        if not path.exists():
            np.save(path, own_parts(z, groups, k, jobs))
        unique[k] = np.load(path)
    for set_name in RA.SETS:
        cache = work / f"{set_name}.json"
        if cache.exists():
            report["sets"][set_name] = json.loads(cache.read_text())
            continue
        voxels = facts["crops"][set_name]
        entry = run_set(set_name, z, groups, feats, codes, d, voxels, unique[K_PRIMARY], jobs)
        entry["ladder"] = {}
        for k in LADDER:
            if k == K_PRIMARY:
                continue
            step, _ = RA.step_a(feats, RA.set_crops(set_name, feats), z, groups, voxels, jobs, unique[k])
            entry["ladder"][str(k)] = {"pieces": [p["factors"] for p in step["pieces"]], "best": best_crops(step)}
        old = work156 / f"{set_name}.json"
        if old.exists():
            s156 = json.loads(old.read_text())["step_a"]
            entry["ladder"]["stage156"] = {"pieces": [p["factors"] for p in s156["pieces"]], "best": best_crops(s156)}
        cache.write_text(json.dumps(entry, default=float) + "\n")
        report["sets"][set_name] = entry
    text = json.dumps(report, indent=1, default=float)
    if RA.SUBJECT_ID.search(text):
        raise SystemExit("the report holds something shaped like a subject ID")
    Path(out).write_text(text + "\n")
    print("SCORE", out, flush=True)


# --- the rules (PC) ----------------------------------------------------------------------------------------------------


def rules(adni=None, control_path=None, summary=None):
    lines = ["== Stage 158: stage 156's step A with only the shared atrophy removed (k = 1 ruled; k = 2, 3 described)"]
    ruled = True
    if control_path and Path(control_path).exists():
        c = json.loads(Path(control_path).read_text())
        lines.append("-- synthetic control (stage 145's problem; its pieces under all-others: "
                     + " | ".join(" + ".join(p) for p in c["stage145_pieces"]) + ")")
        lines.append("   first shared score's share of the balanced variance: " + f"{c['share'][0]:.2f}")
        for k, step in c["ladder"].items():
            lines.append(f"   k = {k}: {len(step['pieces'])} pieces: "
                         + " | ".join(" + ".join(p["factors"]) for p in step["pieces"]))
        ruled = c["passes"]
        lines.append(f"control: {'passes' if ruled else 'fails: A158 on ADNI is described only'} "
                     f"(at least {MIN_CONTROL} pieces at k = {K_PRIMARY})")
    if adni and Path(adni).exists():
        rep = json.loads(Path(adni).read_text())
        lines.append("-- ADNI: first shared scores' shares of the balanced variance: "
                     + " ".join(f"{x:.2f}" for x in rep["share"][:3]))
        for set_name in RA.SETS:
            entry = rep["sets"].get(set_name)
            if not entry:
                continue
            n = RA.describe_step_a(f"{set_name} (k = {K_PRIMARY})", entry["step_a"], lines)
            if set_name in RA.GATED:
                label = "rule A158" if ruled else "A158 (described)"
                lines.append(f"{label} ({set_name}): {n} pieces: {RA.outcome_a(n)}")
            for k, row in entry.get("ladder", {}).items():
                lines.append(f"   {'k = ' + k if k != 'stage156' else 'stage 156':10s} {len(row['pieces'])} pieces: "
                             + " | ".join(" + ".join(p) for p in row["pieces"]))
            best = best_crops(entry["step_a"])
            lines.append("   best crop per group at k = 1: " + "; ".join(f"{g} {c} {x:+.2f}" for g, (c, x) in best.items()))
            if "ceiling" in entry:
                res = RA.describe_codes(set_name, entry, lines)
                if res:
                    RA.describe_c(entry, res[1], lines)
            if "D" in entry:
                RA.describe_d(entry["D"], lines, "part D on ADNI (ANAT; stage 156's D1-D3)", True, adni=True)
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("control")
    c.add_argument("out", type=Path)
    c.add_argument("--jobs", type=int, default=6)
    s = sub.add_parser("score")
    s.add_argument("out", type=Path)
    s.add_argument("work156", type=Path)
    s.add_argument("work", type=Path)
    s.add_argument("--jobs", type=int, default=16)
    r = sub.add_parser("rules")
    r.add_argument("--adni", type=Path)
    r.add_argument("--control", type=Path)
    r.add_argument("--summary", type=Path)
    a = p.parse_args()
    if a.cmd == "control":
        control(a.out, a.jobs)
    elif a.cmd == "score":
        score(a.out, a.work156, a.work, a.jobs)
    else:
        rules(a.adni, a.control, a.summary)


if __name__ == "__main__":
    main()
