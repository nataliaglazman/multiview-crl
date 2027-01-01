"""Stage 334's scorer (rules: causal/stage334/NOTES.md, written before this code and any run).

    python score334.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV      # cluster: a share of the reads
    python score334.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV       # cluster: the rest, the report
    python score334.py rules SCORE.json STAGE333.json [--summary TXT]                           # PC

The 2 mm whole-brain network with four sizes of random shift, three copies each, read where training stops and at step 20,000: R (up to
6 mm), S (3 mm), H (1.5 mm, new) and Z (none, new); beside them R1, the 1 mm network (3 mm). The codes hold one row per person and stay
on the cluster; OUT.json holds totals only. Reused unchanged: stage 333's codes, reader, copies drawn again; stage 330's measures; stage
288's memorisation and agreement between copies.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score333 as X

S, P, SEEDS = X.S, X.P, X.SEEDS
R, OLD, ONE, HALF, NONE = X.R, X.NEW, X.ONE, "H512", "Z512"  # a letter and the units: stage 288's functions read the width from the name
READINGS = {"at step 20,000": "at20", "where training stops": ""}  # the main reading first
ARMS = {R: "R, shifts up to 6 mm", OLD: "S, shifts up to 3 mm", HALF: "H, shifts up to 1.5 mm (new)", NONE: "Z, no shifts (new)", ONE: "R1, 1 mm scans, shifts up to 3 mm"}
SHORT = {R: "R", OLD: "S", HALF: "H", NONE: "Z", ONE: "R1"}
NEW = {HALF: "adni_n4_96_codebatch_predict0_c512_20k_j0p75_aeenc_scanonly_s{s}", NONE: "adni_n4_96_codebatch_predict0_c512_20k_j0_aeenc_scanonly_s{s}"}
NAMES = {f"{arm}{end}": f"{name}, {when}" for when, end in READINGS.items() for arm, name in ARMS.items()}
COMPARED = ((HALF, OLD), (NONE, OLD), (OLD, R), (NONE, HALF), (HALF, ONE), (NONE, ONE))
PAIRS = tuple((f"{x}{end}", f"{y}{end}") for end in READINGS.values() for x, y in COMPARED)
DROP, CLOSE = 0.08, 0.005  # rule 2 (stage 188's margin); rule 3


# --- the codes and the reads (cluster) -------------------------------------------------------------------------------


def export_file(adni, arm, seed, step):
    return Path(adni) / "stage334" / "exports" / f"{NEW[arm].format(s=seed)}_step{step:05d}.npz"


def runs_of(adni):
    """{(arm, seed): stopping point} of H and Z and what is missing (gate T): a whole curve that names its stop, and both exports."""
    stops, missing = {}, []
    for arm in NEW:
        for s in SEEDS:
            curve = Path(adni) / "stage334" / "curves" / f"{SHORT[arm]}_s{s}.json"
            if not curve.exists():
                missing.append(f"{SHORT[arm]} seed {s}: no curve")
                continue
            c = json.loads(curve.read_text())
            best = min((r["heldout_loss"], r["step"]) for r in c["curve"] if r["step"] > 0)[1]
            if tuple(r["step"] for r in c["curve"]) != S.STEPS or (best, s, SHORT[arm]) != (c["stop"], c["seed"], c["arm"]):
                missing.append(f"{SHORT[arm]} seed {s}: its curve is not whole or names another stop")
                continue
            stops[arm, s] = best
            for step in sorted({best, S.LAST}):
                path = export_file(adni, arm, s, step)
                if not path.exists():
                    missing.append(f"{SHORT[arm]} seed {s}: no export at step {step}")
                    continue
                code, _, meta = P.export_of(path)
                if (meta["step"], meta["run"], code["train"].shape[2]) != (step, path.stem, 512) or not meta["bank"].endswith("bank_n4_96"):
                    missing.append(f"{SHORT[arm]} seed {s}: {path.name} records step {meta['step']}, run {meta['run']}, {meta['bank']}")
    return stops, missing


def codes_of(adni):
    """label -> (file, None, 16 blocks of 32 units): stage 333's codes of R, S and R1, then H's and Z's."""
    stops, missing = runs_of(adni)
    if missing:
        raise SystemExit("gate T: " + "; ".join(missing))
    out = X.codes_of(adni)
    for (arm, s), stop in stops.items():
        out[f"{arm}_s{s}"] = (export_file(adni, arm, s, stop), None, [S.UNITS] * 16)
        out[f"{arm}at20_s{s}"] = (export_file(adni, arm, s, S.LAST), None, [S.UNITS] * 16)
    return out


class Reader(S.Q.Reader):
    """Stage 317's reader on these codes; its finished reads are kept in this stage's folder."""

    def __init__(self, a):
        S.Q.codes_of = codes_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage334" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in S.Q.share_out(reader.codes, parts)[part]:
        print(f"  {label}: {'read' if reader.read(label)[1] else 'kept'}", flush=True)
    print("READ", a.part, flush=True)


def against(m, x, y, end):
    """x minus y at one reading, the mean of both tables: people and copies drawn again, and each seed's own difference."""
    def of(key):
        return np.mean([m[x + end, t][key] - m[y + end, t][key] for t in S.TABLES], axis=0)

    return {**P.interval(of("M"), of("again")), "copies": {str(s): float(of(str(s))) for s in SEEDS}}


def score(out, a):
    import score288 as M
    import seeds260
    import width as W

    reader, late, adni = Reader(a), [], Path(a.adni)
    res = {"r2h": {}, "r2": {}, "boot": {}}
    for label in reader.codes:
        got, new = reader.read(label)
        late += [label] * new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
    m, image = len(reader.names), res["r2"]["image_s0"]
    P.DIFFS, columns = PAIRS, {}
    stops, _ = runs_of(adni)
    runs = {f"{SHORT[arm]}_s{s}": adni / "stage334" for arm, s in stops}
    report = {"people": reader.people, "names": reader.names, "late": late, "stops": {f"{SHORT[arm]}_s{s}": k for (arm, s), k in stops.items()},
              "repeat": {k: json.loads((f / f"repeat_{k}.json").read_text()) for k, f in runs.items()},
              "curves": {k: json.loads((f / "curves" / f"{k}.json").read_text()) for k, f in runs.items()}, "tables": {}}
    for t, table in enumerate(S.TABLES):
        c = np.arange(t * m, (t + 1) * m)
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        columns[table] = c[readable]
        sets = {"all": readable, **{k: np.array([j for j in readable if reader.names[j].endswith(end)], dtype=int) for k, end in S.KINDS.items()},
                **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        block, each = P.summarise({"r2h": {k: v for k, v in res["r2h"].items() if k != "image_s0"}, "boot": res["boot"]}, tuple(NAMES), c, sets)
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    X.NAMES = NAMES  # stage 333's levels goes over these; its copies are drawn again as there
    m_of = X.levels(res, columns)
    report["against"] = {f"{SHORT[x]}-{SHORT[y]}": {when: against(m_of, x, y, end) for when, end in READINGS.items()} for x, y in COMPARED}
    print("against S at step 20,000: " + ", ".join(f"{SHORT[x]} {report['against'][f'{SHORT[x]}-S']['at step 20,000']['point']:+.3f}" for x in NEW), flush=True)
    codes, _, (n_train, n_new) = seeds260.load({k: str(v[0]) for k, v in reader.codes.items() if k != "image_s0"})
    M.MEMORISED = M.AGREEING = tuple(NAMES)
    M.CELLS = PAIRS
    report["memorisation"] = {side: {str(s): r for s, r in rows.items()} for side, rows in M.memorised(codes, n_train).items()}
    report["agreement"], _ = M.agreement(codes, n_train)
    report["split"] = {"train": n_train, "new": n_new}
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({len(late)} codes read here, {len(reader.codes) - len(late)} before)", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def answer(x):
    return "better" if x["lo"] > 0 else "worse" if x["hi"] < 0 else "no clear difference"


def disagree(main, stop):
    """The interval where training stops lies wholly on the other side of zero."""
    return answer(stop) != "no clear difference" and (stop["point"] > 0) != (main["point"] > 0)


def median_drop(sc, side):
    return float(np.median([r["own"]["drop"] for r in sc["memorisation"][side].values()]))


def memory(more):
    return "memorises more" if more >= DROP else "memorises less" if more <= -DROP else "memorises about the same"


def advice(said, gain):
    """Rule 3: the arm to use, from rule 1's answers and the differences to S at step 20,000."""
    good = [x for x in NEW if said[x] == "better"]
    if len(good) == 2:
        return NONE if gain[NONE] - gain[HALF] > CLOSE else HALF
    return good[0] if good else OLD


def gates(sc, old):
    problems = []
    for side in [f"{x}{end}" for x in (R, OLD, ONE) for end in READINGS.values()]:
        for t in S.TABLES:
            have, want = (r["tables"][t]["sides"]["all"]["M"][side]["point"] for r in (sc, old))
            if not abs(have - want) <= S.TOL:
                problems.append(f"R: {NAMES[side]}, {t}: {have:.6f}, stage 333 had {want:.6f}")
        have, want = (median_drop(r, side) for r in (sc, old))
        if not abs(have - want) <= S.TOL:
            problems.append(f"R: {NAMES[side]}: median drop {have:.6f}, stage 333 had {want:.6f}")
    problems += [f"R: {t}: {len(sc['tables'][t]['readable'])} measures, wanted {n}" for t, n in S.READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    for k in [f"{SHORT[x]}_s{s}" for x in NEW for s in SEEDS]:
        x = sc["repeat"].get(k)
        if x is None:
            problems.append(f"P: {k}: no repeat")
            continue
        near = {step: max(X.LOSS, X.LOSS_SHARE * s) for step, (s, _, _) in x["losses"].items()}
        problems += [f"P: {k}, step {step}: the repeat's loss is {again}, S's was {s}" for step, (s, again, _) in x["losses"].items() if not abs(again - s) <= near[step]]
        if all(abs(own - s) <= near[step] for step, (s, _, own) in x["losses"].items()):
            problems.append(f"P: {k}: its first losses are S's: its shifts did not change")
        a, b = (x["start"][arm]["heldout_loss"] for arm in ("S", "new"))
        if not abs(a - b) <= X.START:
            problems.append(f"P: {k}: before training its held-out loss is {b:.4f}, S's was {a:.4f}")
    return problems


def rules(path, before, summary=None):
    sc, old, show, verdict = json.loads(Path(path).read_text()), json.loads(Path(before).read_text()), P.fmt, None
    problems = gates(sc, old)
    lines = ["== Stage 334: are still smaller random shifts better, and do they cost memorisation?",
             f"gates R and P: {'pass' if not problems else 'FAIL: ' + '; '.join(problems[:6])}; gate T: stops " + ", ".join(f"{k} {v}" for k, v in sc["stops"].items())]
    if problems:
        lines.append("NOT READ: a gate fails")
    else:
        (main, main_end), (late, late_end) = READINGS.items()
        verdict = {"answers": {}, "memorisation": {}}
        gain = {x: sc["against"][f"{SHORT[x]}-S"][main]["point"] for x in NEW}
        for x in NEW:
            d, e = (sc["against"][f"{SHORT[x]}-S"][when] for when in (main, late))
            verdict["answers"][SHORT[x]] = said = answer(d)
            lines += [f"VERDICT, rule 1, {ARMS[x]}: {said}" + (" (the two readings disagree)" if disagree(d, e) else ""),
                      f"   against S {main}: {show(d)}; copies {', '.join(f'{v:+.3f}' for v in d['copies'].values())}",
                      f"   against S {late}: {show(e)}: {answer(e)}; copies {', '.join(f'{v:+.3f}' for v in e['copies'].values())}"]
        for x in NEW:
            words = {}
            for when, end in READINGS.items():
                have, base = median_drop(sc, x + end), median_drop(sc, OLD + end)
                words[when] = memory(have - base)
                lines.append(f"VERDICT, rule 2, {ARMS[x]}, {when}: {words[when]} (median drop {have:.3f}, S {base:.3f})")
            hurts = "memorises more" in words.values() and verdict["answers"][SHORT[x]] == "worse"
            verdict["memorisation"][SHORT[x]] = words
            lines.append(f"   does it hurt: {'yes, it memorises more and reads worse' if hurts else 'no: it does not both memorise more and read worse'}")
        use = advice({x: verdict["answers"][SHORT[x]] for x in NEW}, gain)
        verdict["use"] = SHORT[use]
        also = "" if use == OLD or "memorises more" not in verdict["memorisation"][SHORT[use]].values() else ", though it memorises more"
        lines.append(f"VERDICT, rule 3: use {ARMS[use]}{also}")
        lines.append("-- described: the other differences, mean of both tables")
        lines += [f"   {k} {when}: {show(d)}; copies {', '.join(f'{v:+.3f}' for v in d['copies'].values())}" for k, v in sc["against"].items() if k not in ("H-S", "Z-S") for when, d in v.items()]
        for t in S.TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
                lines += [f"   {m['point']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]  {NAMES[x]}; copies {', '.join(f'{v:.3f}' for v in m['seeds'].values())}" for x, m in block["M"].items()]
                lines += [f"   {show(v)}  " + " minus ".join(SHORT[x.replace("at20", "")] for x in k.split("-")) + (f" {main}" if k.endswith(main_end) else f" {late}")
                          for k, v in block["diffs"].items()]
        lines.append("-- memorisation (own-part drop, stage 188; .027 is noise) and agreement between copies (top 20)")
        for side, rows in sc["memorisation"].items():
            lines.append(f"   {NAMES[side]}: median drop {median_drop(sc, side):.3f} ({', '.join(format(r['own']['drop'], '.3f') for r in rows.values())}); agreement {sc['agreement']['sides'][side]['kernel']['a']['median']:.3f}")
        lines.append("-- held-out matching loss by thousands of steps, mean of three copies")
        for x, name in ARMS.items():
            curves = [(sc["curves"][f"{SHORT[x]}_s{s}"] if x in NEW else old["curves"][f"{x}_s{s}"])["curve"] for s in SEEDS]
            lines.append(f"   {name}: " + ", ".join(f"{r[0]['step'] // 1000}: {np.mean([c['heldout_loss'] for c in r]):.3f}" for r in zip(*curves)))
        for x in NEW:
            mine = {s: sc["curves"][f"{SHORT[x]}_s{s}"] for s in SEEDS}
            rank = [v for c in mine.values() for r in c["curve"] if r["step"] == c["stop"] for v in r["effective_rank"].values()]
            slow = [str(s) for s, c in mine.items() if not (c["training_loss"]["last"] or 9e9) <= (c["training_loss"]["first"] or 0) / 2]
            lines.append(f"   {SHORT[x]}: effective rank at the stop {np.mean(rank):.1f}; training loss did not halve: {', '.join(slow) or 'none'}")
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("read", "score", "rules"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--part", default="0/1")
    for name in ("--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    if a.what == "rules":
        rules(*a.paths, a.summary)
    else:
        a.adni = a.paths[-1]
        read(a) if a.what == "read" else score(a.paths[0], a)


if __name__ == "__main__":
    main()
