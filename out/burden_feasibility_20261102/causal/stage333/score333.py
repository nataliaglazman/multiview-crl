"""Stage 333's scorer (rules: causal/stage333/NOTES.md, written before this code and any run).

    python score333.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV      # cluster: a share of the reads
    python score333.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV       # cluster: the rest, the report
    python score333.py rules SCORE.json [--summary TXT]                                         # PC

Three whole-brain networks, three copies each, read where training stops and at step 20,000: R (2 mm, shifts up to 6 mm), S (2 mm,
shifts up to 3 mm, new) and R1 (1 mm, shifts up to 3 mm). The codes hold one row per person and stay on the cluster; OUT.json holds
totals only. Reused unchanged: stage 330's reader, measures and words, stage 288's memorisation and agreement between copies.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score330 as S

P, SEEDS = S.P, S.P.SEEDS
R, NEW, ONE = "C512", "S512", "F512"  # a letter and the units: stage 288's functions read the width from the name
READINGS = {"where training stops": "", "at step 20,000": "at20"}
ARMS = {R: "R, 2 mm, moves up to 6 mm", NEW: "S, 2 mm, moves up to 3 mm (new)", ONE: "R1, 1 mm, moves up to 3 mm"}
NAMES = {f"{arm}{end}": f"{name}, {when}" for when, end in READINGS.items() for arm, name in ARMS.items()}
PAIRS = tuple((f"{x}{end}", f"{y}{end}") for end in READINGS.values() for x, y in ((NEW, R), (ONE, NEW), (ONE, R)))
RUN = "adni_n4_96_codebatch_predict0_c512_20k_j1p5_aeenc_scanonly_s{s}"
ONE_AT20 = "stage276/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step20k.npz"
GATE = {R: S.GATE[S.RS], ONE: {"whole": 0.303997, "own": 0.257706}}  # stage 330, second round
CELLS = tuple((t, end) for end in READINGS.values() for t in S.TABLES)
SHARES = {"the lead": CELLS, **{when: tuple(c for c in CELLS if c[1] == end) for when, end in READINGS.items()},
          "all measures": tuple(c for c in CELLS if c[0] == "whole"), "own parts": tuple(c for c in CELLS if c[0] == "own")}
THIRD, DROP = 1 / 3, 0.08  # rule 1; stage 188's margin for memorisation
LOSS, LOSS_SHARE, START = 0.005, 0.02, 0.002  # gate P


# --- the codes and the reads (cluster) -------------------------------------------------------------------------------


def export_file(adni, seed, step):
    return Path(adni) / "stage333" / "exports" / f"{RUN.format(s=seed)}_step{step:05d}.npz"


def runs_of(adni):
    """S's stopping points and what is missing (gate T): a whole curve that names its stop, and both exports."""
    stops, missing = {}, []
    for s in SEEDS:
        curve = Path(adni) / "stage333" / "curves" / f"s{s}.json"
        if not curve.exists():
            missing.append(f"seed {s}: no curve")
            continue
        c = json.loads(curve.read_text())
        best = min((r["heldout_loss"], r["step"]) for r in c["curve"] if r["step"] > 0)[1]
        if tuple(r["step"] for r in c["curve"]) != S.STEPS or (best, s) != (c["stop"], c["seed"]):
            missing.append(f"seed {s}: its curve is not whole or names another stop")
            continue
        stops[s] = best
        for step in sorted({best, S.LAST}):
            path = export_file(adni, s, step)
            if not path.exists():
                missing.append(f"seed {s}: no export at step {step}")
                continue
            code, _, meta = P.export_of(path)
            if (meta["step"], meta["run"], code["train"].shape[2]) != (step, path.stem, 512) or not meta["bank"].endswith("bank_n4_96"):
                missing.append(f"seed {s}: {path.name} records step {meta['step']}, run {meta['run']}, {meta['bank']}")
    return stops, missing


def codes_of(adni):
    """label -> (file, None, 16 blocks of 32 units), as stage 330 read the whole-brain codes."""
    adni, parts = Path(adni), [S.UNITS] * 16
    stops, missing = runs_of(adni)
    if missing:
        raise SystemExit("gate T: " + "; ".join(missing))
    out = {"image_s0": (adni / S.IMAGE, None, [])}
    for s in SEEDS:
        files = {R: P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), f"{R}at20": P.R_STOP.format(s=s, k=20), ONE: S.R1_STOP.format(s=s, k=S.R1_STOPS[s]),
                 f"{ONE}at20": ONE_AT20.format(s=s), NEW: export_file(adni, s, stops[s]), f"{NEW}at20": export_file(adni, s, S.LAST)}
        out.update({f"{side}_s{s}": (f if side.startswith(NEW) else adni / f, None, parts) for side, f in files.items()})
    return out


class Reader(S.Q.Reader):
    """Stage 317's reader on these codes; its finished reads are kept in this stage's folder."""

    def __init__(self, a):
        S.Q.codes_of = codes_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage333" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in S.Q.share_out(reader.codes, parts)[part]:
        print(f"  {label}: {'read' if reader.read(label)[1] else 'kept'}", flush=True)
    print("READ", a.part, flush=True)


def levels(res, columns):
    """{(side, table, end)}: M (the copies' median per measure, then the mean over measures), each copy's own M, and M on
    each resample of people with three copies drawn again, the same three in every arm."""
    import core281 as C

    out, draws = {}, None
    for side in NAMES:
        labs = [f"{side}_s{s}" for s in SEEDS]
        each = np.array([np.mean([res["r2h"][x][v]["kernel"] for v in C.VIEWS], axis=0) for x in labs])  # (copies, columns)
        boot = np.array([np.mean([res["boot"][(x, v)] for v in C.VIEWS], axis=0) for x in labs])  # (copies, resamples, columns)
        if draws is None:
            draws = np.random.default_rng(333).integers(0, len(SEEDS), (boot.shape[1], len(SEEDS)))
        again = boot[draws, np.arange(boot.shape[1])[:, None]]  # (resamples, copies, columns)
        for t, c in columns.items():
            out[side, t] = {"M": np.median(each[:, c], axis=0).mean(), "again": np.median(again[:, :, c], axis=1).mean(1),
                            **{str(s): x[c].mean() for s, x in zip(SEEDS, each)}}
    return out


def share(m, cells):
    """Rule 1's number: (S - R) / (R1 - R), both differences averaged over `cells` (a table at a reading)."""
    def of(key):
        moves, lead = (np.mean([m[x + end, t][key] - m[R + end, t][key] for t, end in cells], axis=0) for x in (NEW, ONE))
        return moves / lead, moves, lead

    point, samples = of("M"), of("again")
    return {**P.interval(point[0], samples[0]), "moves": P.interval(point[1], samples[1]), "whole lead": P.interval(point[2], samples[2]),
            "copies": {str(s): float(of(str(s))[0]) for s in SEEDS}}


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
    curves = {f"{arm}_s{s}": adni / f for s in SEEDS for arm, f in ((NEW, f"stage333/curves/s{s}.json"), (R, f"stage272/curves/R_s{s}.json"), (ONE, f"stage290/curves/R1_s{s}.json"))}
    report = {"people": reader.people, "names": reader.names, "late": late, "stops": {str(k): v for k, v in runs_of(adni)[0].items()},
              "repeat": {str(s): json.loads((adni / "stage333" / f"repeat_s{s}.json").read_text()) for s in SEEDS},
              "curves": {k: json.loads(f.read_text()) for k, f in curves.items()}, "tables": {}}
    for t, table in enumerate(S.TABLES):
        c = np.arange(t * m, (t + 1) * m)
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        columns[table] = c[readable]
        sets = {"all": readable, **{k: np.array([j for j in readable if reader.names[j].endswith(end)], dtype=int) for k, end in S.KINDS.items()},
                **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        block, each = P.summarise({"r2h": {k: v for k, v in res["r2h"].items() if k != "image_s0"}, "boot": res["boot"]}, tuple(NAMES), c, sets)
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    m_of = levels(res, columns)
    report["shares"] = {name: share(m_of, cells) for name, cells in SHARES.items()}
    print(f"share of the lead that the moves give: {report['shares']['the lead']['point']:.2f}", flush=True)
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
    """Rule 1: (the answer, whether it is sure)."""
    if x["point"] >= 2 * THIRD:
        return "mostly the smaller moves", x["lo"] > THIRD
    if x["point"] <= THIRD:
        return "mostly the 1 mm scans", x["hi"] < 2 * THIRD
    return "both, about half each", x["lo"] > 0 and x["hi"] < 1


def median_drop(sc, side):
    return float(np.median([r["own"]["drop"] for r in sc["memorisation"][side].values()]))


def advice(reads, more):
    """Rule 2, from S against R where training stops (stage 330's words) and the rise of the median drop."""
    if reads == "reads more":
        return "new 2 mm whole-brain networks get --jitter 1.5" + (f", though they memorise more (median drop {more:+.3f})" if more >= DROP else "")
    return "keep --jitter 3" if reads == "reads less" else "no reason to change"


def gates(sc):
    problems = []
    for side, tables in GATE.items():
        for t, m in tables.items():
            have = sc["tables"][t]["sides"]["all"]["M"][side]["point"]
            if not abs(have - m) <= S.TOL:
                problems.append(f"R: {NAMES[side]}, {t}: {have:.6f}, wanted {m:.6f}")
    problems += [f"R: {t}: {len(sc['tables'][t]['readable'])} measures, wanted {n}" for t, n in S.READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    for s, x in sc["repeat"].items():
        problems += [f"P: seed {s}, step {k}: the repeat's loss is {new}, R's was {old}" for k, (old, new) in x["losses"].items()
                     if not abs(new - old) <= max(LOSS, LOSS_SHARE * old)]
        a, b = (x["start"][arm]["heldout_loss"] for arm in ("R", "S"))
        if not abs(a - b) <= START:
            problems.append(f"P: seed {s}: before training S's held-out loss is {b:.4f}, R's was {a:.4f}")
    problems += [f"P: seed {s}: no repeat" for s in SEEDS if str(s) not in sc["repeat"]]
    return problems


def rules(path, summary=None):
    sc, show, verdict = json.loads(Path(path).read_text()), P.fmt, None
    problems = gates(sc)
    lines = ["== Stage 333: is the whole-brain 1 mm lead only its smaller moves?",
             f"gates R and P: {'pass' if not problems else 'FAIL: ' + '; '.join(problems[:6])}; gate T: S stops at steps {', '.join(str(sc['stops'][str(s)]) for s in SEEDS)} (seeds 42, 1, 2)"]
    if problems:
        lines.append("NOT READ: a gate fails")
    else:
        lead = sc["shares"]["the lead"]
        said, sure = answer(lead)
        moves, more = S.compare(sc, NEW, R), median_drop(sc, NEW) - median_drop(sc, R)
        verdict = {"answer": said, "sure": bool(sure), "share": lead["point"], "S against R": moves["reading"], "advice": advice(moves["reading"], more)}
        lines += [f"VERDICT, rule 1: {said}{'' if sure else ' (a best guess: its interval reaches too far)'}",
                  f"   the moves give {show(lead)} of the lead; S - R {show(lead['moves'])}, R1 - R {show(lead['whole lead'])}; copies {', '.join(f'{v:.2f}' for v in lead['copies'].values())}",
                  f"VERDICT, rule 2: S against R where training stops: {moves['reading']}; {verdict['advice']}",
                  *(f"   {t}: {show(d)}: {d['word']}" for t, d in moves["tables"].items())]
        if sum(v == S.LAST for v in sc["stops"].values()) >= 2:
            lines.append("   UNFINISHED: at least two copies of S had their lowest held-out loss at the last step: S's reading is a lower bound")
        lines.append("-- described: the share, taken apart")
        lines += [f"   {name}: {show(x)}; copies {', '.join(f'{v:.2f}' for v in x['copies'].values())}" for name, x in sc["shares"].items() if name != "the lead"]
        for t in S.TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
                lines += [f"   {m['point']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]  {NAMES[x]}; copies {', '.join(f'{v:.3f}' for v in m['seeds'].values())}" for x, m in block["M"].items()]
                lines += [f"   {show(v)}  " + " minus ".join(("S" if x.startswith(NEW) else "R" if x.startswith(R) else "R1") for x in k.split("-")) + (" at step 20,000" if k.endswith("at20") else " where training stops")
                          for k, v in block["diffs"].items()]
        lines.append("-- memorisation (own-part drop, stage 188; .027 is noise) and agreement between copies (top 20)")
        for side, rows in sc["memorisation"].items():
            lines.append(f"   {NAMES[side]}: median drop {median_drop(sc, side):.3f} ({', '.join(format(r['own']['drop'], '.3f') for r in rows.values())}); agreement {sc['agreement']['sides'][side]['kernel']['a']['median']:.3f}")
        lines.append("-- held-out matching loss by thousands of steps, mean of three copies")
        for arm, name in ARMS.items():
            runs = [sc["curves"][f"{arm}_s{s}"]["curve"] for s in SEEDS]
            lines.append(f"   {name}: " + ", ".join(f"{r[0]['step'] // 1000}: {np.mean([x['heldout_loss'] for x in r]):.3f}" for r in zip(*runs)))
        rank = [v for s in SEEDS for r in sc["curves"][f"{NEW}_s{s}"]["curve"] if r["step"] == sc["stops"][str(s)] for v in r["effective_rank"].values()]
        slow = [str(s) for s in SEEDS if not (sc["curves"][f"{NEW}_s{s}"]["training_loss"]["last"] or 9e9) <= (sc["curves"][f"{NEW}_s{s}"]["training_loss"]["first"] or 0) / 2]
        lines.append(f"   S: effective rank at the stop {np.mean(rank):.1f}; training loss did not halve: {', '.join(slow) or 'none'}")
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
        rules(a.paths[0], a.summary)
    else:
        a.adni = a.paths[-1]
        read(a) if a.what == "read" else score(a.paths[0], a)


if __name__ == "__main__":
    main()
