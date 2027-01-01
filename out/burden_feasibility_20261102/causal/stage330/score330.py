"""Stage 330's scorer (rules: causal/stage330/NOTES.md, written 23 Dec before any run or code).

    python score330.py join ADNI                                # cluster: each arm's regional codes side by side
    python score330.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV      # cluster: a share of the reads
    python score330.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV       # cluster: the rest, the report
    python score330.py rules SCORE.json [--summary TXT]         # PC

The codes hold one row per person and stay on the cluster. OUT.json holds aggregates only. Reused unchanged: stage 317's
reader (stage 305's people, tables and kernels, one kernel per region, finished reads kept so a new pod goes on) and stage
305's joins and summary. New here: this stage's joins, the 512-number form of the 64 regions, and the rules.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np

import plain317 as Q
import score305 as P

SEEDS, SPLITS, TABLES, ER, RS = P.SEEDS, P.SPLITS, P.TABLES, P.ER, P.RS
ARMS = {"F16": 16, "F64": 64, "B16": 16, "B64": 64}
UNITS, TOP, LAST = 32, 8, 20000
STEPS = tuple(range(0, LAST + 1, 2000))
RUN = "adni_n4_192_{arm}_{region}_codebatch_predict0_c32_20k_j3_aeenc_scanonly_s{s}"
R1, R1_STOPS = "R1", {42: 16, 1: 10, 2: 12}  # stage 290's stopping points, thousands of steps
R1_STOP = "stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{s}_step{k}k.npz"
IMAGE = "stage317/codes/image_s0.npz"
NAMES = {"F16": "1 mm, 16 regions", "B16": "1 mm blurred to 2 mm detail, 16 regions", "F64": "1 mm, 64 regions, 2,048 numbers",
         "B64": "blurred, 64 regions, 2,048 numbers", "F64at512": "1 mm, 64 regions, 512 numbers", "B64at512": "blurred, 64 regions, 512 numbers",
         ER: "2 mm, 16 regions (stage 305)", R1: "1 mm, whole brain (stage 290)", RS: "2 mm, whole brain (R_stop)",
         "U16": "16 regions, untrained", "U64": "64 regions, untrained"}
SIDES = tuple(NAMES)
DIFFS = (("F16", "B16"), ("F64", "B64"), ("F64at512", "B64at512"), ("F64", "F16"), ("F64at512", "F16"), ("B64", "B16"), ("B64at512", "B16"),
         ("B16", ER), ("F16", ER), ("F64", ER), ("F64at512", ER), ("F16", R1), (R1, RS), (ER, RS), ("F16", "U16"), ("F64", "U64"))
KINDS = {"cortical thickness": "TA", "cortical area": "SA", "cortical volume": "CV", "other volumes": "SV"}
GATE, READABLE, TOL = Q.GATE, Q.READABLE, Q.TOL  # stage 305's ER and R_stop with this reader
LEAD, SAME = 0.01, 0.02
LATE = 0.5  # an arm is unfinished if more than this share of its regions had their lowest held-out loss at the last step


# --- the joined codes (cluster) --------------------------------------------------------------------------------------


def region_codes(adni, arm, seed):
    """One arm and seed's stopping points and what is missing (gate T): every region's curve holds all evaluations and
    names a stop, and its exports at the stop, step 20,000 and untrained exist."""
    root, stops, missing = Path(adni) / "stage330", {}, []
    for region in (f"g{i:02d}" for i in range(ARMS[arm])):
        curve = root / "curves" / f"{arm}_{region}_s{seed}.json"
        if not curve.exists():
            missing.append(f"{region}: no curve")
            continue
        c = json.loads(curve.read_text())
        best = min((r["heldout_loss"], r["step"]) for r in c["curve"] if r["step"] > 0)[1]
        if tuple(r["step"] for r in c["curve"]) != STEPS or best != c["stop"] or (c["arm"], c["region"], c["seed"]) != (arm, region, seed):
            missing.append(f"{region}: its curve is not whole or names another stop")
            continue
        stops[region] = best
        missing += [f"{region}: no export at step {k}" for k in (best, LAST, 0) if not export_file(adni, arm, region, seed, k).exists()]
    return stops, missing


def export_file(adni, arm, region, seed, step):
    return Path(adni) / "stage330" / "exports" / f"{RUN.format(arm=arm, region=region, s=seed)}_step{step:05d}.npz"


def joined(adni, arm, seed, steps, ids):
    """The arm's regions side by side at `steps`; each holds R_stop's people in R_stop's order (P.side_by_side)."""
    parts = []
    for region, step in steps.items():
        path = export_file(adni, arm, region, seed, step)
        code, theirs, meta = P.export_of(path)
        if meta["step"] != step or f"_{arm}_{region}_" not in meta["run"] or code["train"].shape[2] != UNITS or not meta["bank"].endswith("bank_n4_192"):
            raise SystemExit(f"gate T: {path.name} records step {meta['step']}, run {meta['run']}, {code['train'].shape[2]} units, {meta['bank']}")
        parts.append((path.name, code, theirs))
    return P.side_by_side(parts, ids)


def at_512(code, k=TOP):
    """Each region's units as its top k principal components (per view, units standardized, fitted on the training people),
    turned by a Hadamard matrix: the reader scales every column, and equal columns keep the components' natural proportions."""
    from scipy.linalg import hadamard

    turn, blocks = (hadamard(k) / np.sqrt(k)).astype(np.float32), []
    for i in range(0, code["train"].shape[2], UNITS):
        top = P.components({s: x[:, :, i : i + UNITS] for s, x in code.items()}, k)
        blocks.append({s: x @ turn for s, x in top.items()})
    return {s: np.concatenate([b[s] for b in blocks], axis=2) for s in SPLITS}


def join(adni):
    adni = Path(adni)
    folder = adni / "stage330" / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npz"):  # an arm that lost a region since must not be read from an earlier join
        old.unlink()
    ids = P.export_of(adni / P.R_STOP.format(s=SEEDS[0], k=P.R_STOPS[SEEDS[0]] // 1000))[1]
    report = {}

    def put(label, code, parts):
        new = folder / f"{label}.new.npz"
        np.savez(new, **{f"code_{s}": code[s] for s in SPLITS}, **{f"ids_{s}": ids[s] for s in SPLITS}, meta=json.dumps({"parts": parts}))
        os.replace(new, folder / f"{label}.npz")

    for arm, count in ARMS.items():
        for s in SEEDS:
            if not list((adni / "stage330" / "curves").glob(f"{arm}_g*_s{s}.json")):
                continue  # not trained in this round
            stops, missing = region_codes(adni, arm, s)
            report[f"{arm}_s{s}"] = {"stops": stops, "missing": missing}
            print(f"{arm} seed {s}: {len(stops)} of {count} regions; missing {missing or 'nothing'}", flush=True)
            if missing:
                continue
            code = joined(adni, arm, s, stops, ids)
            put(f"{arm}_s{s}", code, [UNITS] * count)
            if count == 64:
                put(f"{arm}at512_s{s}", at_512(code), [TOP] * count)
            if arm[0] == "F":
                put(f"U{count}_s{s}", joined(adni, arm, s, dict.fromkeys(stops, 0), ids), [UNITS] * count)
    (adni / "stage330" / "joined.json").write_text(json.dumps(report, indent=1))
    print("JOINED", len(list(folder.glob("*_s*.npz"))), "codes of", len(ids["train"]), "training people", flush=True)


def codes_of(adni):
    """label -> (file, None, the widths of its regions), as stage 317's reader takes them."""
    adni, out = Path(adni), {"image_s0": (Path(adni) / IMAGE, None, [])}
    for s in SEEDS:
        out[f"{ER}_s{s}"] = (adni / "stage305" / "joined" / f"{ER}_s{s}.npz", None, [UNITS] * 16)
        out[f"{RS}_s{s}"] = (adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), None, [UNITS] * 16)
        out[f"{R1}_s{s}"] = (adni / R1_STOP.format(s=s, k=R1_STOPS[s]), None, [UNITS] * 16)
    for path in sorted((adni / "stage330" / "joined").glob("*_s*.npz")):
        with np.load(path) as d:
            out[path.stem] = (path, None, json.loads(str(d["meta"]))["parts"])
    return out


# --- the reads (cluster) ---------------------------------------------------------------------------------------------


class Reader(Q.Reader):
    """Stage 317's reader on this stage's codes; its finished reads are kept in this stage's folder."""

    def __init__(self, a):
        Q.codes_of = codes_of
        super().__init__(a)
        self.folder = Path(a.adni) / "stage330" / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in Q.share_out(reader.codes, parts)[part]:
        _, new = reader.read(label)
        print(f"  {label}: {'read' if new else 'kept'}", flush=True)
    print("READ", a.part, flush=True)


def score(out, a):
    import width as W

    reader, late = Reader(a), []
    res, share = {"r2h": {}, "r2": {}, "boot": {}}, {}
    for label in reader.codes:
        got, new = reader.read(label)
        late += [label] * new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
        if got["share"]:
            share[label] = got["share"][0] / got["share"][1]
    m, image = len(reader.names), res["r2"]["image_s0"]
    P.DIFFS = DIFFS
    root = Path(a.adni) / "stage330"
    report = {"people": reader.people, "names": reader.names, "late": late, "share": share, "joined": json.loads((root / "joined.json").read_text()),
              "curves": {f.stem: json.loads(f.read_text()) for f in sorted((root / "curves").glob("*.json"))}, "tables": {}}
    for t, table in enumerate(TABLES):
        c = np.arange(t * m, (t + 1) * m)
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        sets = {"all": readable, **{k: np.array([j for j in readable if reader.names[j].endswith(end)], dtype=int) for k, end in KINDS.items()},
                **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        sides = {k: v for k, v in res["r2h"].items() if k != "image_s0"}
        block, each = P.summarise({"r2h": sides, "boot": res["boot"]}, SIDES, c, sets)
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({len(late)} codes read here, {len(reader.codes) - len(late)} before)", flush=True)


# --- the rules (PC) --------------------------------------------------------------------------------------------------


def word(d):
    """One comparison in one table."""
    if d["point"] >= LEAD and d["lo"] > 0:
        return "more"
    if d["point"] <= -LEAD and d["hi"] < 0:
        return "less"
    if abs(d["point"]) < LEAD and -SAME < d["lo"] and d["hi"] < SAME:
        return "the same"
    return "cannot tell"


def both_tables(words):
    if "more" in words:
        return "mixed" if "less" in words else "reads more"
    if "less" in words:
        return "reads less"
    return "the same" if set(words) == {"the same"} else "cannot tell"


def compare(sc, x, y):
    """x against y: each table's difference and word, and the reading over both; None if one of them was not read."""
    d = [sc["tables"][t]["sides"]["all"]["diffs"].get(f"{x}-{y}") for t in TABLES]
    if None in d:
        return None
    words = [word(v) for v in d]
    return {"tables": {t: {**v, "word": w} for t, v, w in zip(TABLES, d, words)}, "reading": both_tables(words)}


def region_size(everything, at512):
    """Question 2 from its two comparisons, with all 2,048 numbers and with 512."""
    if everything != "reads more":
        return "no gain from smaller regions: keep 16"
    return "smaller regions" if at512 == "reads more" else "more numbers, not better ones: keep 16"


def three_copies(sc, code):
    """Second round: in a table that says more, is every copy of the code above every copy of the 2 mm regional code?"""
    out = {}
    for t in TABLES:
        m = sc["tables"][t]["sides"]["all"]["M"]
        ours, theirs = (list(m[x]["seeds"].values()) for x in (code, ER))
        if len(ours) == 3 and word(sc["tables"][t]["sides"]["all"]["diffs"][f"{code}-{ER}"]) == "more":
            out[t] = min(ours) > max(theirs)
    return out


def gates(sc):
    """(problems of gate R, the arms that pass gate T, those that do not)."""
    problems = []
    for side, tables in GATE.items():
        for t, m in tables.items():
            have = sc["tables"][t]["sides"]["all"]["M"].get(side, {}).get("point", float("nan"))
            if not abs(have - m) <= TOL:
                problems.append(f"{NAMES[side]}, {t}: {have:.6f}, wanted {m:.6f}")
    problems += [f"{t}: {len(sc['tables'][t]['readable'])} measures, wanted {n}" for t, n in READABLE.items() if len(sc["tables"][t]["readable"]) != n]
    return problems, [k for k, v in sc["joined"].items() if not v["missing"]], {k: v["missing"] for k, v in sc["joined"].items() if v["missing"]}


def unfinished(sc, whole):
    """{arm and seed: how many of its regions stop at the last step}, for the arms where that is more than half."""
    late = {k: [stop == LAST for stop in sc["joined"][k]["stops"].values()] for k in whole}
    return {k: f"{sum(v)} of {len(v)}" for k, v in late.items() if v and sum(v) > LATE * len(v)}


def answers(sc):
    pair = {k: compare(sc, *k.split("-")) for k in ("F16-B16", "F64-B64", "F64-F16", "F64at512-F16", f"B16-{ER}", f"F16-{ER}", f"F64at512-{ER}", f"F64-{ER}")}
    said = {k: v and v["reading"] for k, v in pair.items()}
    size = None if None in (said["F64-F16"], said["F64at512-F16"]) else region_size(said["F64-F16"], said["F64at512-F16"])
    code = None if size is None else "F64at512" if size == "smaller regions" else "F16"
    return pair, {"detail at 16 regions": said["F16-B16"], "detail at 64 regions": said["F64-B64"], "region size": size,
                  "closer look": said[f"B16-{ER}"], "chosen": code, "against 2 mm": code and said[f"{code}-{ER}"]}


def rules(path, summary=None):
    sc, show = json.loads(Path(path).read_text()), P.fmt
    problems, whole, broken = gates(sc)
    lines = ["== Stage 330: regional networks on the 1 mm ADNI scans", f"gate R: {'passes' if not problems else 'FAILS: ' + '; '.join(problems)}",
             f"gate T: whole {', '.join(whole) or 'none'}" + "".join(f"; {k} NOT READ, lacks {'; '.join(v[:4])}" for k, v in broken.items())]
    verdict = None
    if problems:
        lines.append("NOT READ: a gate fails")
    else:
        pair, verdict = answers(sc)
        asked = {"1. Fine detail, 16 regions": ("F16-B16",), "   Fine detail, 64 regions": ("F64-B64",), "2. Smaller regions, all 2,048 numbers": ("F64-F16",),
                 "   Smaller regions, 512 numbers": ("F64at512-F16",), "3. The closer look by itself": (f"B16-{ER}",)}
        if verdict["chosen"]:
            asked[f"4. The chosen code ({NAMES[verdict['chosen']]}) against 2 mm by region"] = (f"{verdict['chosen']}-{ER}",)
        lines.append("VERDICT")
        for question, (k,) in asked.items():
            lines.append(f"  {question}: {pair[k]['reading'] if pair[k] else 'not read'}")
            lines += [f"     {t}: {show(d)}: {d['word']}" for t, d in (pair[k]["tables"].items() if pair[k] else ())]
        lines.append(f"  Region size: {verdict['region size'] or 'not read'}")
        lines += [f"  UNFINISHED: {k}, {n} regions still improved at the last step: its reading is a lower bound" for k, n in unfinished(sc, whole).items()]
        if verdict["against 2 mm"] == "reads more":
            stands = three_copies(sc, verdict["chosen"])
            lines.append("  Second round: " + (f"it {'stands' if any(stands.values()) else 'does not stand'} with three copies ({stands})" if stands
                                                else "two more copies of the chosen code"))
        elif verdict["chosen"]:
            lines.append("  Second round: none; 2 mm stays the default for regions")
        for t in TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
                lines += [f"   {m['point']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]  {NAMES[x]}" + (f"; copies {', '.join(f'{v:.3f}' for v in m['seeds'].values())}" if len(m["seeds"]) > 1 else "")
                          for x, m in block["M"].items()]
                lines += [f"   {show(v)}  {NAMES[k.split('-')[0]]} minus {NAMES[k.split('-')[1]]}" for k, v in block["diffs"].items()]
        lines.append("-- each arm's runs: mean held-out matching loss by thousands of steps; how many stop at each")
        for name in whole:
            arm, s = name.split("_s")
            rows = [c for c in sc["curves"].values() if (c["arm"], c["seed"]) == (arm, int(s))]
            loss = np.mean([[r["heldout_loss"] for r in c["curve"]] for c in rows], axis=0)
            stops = [c["stop"] // 1000 for c in rows]
            lines.append(f"   {name}: " + ", ".join(f"{k // 1000}: {v:.3f}" for k, v in zip(STEPS, loss)) + "; stops " + ", ".join(f"{k}: {stops.count(k)}" for k in sorted(set(stops))))
            rank = [v for c in rows for r in c["curve"] if r["step"] == c["stop"] for v in r["effective_rank"].values()]
            lines.append(f"      effective rank at the stop, of {UNITS}: {np.mean(rank):.1f} ({min(rank):.1f} to {max(rank):.1f}); 2 mm by region had 19.2 (13.6 to 22.8)")
        slow = [k for k, r in sc["curves"].items() if not r["training_loss"]["first"] or not r["training_loss"]["last"]
                or r["training_loss"]["last"] > r["training_loss"]["first"] / 2]
        lines.append(f"-- runs whose training loss did not halve: {', '.join(slow) or 'none'}")
        lines.append("-- share of fits that chose a kernel per region: " + ", ".join(f"{k} {v:.2f}" for k, v in sc["share"].items()))
    text = "\n".join(lines)
    print(text)
    if summary:
        Path(summary).write_text(text + "\n")
    return verdict


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("join", "read", "score", "rules"))
    p.add_argument("paths", nargs="+")
    p.add_argument("--part", default="0/1")
    for name in ("--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(name)
    a = p.parse_args()
    if a.what == "join":
        join(a.paths[0])
    elif a.what == "rules":
        rules(a.paths[0], a.summary)
    else:
        a.adni = a.paths[-1]
        read(a) if a.what == "read" else score(a.paths[0], a)


if __name__ == "__main__":
    main()
