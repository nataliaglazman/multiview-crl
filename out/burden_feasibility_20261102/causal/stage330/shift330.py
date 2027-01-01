"""Stage 330's shift check (rules: causal/stage330/NOTES.md, "The shift check", written before this code and any of its runs).

    python shift330.py join ADNI                                # cluster: S16's, B16's and F16's regional codes side by side
    python shift330.py read ADNI --part 0/4 --anchors CSV --freesurfer CSV --manifest CSV      # cluster: a share of the reads
    python shift330.py score OUT.json ADNI --anchors CSV --freesurfer CSV --manifest CSV       # cluster: the rest, the report
    python shift330.py rules SCORE.json [--summary TXT]         # PC

S16: stage 305's 2 mm regional networks trained with random shifts of 3 mm instead of 6. Everything stands in a folder of its own,
adni/stage330/shift, and every code is read again there, so this job and the second round's scoring do not meet. Reused
unchanged: stage 305's joins (S16's files are laid out as stage 305's) and this stage's joins, reader and words.
"""

import argparse
import json
from pathlib import Path

import numpy as np

import score330 as S

P, SEED, S16 = S.P, 42, "S16"
RUN = "adni_n4_96_geo16_{p}_codebatch_predict0_c32_20k_j1p5_aeenc_scanonly_s{s}"
NAMES = {S16: "2 mm, 16 regions, shifts of 3 mm (new)", S.ER: "2 mm, 16 regions, shifts of 6 mm (stage 305)",
         "B16": "1 mm blurred to 2 mm detail, closer look, shifts of 3 mm", "F16": "1 mm, closer look, shifts of 3 mm", S.RS: "2 mm, whole brain (R_stop)"}
DIFFS = ((S16, S.ER), ("B16", S16), ("F16", S16), ("B16", S.ER), ("F16", S.ER), (S.ER, S.RS))
FIRST = {"B16": {"whole": 0.344109, "own": 0.302244}, "F16": {"whole": 0.344925, "own": 0.300410}}  # the first round's M


def folder_of(adni):
    return Path(adni) / "stage330" / "shift"


def join(adni):
    adni, root = Path(adni), folder_of(adni)
    folder = root / "joined"
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.npz"):
        old.unlink()
    ids = P.export_of(adni / P.R_STOP.format(s=SEED, k=P.R_STOPS[SEED] // 1000))[1]
    P.RUN = RUN  # stage 305's join reads this check's runs, in this check's folder
    stops, missing = P.parcel_codes(root, SEED)
    if not missing:
        P.save(folder, f"{S16}_s{SEED}", P.joined(root, SEED, stops, ids), ids, {"steps": stops})
    for arm in ("B16", "F16"):
        theirs, lacks = S.region_codes(adni, arm, SEED)
        if lacks:
            raise SystemExit(f"{arm} is not whole: {lacks[:3]}")
        P.save(folder, f"{arm}_s{SEED}", S.joined(adni, arm, SEED, theirs, ids), ids, {"steps": theirs})
    (root / "joined.json").write_text(json.dumps({"stops": stops, "missing": missing}, indent=1))
    print(f"JOINED {len(stops)} of 16 regions; missing {missing or 'nothing'}", flush=True)


def codes_of(adni):
    adni, parts = Path(adni), [S.UNITS] * 16
    out = {"image_s0": (adni / S.IMAGE, None, [])}
    for s in S.SEEDS:
        out[f"{S.ER}_s{s}"] = (adni / "stage305" / "joined" / f"{S.ER}_s{s}.npz", None, parts)
        out[f"{S.RS}_s{s}"] = (adni / P.R_STOP.format(s=s, k=P.R_STOPS[s] // 1000), None, parts)
    return {**out, **{f.stem: (f, None, parts) for f in sorted((folder_of(adni) / "joined").glob("*_s*.npz"))}}


class Reader(S.Q.Reader):
    """Stage 317's reader on these codes; its finished reads are kept in this check's folder."""

    def __init__(self, a):
        S.Q.codes_of = codes_of
        super().__init__(a)
        self.folder = folder_of(a.adni) / "parts"
        self.folder.mkdir(parents=True, exist_ok=True)


def read(a):
    reader = Reader(a)
    part, parts = (int(x) for x in a.part.split("/"))
    for label in S.Q.share_out(reader.codes, parts)[part]:
        print(f"  {label}: {'read' if reader.read(label)[1] else 'kept'}", flush=True)
    print("READ", a.part, flush=True)


def score(out, a):
    import width as W

    reader, late = Reader(a), []
    res = {"r2h": {}, "r2": {}, "boot": {}}
    for label in reader.codes:
        got, new = reader.read(label)
        late += [label] * new
        res["r2h"][label], res["r2"][label] = got["r2h"], got["r2"]
        res["boot"].update({(label, v): x for v, x in got["boot"].items()})
    m, image, root = len(reader.names), res["r2"]["image_s0"], folder_of(a.adni)
    P.DIFFS = DIFFS
    curves = {f"{S16}_{f.stem}": f for f in sorted((root / "stage305" / "curves").glob(f"g*_s{SEED}.json"))}
    curves.update({f"{S.ER}_{f.stem}": f for f in sorted((Path(a.adni) / "stage305" / "curves").glob("g*_s*.json"))})
    report = {"people": reader.people, "names": reader.names, "late": late, "joined": json.loads((root / "joined.json").read_text()),
              "curves": {k: json.loads(f.read_text()) for k, f in curves.items()}, "tables": {}}
    for t, table in enumerate(S.TABLES):
        c = np.arange(t * m, (t + 1) * m)
        readable = np.flatnonzero(np.maximum(image["T1"]["kernel"][c], image["FLAIR"]["kernel"][c]) >= W.READABLE)
        sets = {"all": readable, **{k: np.array([j for j in readable if reader.names[j].endswith(end)], dtype=int) for k, end in S.KINDS.items()},
                **{g: np.array([j for j in readable if reader.names[j] in codes], dtype=int) for g, codes in P.GROUPS.items()}}
        sides = {k: v for k, v in res["r2h"].items() if k != "image_s0"}
        block, each = P.summarise({"r2h": sides, "boot": res["boot"]}, tuple(NAMES), c, sets)
        report["tables"][table] = {"readable": readable.tolist(), "sides": block, "per_measure": each}
        print(f"{table}: {len(readable)} readable; held-out M " + ", ".join(f"{x} {v['point']:.3f}" for x, v in block["all"]["M"].items()), flush=True)
    Path(out).write_text(json.dumps(report, indent=1))
    print("SCORE", out, f"({len(late)} codes read here, {len(reader.codes) - len(late)} before)", flush=True)


def reading(moves, look):
    """The rule: what each comparison says over both tables -> what explains the gain."""
    if moves == "reads more":
        return "both help" if look == "reads more" else "the smaller moves explain it"
    return "the closer look explains it" if look == "reads more" else "not settled"


def rules(path, summary=None):
    sc, show = json.loads(Path(path).read_text()), P.fmt
    problems, _, _ = S.gates({**sc, "joined": {}})
    for arm, tables in FIRST.items():
        for t, m in tables.items():
            have = sc["tables"][t]["sides"]["all"]["M"].get(arm, {}).get("point", float("nan"))
            if not abs(have - m) <= S.TOL:
                problems.append(f"{arm}, {t}: {have:.6f}, the first round had {m:.6f}")
    missing, verdict = sc["joined"]["missing"], None
    lines = ["== Stage 330, the shift check: is the 1 mm arms' gain their closer look or their smaller random shifts?",
             f"gate R and the first round's codes: {'pass' if not problems else 'FAIL: ' + '; '.join(problems)}", f"gate T: {'passes' if not missing else 'FAILS: ' + '; '.join(missing[:4])}"]
    if problems or missing:
        lines.append("NOT READ: a gate fails")
    else:
        moves, look = S.compare(sc, S16, S.ER), S.compare(sc, "B16", S16)
        verdict = {"the moves alone": moves["reading"], "the closer look alone": look["reading"], "reading": reading(moves["reading"], look["reading"])}
        lines.append(f"VERDICT: {verdict['reading']}")
        for name, x in (("The moves alone (S16 minus ER)", moves), ("The closer look alone (B16 minus S16)", look)):
            lines += [f"  {name}: {x['reading']}", *(f"     {t}: {show(d)}: {d['word']}" for t, d in x["tables"].items())]
        stops = sc["joined"]["stops"]
        if sum(k == S.LAST for k in stops.values()) > S.LATE * len(stops):
            lines.append("  UNFINISHED: more than half of S16's regions still improved at the last step: its reading is a lower bound")
        for t in S.TABLES:
            for g, block in sc["tables"][t]["sides"].items():
                lines.append(f"-- {t} table, {'all readable measures' if g == 'all' else g} ({block['measures']}): held-out M")
                lines += [f"   {m['point']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}]  {NAMES[x]}" + (f"; copies {', '.join(f'{v:.3f}' for v in m['seeds'].values())}" if len(m["seeds"]) > 1 else "")
                          for x, m in block["M"].items()]
                lines += [f"   {show(v)}  {k.replace(S.ER, 'ER').replace(S.RS, 'R_stop').replace('-', ' minus ')}" for k, v in block["diffs"].items()]
        for side in (S16, S.ER):
            rows = [c for k, c in sc["curves"].items() if k.startswith(f"{side}_")]
            loss, stops = np.mean([[r["heldout_loss"] for r in c["curve"]] for c in rows], axis=0), [c["stop"] // 1000 for c in rows]
            rank = [v for c in rows for r in c["curve"] if r["step"] == c["stop"] for v in r["effective_rank"].values()]
            lines += [f"-- {NAMES[side]}, {len(rows)} runs: mean held-out matching loss by thousands of steps", "   " + ", ".join(f"{k // 1000}: {v:.3f}" for k, v in zip(S.STEPS, loss)),
                      "   stops " + ", ".join(f"{k}: {stops.count(k)}" for k in sorted(set(stops))) + f"; effective rank at the stop {np.mean(rank):.1f} ({min(rank):.1f} to {max(rank):.1f})"]
            slow = [k for k, c in sc["curves"].items() if k.startswith(f"{side}_") and not (c["training_loss"]["last"] or 9e9) <= (c["training_loss"]["first"] or 0) / 2]
            lines.append(f"   training loss did not halve: {', '.join(slow) or 'none'}")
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
