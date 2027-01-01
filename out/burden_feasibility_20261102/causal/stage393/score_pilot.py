"""Left-right pilot's main scorer (RULES.md), after stage 368's: the same reader, people, own parts and resamples.

  python score_pilot.py join  ADNI STAGE
  python score_pilot.py score OUT.json ADNI STAGE --anchors CSV --freesurfer CSV --manifest CSV [--part 0/4]
  python score_pilot.py rules SCORE.json [--summary TXT]                 # PC

STAGE: this stage's folder name under ADNI. Codes read, one scan at a time, seeds 42, 1 and 2: today's 16 regions (F16, 512 numbers); today's + an arm's 64
(32 of the left side, 32 of the right); an arm's 64 alone. Arms at the last step (the rule) and at the lowest held-out loss (described)."""
import argparse
import json
import os
import pickle
from pathlib import Path

import numpy as np

SEEDS, ARMS, STEPS, UNITS = (42, 1, 2), ("usual", "leftright"), ("last", "lowest"), 32
LAST, PASS, TOL = 20000, 0.015, 0.002
WORDS = {"today": "today's 16 regions", "usual": "usual matching", "leftright": "left-right matching"}
EXTRA = ("ST24SA", "ST83SA", "ST44SA", "ST103SA")  # with stage 368's twelve: the 16 memory measures


def label(kind, arm, step, seed):
    return f"{kind}_{arm}_{step}_s{seed}"


LABELS = [f"today_s{s}" for s in SEEDS] + [label(k, a, t, s) for t in STEPS for k in ("plus", "alone") for a in ARMS for s in SEEDS]


def join(adni, stage):
    import score305 as P

    home = Path(adni) / stage
    (home / "joined").mkdir(parents=True, exist_ok=True)
    stops = {}
    for s in SEEDS:
        today, ids, _ = P.export_of(Path(adni) / f"stage330/joined/F16_s{s}.npz")
        for arm in ARMS:
            for t in STEPS:
                code, theirs, meta = P.export_of(home / "exports" / f"{arm}_s{s}_{t}.npz")
                if meta["arm"] != arm or int(meta["seed"]) != s or code["train"].shape[2] != 2 * UNITS or (t == "last" and meta["step"] != LAST):
                    raise SystemExit(f"{arm}_s{s}_{t} records arm {meta['arm']}, seed {meta['seed']}, step {meta['step']}")
                stops[f"{arm}_s{s}_{t}"] = meta["step"]
                for kind, x in (("plus", P.side_by_side([("today", today, ids), (arm, code, theirs)], ids)), ("alone", P.side_by_side([(arm, code, theirs)], ids))):
                    new = home / "joined" / f"{label(kind, arm, t, s)}.{os.getpid()}.new.npz"
                    np.savez(new, **{f"code_{q}": x[q] for q in P.SPLITS}, **{f"ids_{q}": ids[q] for q in P.SPLITS}, meta=json.dumps({"parts": len(x["train"][0][0]) // UNITS}))
                    os.replace(new, home / "joined" / f"{label(kind, arm, t, s)}.npz")
    (home / "joined.json").write_text(json.dumps(stops))
    print("JOINED", flush=True)


def reader_of(a):
    import plain317 as Q
    import score305 as P

    adni = Path(a.adni)

    def codes_of(_):
        out = {f"{P.RS}_s42": (adni / P.R_STOP.format(s=42, k=P.R_STOPS[42] // 1000), None, [UNITS] * 16)}  # the reader takes its people from this one
        for name in LABELS:
            path = adni / f"stage330/joined/F16_{name.split('_')[1]}.npz" if name[:5] == "today" else adni / a.stage / "joined" / f"{name}.npz"
            out[name] = (path, None, [UNITS] * (2 if name[:5] == "alone" else 16 if name[:5] == "today" else 18))
        return out

    class Reader(Q.Reader):
        def __init__(self):
            Q.codes_of = codes_of
            super().__init__(a)
            self.folder = adni / a.stage / "parts"
            self.folder.mkdir(parents=True, exist_ok=True)

    return Reader()


def mean_of(result, columns, view=None):
    views = [view] if view else list(result["r2h"])
    return (float(np.mean([np.asarray(result["r2h"][v]["kernel"])[columns] for v in views])),
            np.mean([np.asarray(result["boot"][v])[:, columns].mean(1) for v in views], axis=0))


def score(a):
    import score305 as P

    reader = reader_of(a)
    if a.part:
        i, n = map(int, a.part.split("/"))
        for name in LABELS[i::n]:
            reader.read(name)
            print("read", name, flush=True)
        return print("READ", a.part, flush=True)
    got = {name: reader.read(name)[0] for name in LABELS}
    root = Path(a.adni) / "stage330"
    past = json.loads((root / "score_r2.json").read_text())
    if reader.names != past["names"] or reader.people != past["people"]:
        raise SystemExit("gate: other people or measures than stage 330's")
    gap = 0.0
    for s in SEEDS:
        saved = pickle.loads((root / "parts" / f"F16_s{s}.pkl").read_bytes())["result"]
        gap = max(gap, *(float(np.abs(np.asarray(saved["r2h"][v]["kernel"]) - np.asarray(got[f"today_s{s}"]["r2h"][v]["kernel"])).max()) for v in saved["r2h"]))
    if gap > TOL:
        raise SystemExit(f"gate: stage 330's saved codes read {gap:.4f} away from their saved numbers")
    m, at = len(reader.names), {n: i for i, n in enumerate(reader.names)}
    twelve = list(P.GROUPS["medial temporal"])
    whole, own = (lambda q: np.array([at[n] for n in q])), (lambda q: m + np.array([at[n] for n in q]))
    sets = {"12 medial temporal own parts": own(twelve), "hippocampus own part, mean of left and right": own(["ST29SV", "ST88SV"]), "whole hippocampus": whole(["ST29SV", "ST88SV"]),
            "16 memory measures, whole": whole(twelve + list(EXTRA)), "16 memory measures, own parts": own(twelve + list(EXTRA)), "37 own parts": m + np.array(past["tables"]["own"]["readable"])}
    kinds = {"today": [f"today_s{s}" for s in SEEDS]} | {f"{k} {a} {t}": [label(k, a, t, s) for s in SEEDS] for k in ("plus", "alone") for a in ARMS for t in STEPS}
    report = {"people": reader.people, "gate": gap, "steps": json.loads((Path(a.adni) / a.stage / "joined.json").read_text()), "sets": {}}
    for name, columns in sets.items():
        each = {k: [mean_of(got[q], columns) for q in v] for k, v in kinds.items()}
        mean = {k: (float(np.mean([p for p, _ in v])), np.mean([b for _, b in v], axis=0)) for k, v in each.items()}
        less = lambda p, q: P.interval(mean[p][0] - mean[q][0], mean[p][1] - mean[q][1])
        report["sets"][name] = {"measures": len(columns), "reads": {k: P.interval(*v) for k, v in mean.items()}, "by seed": {k: [p for p, _ in v] for k, v in each.items()},
                                "left-right minus usual": {f"{k} {t}": less(f"{k} leftright {t}", f"{k} usual {t}") for k in ("plus", "alone") for t in STEPS},
                                "minus today": {f"plus {a} {t}": less(f"plus {a} {t}", "today") for a in ARMS for t in STEPS}}
    report["curves"] = {f.stem: json.loads(f.read_text()) for f in sorted((Path(a.adni) / a.stage / "curves").glob("*.json"))}
    Path(a.out).write_text(json.dumps(report, indent=1))
    print("SCORE", a.out, flush=True)


def verdict(main, beyond):
    """main: today + left-right minus today + usual. beyond: today + left-right minus today's alone, so that a usual code that only does harm cannot make the other pass."""
    return main["point"] >= PASS and main["lo"] > 0 and beyond["point"] > 0


def rules(path, summary=None):
    import score305 as P

    sc = json.loads(Path(path).read_text())
    twelve = sc["sets"]["12 medial temporal own parts"]
    main, beyond = twelve["left-right minus usual"]["plus last"], twelve["minus today"]["plus leftright last"]
    lines = ["== Left-right pilot, region g09 on both sides, three seeds, step 20,000", f"gate: stage 330's saved codes read within {sc['gate']:.1e} of their saved numbers; {sc['people']}",
             f"PILOT {'PASSES' if verdict(main, beyond) else 'DOES NOT PASS: stop'}: today + left-right minus today + usual, 12 medial temporal own parts: {P.fmt(main)} (needs at least {PASS} and an interval above 0); and minus today's alone {P.fmt(beyond)} (needs to be above 0)", "everything below is described only"]
    for name, b in sc["sets"].items():
        lines.append(f"-- {name} ({b['measures']}): R2 on the held-out people")
        lines += [f"   {P.fmt(v)}  {k}; seeds {', '.join(f'{x:.3f}' for x in b['by seed'][k])}" for k, v in b["reads"].items()]
        lines += [f"   {P.fmt(v)}  left-right minus usual: {k}" for k, v in b["left-right minus usual"].items()] + [f"   {P.fmt(v)}  {k}, minus today's alone" for k, v in b["minus today"].items()]
    for k, c in sc["curves"].items():
        lines.append(f"-- {k}: held-out loss " + ", ".join(f"{r['step']}: {r['heldout_loss']:.3f}" for r in c["curve"]) + f"; lowest at {c['stop']}")
    print("\n".join(lines))
    if summary:
        Path(summary).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("join", "score", "rules"))
    p.add_argument("paths", nargs="+")
    for q in ("--part", "--anchors", "--freesurfer", "--manifest", "--summary"):
        p.add_argument(q)
    a = p.parse_args()
    if a.what == "rules":
        rules(a.paths[0], a.summary)
    elif a.what == "join":
        join(*a.paths)
    else:
        a.out, a.adni, a.stage = a.paths
        score(a)
