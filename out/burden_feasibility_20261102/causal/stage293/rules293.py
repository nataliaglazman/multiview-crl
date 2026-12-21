"""Stage 293's verdicts (rules: causal/stage293/NOTES.md, written 21 Dec 13:56): E's network on one lesion parcel's
scan (Eg10, Eg09) against C's parcel blocks (stage 275's g10; stage 285's g09 when it lands).
    python rules293.py READS_JSON --logs DIR [--summary TXT]
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path.insert(0, str(D / "causal" / "stage271"))
sys.path.insert(0, str(D / "causal" / "stage277"))
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402
import mask293  # noqa: E402
import summary277 as S77  # noqa: E402

NAMES = list(K.NAMES)
BURDEN = NAMES.index("burden")
SEEDS = (166, 167, 168, 169, 170)
MARGIN, NEED, NONE = 0.05, 4, 1
P = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos"
RUNS = {"eg10": f"{P}_g10_codebatch_predict0_c8_20k_s", "eg09": f"{P}_g09_nb1999_codebatch_predict0_c8_20k_s"}
PARCEL = {"eg10": "g10", "eg09": "g09"}
NEIGHBOURS = {"eg10": "31", "eg09": "1999"}
E10_REPORT = D / "runs" / f"{P}_codebatch_predict0_c10_20k_s66" / "report.json"
SHAS = {"causal/stage267/warm.py": "cee2a4d38d02", "causal/stage277/bundle277.py": "5d61926d4a48"}
PARTNER = {"g10": D / "causal" / "stage275" / "run" / "code_reads.json",
           "g09": D / "causal" / "stage285" / "run" / "code_reads.json"}
BESIDE = {"g09": D / "causal" / "stage275" / "run" / "code_reads.json"}
S286 = D / "causal" / "stage286" / "run"


def lower(own):
    return [min(own["T1"][j], own["FLAIR"][j]) for j in range(len(NAMES))]


def rule_b(statuses):
    """statuses: {seed: core271 status list, or None for a run failing L}. (k, word)."""
    k = sum(1 for st in statuses.values() if st is not None and st[BURDEN] == "in")
    if k >= NEED:
        return k, "E's network reads burden's own part in the parcel"
    return k, "it does not either" if k <= NONE else "unresolved"


def rule_n(e, c):
    """e, c: lower-view burden own parts, E's seeds and C's. (Δ of medians, word)."""
    e, c = np.asarray(e, float), np.asarray(c, float)
    delta = float(np.median(e) - np.median(c))
    if delta >= MARGIN and e.min() > c.max():
        return delta, "E's network reads more"
    if delta <= -MARGIN and c.min() > e.max():
        return delta, "C's network reads more"
    return delta, "level" if abs(delta) < MARGIN else "unresolved"


def answer(b_word, n_word):
    if b_word.startswith("E's network reads") and n_word == "E's network reads more":
        return "the network is why"
    if b_word == "it does not either":
        return "the network is not why"
    return f"as they stand: rule B {b_word}; rule N {n_word or 'not read'}"


def partner_reads(path, parcel):
    """{seed: lower-view burden own part} of a stage's parcel block, or None unless all five seeds are read."""
    if not Path(path).exists():
        return None
    reads = json.loads(Path(path).read_text())["reads"]
    if not all(str(s) in reads for s in SEEDS):
        return None
    return {s: min(reads[str(s)][parcel][v][BURDEN] for v in K.VIEWS) for s in SEEDS}


def step_a_status():
    """Stage 151's step A per parcel with stage 151's band, as stage 275's score275.step_a_status."""
    a = json.loads(K.STEP_A.read_text())
    return {c: K.status_from_reads({v: [a["regions"][c][v]["unique"][f] for f in NAMES] for v in K.VIEWS})
            for c in K.PARCELS}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def gate_w():
    problems = [f"{p} is {sha(D / p)}, not {want}" for p, want in SHAS.items() if sha(D / p) != want]
    base = json.loads(E10_REPORT.read_text())["args"]
    for arm, prefix in RUNS.items():
        for s in SEEDS:
            name = f"{prefix}{s}"
            path = D / "runs" / name / "report.json"
            if not path.exists():
                problems.append(f"{name}: no report")
                continue
            args = json.loads(path.read_text())["args"]
            want = {**base, "bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{PARCEL[arm]}",
                    "out": f"out/burden_feasibility_20261102/runs/{name}", "content_units": "8", "seed": str(s),
                    "code_neighbours": NEIGHBOURS[arm]}
            diff = sorted(k for k in set(want) | set(args) if want.get(k) != args.get(k))
            if diff:
                problems.append(f"{name}: arguments differ in {diff}")
    return problems


def gate_tl(logs):
    return {(arm, s): S77.log_gates((Path(logs) / f"{prefix}{s}.log").read_text(errors="replace"))
            if (Path(logs) / f"{prefix}{s}.log").exists() else (False, False, None, None)
            for arm, prefix in RUNS.items() for s in SEEDS}


def rules(reads_json, logs, summary=None):
    reads = json.loads(Path(reads_json).read_text())
    blocks, lines, report = reads["blocks"], [], {}
    say = lines.append
    say("stage 293: the lesion parcels with E's network (rules: NOTES.md, 21 Dec 13:56)")
    gm = [x for parcel in ("g09", "g10") for x in mask293.check(parcel)]
    gw = gate_w()
    report["gate_M"], report["gate_W"] = gm or "passes", gw or "passes"
    say(f"gate M (the banks): {'passes' if not gm else 'FAILS: ' + '; '.join(gm)}")
    say(f"gate W (the code and the commands): {'passes' if not gw else 'FAILS: ' + '; '.join(gw)}")
    if gm or gw:
        print("\n".join(lines))
        return report
    tl = gate_tl(logs)
    report["gate_TL"] = {f"{arm}_s{s}": list(v) for (arm, s), v in tl.items()}
    say("gate T and L: " + "; ".join(f"{arm}_s{s} {'trained' if t else 'NOT TRAINED'}, {'learned' if l else 'NOT LEARNED'} "
                                     f"({a} -> {b})" for (arm, s), (t, l, a, b) in tl.items()))
    missing = [f"{arm}_s{s}" for arm in RUNS for s in SEEDS if f"{arm}_s{s}" not in blocks]
    untrained = [f"{arm}_s{s}" for (arm, s), (t, _, _, _) in tl.items() if not t]
    if missing or untrained:
        say(f"gate T FAILS (not bundled: {missing}; not trained: {untrained}): nothing is read")
        print("\n".join(lines))
        return report
    say("gate X (rows match stage 151's targets): passes" if all(b["rows_match"] for b in blocks.values())
        else "gate X FAILS")
    scan = step_a_status()
    for arm in RUNS:
        parcel = PARCEL[arm]
        statuses, values = {}, {}
        for s in SEEDS:
            own = blocks[f"{arm}_s{s}"]["own"]
            statuses[s] = K.status_from_reads(own) if tl[(arm, s)][1] else None
            values[s] = lower(own)[BURDEN]
        k, b_word = rule_b(statuses)
        report[f"B_{arm}"] = [k, b_word]
        say(f"rule B {arm} ({parcel}): burden in {k} of 5: {b_word}"
            + ("".join(f"; s{s} failed L, counted not in" for s in SEEDS if statuses[s] is None)))
        partner = partner_reads(PARTNER[parcel], parcel)
        n_word = None
        if partner is None:
            say(f"rule N {arm}: not read (its partner, {PARTNER[parcel].parent.parent.name}'s {parcel}, has not all five seeds)")
        else:
            delta, n_word = rule_n(list(values.values()), list(partner.values()))
            report[f"N_{arm}"] = [delta, n_word]
            say(f"rule N {arm}: E median {np.median(list(values.values())):.3f} against C's {np.median(list(partner.values())):.3f}"
                f" ({PARTNER[parcel].parent.parent.name}), Δ {delta:+.3f}: {n_word}")
        report[f"answer_{arm}"] = answer(b_word, n_word)
        say(f"ANSWER {parcel}: {report[f'answer_{arm}']}")
        shown = [NAMES[j] for j in range(len(NAMES)) if scan[parcel][j] == "in"]
        say(f"   described {arm}, own parts, lower view, per seed (extra: out in step A, in here; missing: in in step A "
            f"({shown}), out here):")
        for s in SEEDS:
            own, st = blocks[f"{arm}_s{s}"]["own"], K.status_from_reads(blocks[f"{arm}_s{s}"]["own"])
            extra = [NAMES[j] for j in range(len(NAMES)) if st[j] == "in" and scan[parcel][j] == "out"]
            gone = [NAMES[j] for j in range(len(NAMES)) if scan[parcel][j] == "in" and st[j] == "out"]
            say(f"     s{s}: " + " ".join(f"{f} {x:+.2f}" for f, x in zip(NAMES, lower(own)))
                + f" | burden value {min(blocks[f'{arm}_s{s}']['burden_value'].values()):+.2f}"
                + f" | extra {extra or 'none'}, missing {gone or 'none'}")
        for tag, path in (("C partner", PARTNER[parcel]), ("C beside", BESIDE.get(parcel))):
            got = partner_reads(path, parcel) if path else None
            if got:
                say(f"   described {tag} ({Path(path).parent.parent.name} {parcel}) burden own part, lower view: "
                    + " ".join(f"{v:+.2f}" for v in got.values()))
        floors = [lower(blocks[f"f{arm}_s{s}"]["own"])[BURDEN] for s in SEEDS if f"f{arm}_s{s}" in blocks]
        if floors:
            say(f"   described untrained {arm}: burden own part, lower view: " + " ".join(f"{v:+.2f}" for v in floors))
    swap = reads.get("swap") or {}
    if swap:
        b = [min(r[v]["own_r2"]["burden"] for v in K.VIEWS) for r in swap.values()]
        report["swap"] = {"complete": sum(r["complete_kernel"] for r in swap.values()), "n": len(swap), "burden": b}
        say(f"   described swapped regional code (stage 275's with Eg09's and Eg10's blocks; stage 96's readout): complete "
            f"{report['swap']['complete']} of {len(swap)}; burden own part, weaker view: " + " ".join(f"{v:.2f}" for v in b))
        for name in ("reads.json", "reads_early.json"):
            if (S286 / name).exists():
                r286 = json.loads((S286 / name).read_text())
                for prefix, tag in (("r275", "stage 286's R"), ("g10", "E10")):
                    rows = [r for k, r in r286.items() if k.rsplit("_s", 1)[0] == prefix]
                    if rows:
                        say(f"     beside, {tag} ({name}): complete {sum(r['complete_kernel'] for r in rows)} of {len(rows)}; "
                            f"burden own part median {np.median([min(r[v]['own_r2']['burden'] for v in K.VIEWS) for r in rows]):.2f}")
                break
    text = "\n".join(lines) + "\n"
    print(text)
    if summary:
        Path(summary).write_text(text)
        Path(summary).with_suffix(".json").write_text(json.dumps(report, indent=1, default=str))
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reads")
    p.add_argument("--logs", required=True)
    p.add_argument("--summary")
    a = p.parse_args()
    rules(a.reads, a.logs, a.summary)


if __name__ == "__main__":
    main()
