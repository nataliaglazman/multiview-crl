"""Stage 300's verdicts (rules: causal/stage300/NOTES.md, written 21 Dec 18:49 before any code or result): E's regional
code (E's network on each of the 16 parcels' masked scans, 8 units each) against the best whole-brain code (E10), the
whole brain at the same width (G128) and C's regional code (R), with stage 286's rule functions unchanged.
--early reads what read300.py read for seed 166 alone: described only, no rule word.
    python rules300.py READS_JSON [--early] [--json OUT.json]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
for sub in ("stage271", "stage277", "stage286", "stage293"):
    sys.path.insert(0, str(D / "causal" / sub))
sys.path.insert(0, str(HERE))
import core271 as K  # noqa: E402
import read300 as R3  # noqa: E402
import rules286 as R86  # noqa: E402
import rules293 as R93R  # noqa: E402
import summary277 as S77  # noqa: E402

NAMES = list(R86.NAMES)
if NAMES != list(K.NAMES):
    raise SystemExit("stage 286's and core271's own-part orders differ")
SEEDS = R3.SEEDS
PARTNERS = D / "causal" / "stage286" / "run" / "reads_1532.json"
NOW286 = D / "causal" / "stage286" / "run" / "reads.json"
S293 = D / "causal" / "stage293" / "run" / "reads.json"
SHAS = {"causal/stage267/warm.py": "cee2a4d38d02", "causal/stage277/bundle277.py": "5d61926d4a48",
        "causal/stage293/mask293.py": "72cc9b5a460f", "causal/stage293/read293.py": "1fe9874140ae",
        "causal/stage286/read286.py": "cb66ad965d56", "causal/stage286/rules286.py": "4214365ba433",
        "causal/stage277/summary277.py": "ebec44cd05b6", "causal/stage293/rules293.py": "cee9dccd1f10"}
CLOSURES = ("the trainer and the", "the bundler and the")
FR_WORDS = {"the regional code reads more": "E's network reads more",
            "the whole-brain code reads more": "C's network reads more"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def gate_m(banks_log):
    """Each new bank's writing line in banks300.sh's log, and its kept manifest: inside equal, outside zero."""
    problems = []
    text = Path(banks_log).read_text() if Path(banks_log).exists() else ""
    for parcel in R3.NEW:
        if not re.search(rf" {parcel}: (written \(gate M passes\), copied, its six scans and manifest have the PC's "
                         rf"checksums|already on the cluster with its manifest's checksums)", text):
            problems.append(f"{parcel}: no copied line in {Path(banks_log).name}")
        path = HERE / "banks" / f"manifest_{parcel}.json"
        if not path.exists():
            problems.append(f"{parcel}: no kept manifest")
            continue
        m = json.loads(path.read_text())
        if m["label"] != int(parcel[1:]) or m["writer_sha256"] != "72cc9b5a460f" or len(m["files"]) != 6:
            problems.append(f"{parcel}: manifest label {m['label']}, writer {m['writer_sha256']}, {len(m['files'])} files")
        bad = [n for n, r in m["files"].items() if r["inside_max_diff"] != 0 or r["outside_max_abs"] != 0]
        if bad:
            problems.append(f"{parcel}: {bad} not equal inside or not zero outside")
    return problems


def gate_w(submit_log, seeds=SEEDS, runs=D / "runs"):
    problems = [f"{p} is {sha(D / p)}, not {want}" for p, want in SHAS.items() if sha(D / p) != want]
    text = Path(submit_log).read_text() if Path(submit_log).exists() else ""
    for start in CLOSURES:
        if not re.search(rf"^{start} \d+ repo files it imports are the same on the cluster"
                         rf"(, but for bank\.py: the cluster's is the 24 Nov version without --lesion-position sections; "
                         rf"the CAUSAL_FACTORS and CAUSAL_EDGES the bundler reads are equal)?$", text, flags=re.M):
            problems.append(f"the submit log lacks '{start} ... are the same on the cluster'")
    for s in seeds:
        base = json.loads((runs / R3.run_name("g10", s) / "report.json").read_text())["args"]
        for parcel in R3.NEW:
            name = R3.run_name(parcel, s)
            path = runs / name / "report.json"
            if not path.exists():
                problems.append(f"{name}: no report")
                continue
            args = json.loads(path.read_text())["args"]
            want = {**base, "bank": f"out/burden_feasibility_20261102/bank_causal_nofield_fixedpos_{parcel}",
                    "out": f"out/burden_feasibility_20261102/runs/{name}"}
            diff = sorted(k for k in set(want) | set(args) if want.get(k) != args.get(k))
            if diff:
                problems.append(f"{name}: arguments differ from stage 293's Eg10 s{s} in {diff}")
    return problems


def gate_tl(logs, seeds):
    out = {}
    for parcel in R3.NEW:
        for s in seeds:
            p = Path(logs) / f"{R3.run_name(parcel, s)}.log"
            out[f"{parcel}_s{s}"] = S77.log_gates(p.read_text(errors="replace")) if p.exists() else (False, False, None, None)
    return out


def blocks_all(reads, seeds):
    """{(parcel, seed): own reads} for all 16 parcels: the new blocks from read300, g09 and g10 from stage 293."""
    old = json.loads(S293.read_text())["blocks"]
    got = {}
    for s in seeds:
        for parcel in R3.PARCELS:
            got[(parcel, s)] = (old[f"e{parcel}_s{s}"] if parcel in R3.OLD else reads["blocks"][f"{parcel}_s{s}"])["own"]
    return got


def med(rows, f):
    return float(np.median([R86.weaker(r, f) for r in rows.values()]))


def rules(reads_json, early=False, banks_log=HERE / "logs" / "banks.log", submit_log=HERE / "logs" / "submit.log",
          logs=D / "logs", runs=D / "runs"):
    reads = json.loads(Path(reads_json).read_text())
    seeds = tuple(reads["seeds"]) if early else SEEDS
    lines, report = [], {}
    say = lines.append
    say("stage 300: the regional code with E's network in every parcel (rules: NOTES.md, 21 Dec 18:49)"
        + (f" — EARLY READ, seed {', '.join(map(str, seeds))} only: described, no rule is read" if early else ""))
    gg = reads["gate_g"]
    report["gate_G"] = gg
    say(f"gate G (the reader): {'passes' if gg['passes'] else 'FAILS'} (largest gap {gg['largest_gap']:.1e})")
    gm, gw = gate_m(banks_log), gate_w(submit_log, seeds, runs)
    report["gate_M"], report["gate_W"] = gm or "passes", gw or "passes"
    say(f"gate M (the banks): {'passes' if not gm else 'FAILS: ' + '; '.join(gm)}")
    say(f"gate W (the code and the commands): {'passes' if not gw else 'FAILS: ' + '; '.join(gw)}")
    tl = gate_tl(logs, seeds)
    report["gate_TL"] = {k: list(v) for k, v in tl.items()}
    untrained = [k for k, (t, _, _, _) in tl.items() if not t]
    unlearned = [k for k, (t, l, _, _) in tl.items() if t and not l]
    say(f"gate T: {'passes' if not untrained else 'FAILS: not trained ' + ', '.join(untrained)}"
        + f"; L: {'passes' if not unlearned else 'fails for ' + ', '.join(unlearned) + ' (their blocks stay in the code)'}")
    losses = [v[3] for v in tl.values() if v[3] is not None]
    if losses:
        say(f"   training InfoNCE at step 20,000: {min(losses):.2f}–{max(losses):.2f} over {len(losses)} runs")
    rows_ok = all(b["rows_match"] for b in reads["blocks"].values())
    say(f"gate X (rows): {'passes' if rows_ok else 'FAILS'}")
    report["gate_X"] = "passes" if rows_ok else "fails"
    if not gg["passes"] or gm or gw or untrained or not rows_ok:
        say("a gate fails: nothing it covers is read")
        print("\n".join(lines))
        return report, lines
    part = json.loads(PARTNERS.read_text())
    g10, g128, r275 = R86.group(part, "g10"), R86.group(part, "g128"), R86.group(part, "r275")
    swap = {int(k.rsplit("_s", 1)[1]): v for k, v in json.loads(S293.read_text())["swap"].items()}
    er = {int(k.rsplit("_s", 1)[1]): v for k, v in reads["er"].items()}
    fer = {int(k.rsplit("_s", 1)[1]): v for k, v in reads["fer"].items()}
    if early:
        for s in seeds:
            row = er[s]
            say(f"ER s{s}: {'complete' if row['complete_kernel'] else 'not complete'} (kernel last value / pair, "
                f"T1 {row['T1']['kernel'][0]:.2f} / {row['T1']['kernel'][1]:.2f}, FLAIR {row['FLAIR']['kernel'][0]:.2f} / "
                f"{row['FLAIR']['kernel'][1]:.2f}); linear {'complete' if row['complete_linear'] else 'not complete'}")
    else:
        k, n, q_word = R86.rule_q(er)
        report["Q"] = [k, n, q_word]
        say(f"rule Q: ER complete in {k} of {n}: {q_word}")
        f10, f128 = R86.rule_f(er, g10), R86.rule_f(er, g128)
        fr = {f: (d, FR_WORDS.get(w, w)) for f, (d, w) in R86.rule_f(er, r275).items()}
        report["F10"], report["F128"], report["FR"] = f10, f128, fr
        for tag, res in (("F10 (ER against E10)", f10), ("F128 (ER against G128)", f128), ("FR (ER against R)", fr)):
            say(f"rule {tag}: " + "; ".join(f"{f} {d:+.3f} {w}" for f, (d, w) in res.items()))
        ans = R86.answer(f10, f128)
        sides = {w: [f for f, (_, x) in fr.items() if x == w] for w in ("E's network reads more", "C's network reads more")}
        report["answer"] = ans
        report["answer_FR"] = sides
        say(f"ANSWER: {ans}")
        say(f"ANSWER against C's regional code: E's network reads more on {', '.join(sides[FR_WORDS['the regional code reads more']]) or 'none'}; "
            f"C's network reads more on {', '.join(sides[FR_WORDS['the whole-brain code reads more']]) or 'none'}")
    say("   described, own parts, weaker view, medians over seeds (ER: " + ", ".join(map(str, sorted(er))) + "):")
    table = {"ER": er, "E10": g10, "G128": g128, "R": r275, "swapped (stage 293)": swap, "ER untrained": fer}
    say("     " + f"{'code':22s}" + "".join(f"{f[:9]:>10s}" for f in NAMES) + "   complete (kernel, linear)")
    for tag, rows in table.items():
        say("     " + f"{tag:22s}" + "".join(f"{med(rows, f):10.3f}" for f in NAMES)
            + f"   {sum(r['complete_kernel'] for r in rows.values())} and {sum(r['complete_linear'] for r in rows.values())} of {len(rows)}")
    report["table"] = {tag: {f: med(rows, f) for f in NAMES} for tag, rows in table.items()}
    say("     ER minus the swapped code: " + " ".join(f"{f} {med(er, f) - med({s: swap[s] for s in er}, f):+.3f}" for f in NAMES))
    now = json.loads(NOW286.read_text()) if NOW286.exists() else {}
    r285 = R86.group(now, "r285")
    if not early and len(r285) == 5:
        fr285 = R86.rule_f(er, r285)
        report["F_R285"] = fr285
        say("     described, ER against R285 (stage 285's codes, read by stage 286): "
            + "; ".join(f"{f} {d:+.3f} {FR_WORDS.get(w, w)}" for f, (d, w) in fr285.items()))
    blocks = blocks_all(reads, seeds)
    scan = R93R.step_a_status()
    say("   described, each parcel's block, own parts, lower view, medians over seeds; extra (out in step A, in here) and "
        "missing (in in step A, out here) entries over the seeds:")
    report["blocks"] = {}
    for parcel in R3.PARCELS:
        lows = np.array([R93R.lower(blocks[(parcel, s)]) for s in seeds])
        extra, gone = {}, {}
        for s in seeds:
            st = K.status_from_reads(blocks[(parcel, s)])
            for j, f in enumerate(NAMES):
                if st[j] == "in" and scan[parcel][j] == "out":
                    extra[f] = extra.get(f, 0) + 1
                if scan[parcel][j] == "in" and st[j] == "out":
                    gone[f] = gone.get(f, 0) + 1
        report["blocks"][parcel] = {"median": dict(zip(NAMES, np.median(lows, 0).tolist())), "extra": extra, "missing": gone}
        say(f"     {parcel}{' (stage 293)' if parcel in R3.OLD else ''}: "
            + " ".join(f"{f} {x:+.2f}" for f, x in zip(NAMES, np.median(lows, 0)))
            + f" | extra {extra or 'none'}, missing {gone or 'none'}")
    print("\n".join(lines))
    return report, lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reads", type=Path)
    p.add_argument("--early", action="store_true")
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    report, _ = rules(a.reads, a.early)
    if a.json:
        a.json.write_text(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
