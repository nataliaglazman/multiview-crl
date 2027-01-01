"""Stage 302's test read on the PC (rules in causal/stage302/NOTES.md, written 21 Dec 23:58 before anything was built).

    python causal/stage302/test302.py read LETTER [--workers 6]        (from the repository root; LETTER a or b)

The test on one rung: arm W (whole brain, 11 units), arm Rn (the cube only, 8 units, 31-neighbour batches) and arm
Rr (the cube only, 8 units, random batches), seeds 6-15. Each code's bundle (causal/stage302/bundles/) is read with
stage 278's tally.py (stage 96's kernel readout, per own part). A code holds the spot when the spot's own part
reads at .40 or more in both views.

  gates    the rung's bank gates and its pilot's rule; M (the masked bank); C (the trainer and each run's
           arguments); T (30 logs end in DONE after step 20,000); G (stage 277's ten E10 codes read complete in 10
           of 10 in this call). If one fails, R4 is not read.
  control  per region arm: the loss at least halved in every run and brain's own part held in 8 or more of ten
           codes; an arm that fails is named "not trained" and takes no part in the reading.
  R1       each arm's word from the number of codes that hold the spot's own part (0-2, 3-7, 8-10).
  R2       each region arm against W: Fisher's exact test, one side, p below .025.
  R3       effect302.py: stage 298's treatment-effect task with the W code alone and joined with the region code.
  R4       the reading.

Two things the rules left open are fixed here, before any test run finished:
  - R3's region arm ("the arm that R1 reads better; a tie goes to Rn") is chosen among the arms that passed their
    control, since an arm that fails it takes no part in the reading. With none, R3 is not read.
  - R3 is computed whenever the gates pass and such an arm exists, whatever the counts: several readings quote its
    word.
Described, no verdict: each arm's eight own parts, complete counts and untrained twins; the spot's value; the W code
joined with each region arm's code; each region code with the true brain value beside it.
Writes run/scores.json and run/read.txt (--mock DIR reads stand-in bundles under DIR and says so).
"""

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D = S.parents[1]
ROOT = D.parents[1]
sys.path[:0] = [str(D / "causal" / "stage278"), str(D / "causal" / "stage296"), str(S)]
import score296 as S6  # noqa: E402  (stage 296: the log readers, the held count, the control, Fisher, the description)

SEEDS = S6.SEEDS
WHOLE, REGION = "w", ("rn", "rr")
NOT, SOME, LEARNED, UNTRAINED = S6.NOT, S6.SOME, S6.LEARNED, S6.UNTRAINED
HOLD, ALPHA, MARGIN = S6.HOLD, S6.ALPHA, 0.02
REPAIRED, NOT_REPAIRED, UNRESOLVED = "repaired", "not repaired", "unresolved"
VOID = "void (the shuffled join moved the estimate: more units alone)"
FIRST = "a faint local factor that the whole-brain code misses is learned by the code of the region that contains it"
HOLDS = FIRST + ", and adding that code removes the bias the missing factor causes in a treatment-effect estimate"
RANDOM = "only with random batches: "
NEITHER = "the region does not learn it either"
NOT_A_TEST = "not a test: the whole-brain code learned the spot (the pilot misjudged the rung); nothing is concluded about regions"
MORE = "the region learns it more often than the whole-brain code with spare units"
UNDECIDED = "not decided"
ADD_RANDOM = "W with random batches, ten seeds"
ADD_WIDE = "a whole-brain code as wide as the joined one (19 units), ten seeds"
ADD_CROP = "the small crop (arm Rc), ten seeds"
LABEL = {"w": "W, whole brain, 11 units, 31-neighbour batches", "rn": "Rn, the cube only, 8 units, 31-neighbour batches",
         "rr": "Rr, the cube only, 8 units, random batches"}


def arms(letter):
    """arm -> (name stem, units, neighbours, bank)."""
    p = f"ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302{letter}"
    bank = f"bank_causal_nofield_fixedpos_s302{letter}"
    return {"w": (f"{p}_codebatch_predict0_c11_20k", 11, 31, bank),
            "rn": (f"{p}_cube_codebatch_predict0_c8_20k", 8, 31, f"{bank}_cube"),
            "rr": (f"{p}_cube_nb1999_codebatch_predict0_c8_20k", 8, 1999, f"{bank}_cube")}


def run_name(letter, arm, seed):
    return f"{arms(letter)[arm][0]}_s{seed}"


def chosen_arm(r1, controls):
    """R3's region arm: among the arms that passed their control, the one holding the spot in more codes; a tie goes
    to Rn. None when no region arm passed."""
    live = [arm for arm in REGION if controls.get(arm) and arm in r1]
    if not live:
        return None
    return max(live, key=lambda arm: (r1[arm]["held"], arm == "rn"))


def r3_word(effect):
    """Rule R3 from effect302's report (per view: joined and shuffled, each with C_on and D as [mean, low, high])."""
    if effect is None:
        return "not read: no region arm passed its control"
    if effect["gate"]["passes"] is not True:
        return "not read: stage 298's sensitivity gate does not pass on this bank"
    views = list(effect["views"].values())
    if any(not (-MARGIN < v["shuffled"]["D"][1] and v["shuffled"]["D"][2] < MARGIN) for v in views):
        return VOID
    if all(v["joined"]["D"][0] >= MARGIN and v["joined"]["D"][1] > 0 and v["joined"]["C_on"][1] > 0 for v in views):
        return REPAIRED
    if all(v["joined"]["D"][2] < MARGIN for v in views):
        return NOT_REPAIRED
    return UNRESOLVED


def reading(words, controls, passes_r2, r3):
    """Rule R4. words: arm -> R1's word (a region arm that failed its control carries 'not trained'); controls:
    region arm -> passed; passes_r2: region arm -> beats W by R2; r3: R3's word. Returns (sentence, additions)."""
    missing = [arm for arm in (WHOLE,) + REGION if arm not in words]
    if missing:
        return "not read: fewer than ten codes in " + ", ".join(missing), []
    w = words[WHOLE]
    if w == LEARNED:
        return NOT_A_TEST, []
    live = {arm: words[arm] for arm in REGION if controls.get(arm)}
    if not live:
        return UNDECIDED + " (both region arms read 'not trained')", []
    if w == NOT and LEARNED in live.values():
        holds = r3 == REPAIRED
        sentence = HOLDS if holds else f"{FIRST} (R3: {r3})"
        if live.get("rn") == LEARNED:
            return sentence, [ADD_WIDE] if holds else []
        return RANDOM + sentence, [ADD_RANDOM] + ([ADD_WIDE] if holds else [])
    if all(v == NOT for v in live.values()):
        return NEITHER, [ADD_CROP]
    if any(passes_r2.get(arm) for arm in live):
        return f"{MORE} (R3: {r3})", []
    return UNDECIDED, []


def verdicts(rows, names, loss_pairs):
    """rows: label 'w_s6' (trained), 'fw_s6' (untrained twin) -> tally row; loss_pairs: arm -> its runs' losses.
    Returns R1, the control, R2 and the described numbers."""
    groups = {}
    for label, row in rows.items():
        groups.setdefault(label.rsplit("_s", 1)[0], []).append(row)
    out = {"arms": {}, "R1": {}, "R2": {}, "control": {}, "incomplete_arms": []}
    for arm in (WHOLE,) + REGION:
        group = groups.get(arm, [])
        if len(group) < len(SEEDS):
            if group:
                out["incomplete_arms"].append(arm)
            continue
        held = S6.held_count(group, names, "spot")
        out["R1"][arm] = {"held": held, "word": S6.word(held)}
        out["arms"][arm] = {"complete": int(sum(row["complete"] for row in group)), "parts": S6.describe(group, names)}
        twins = groups.get("f" + arm, [])
        if twins:
            out["arms"][arm]["untrained"] = S6.describe(twins, names)
        if arm in REGION:
            out["control"][arm] = S6.control(group, names, loss_pairs.get(arm, []))
            if not out["control"][arm]["passes"]:
                out["R1"][arm]["word"] = UNTRAINED
    if WHOLE in out["R1"]:
        for arm in REGION:
            if arm in out["R1"]:
                p = S6.fisher(out["R1"][arm]["held"], out["R1"][WHOLE]["held"])
                out["R2"][arm] = {"p": p, "passes": bool(out["control"][arm]["passes"] and p < ALPHA)}
    return out


def gate_c(letter, names_done):
    """The trainer copy's checksum, and each run's recorded arguments against stage 277's E10 run."""
    got = hashlib.sha256((D / "causal" / "stage267" / "warm.py").read_bytes()).hexdigest()[:12]
    reference = json.loads((D / "runs" / S6.REFERENCE / "report.json").read_text())["args"]
    table, bad = arms(letter), []
    for arm, name in names_done:
        args = json.loads((D / "runs" / name / "report.json").read_text())["args"]
        differ = {k for k in set(args) | set(reference) if args.get(k) != reference.get(k)}
        want = {"content_units": str(table[arm][1]), "code_neighbours": str(table[arm][2]),
                "bank": f"{D.relative_to(ROOT)}/{table[arm][3]}"}
        if differ - S6.MAY_DIFFER or any(args.get(k) != v for k, v in want.items()):
            bad.append(name)
    return {"passes": got == S6.WARM_SHA and not bad,
            "note": f"warm.py {got}; {len(names_done) - len(bad)} of {len(names_done)} runs' arguments are stage 277's "
                    "E10 command but for the bank, width, seed, neighbours and kept checkpoints"
                    + ("" if not bad else "; differ: " + ", ".join(bad))}


def derived(stage, name, kind, other=None):
    """A stand-in bundle for a described read. 'join': the code with another bundle's code beside it. 'brain': the
    code with the true brain value beside it. 'value': the spot's own-part column replaced by the spot's value, so
    the reader's spot column is the value's read."""
    src = np.load(stage / "bundles" / f"{name}.npz", allow_pickle=True)
    arrays = {k: src[k] for k in src.files}
    if kind == "join":
        b = np.load(stage / "bundles" / f"{other}.npz", allow_pickle=True)
        if not np.array_equal(src["z_own"], b["z_own"]):
            raise SystemExit(f"{name} and {other}: the two bundles' test subjects differ")
        for key in ("emb_view1", "emb_view2"):
            arrays[key] = np.hstack([src[key], b[key]])
    elif kind == "brain":
        for key in ("emb_view1", "emb_view2"):
            arrays[key] = np.hstack([src[key], src["z_content"][:, :1]])
    elif kind == "value":
        own = np.array(src["z_own"])
        own[:, 3] = src["z_content"][:, 3]
        arrays["z_own"] = own
    out = stage / "joined" / f"{kind}_{name}{'' if other is None else '__' + other.rsplit('_c', 1)[0].rsplit('s302', 1)[1]}.npz"
    out.parent.mkdir(exist_ok=True)
    np.savez_compressed(out, **arrays)
    return out


def show(letter, report, names, gates, mock=False):
    lines = [f"Stage 302, the test on rung {letter.upper()} (kernel readout, 1,000 test subjects; a read is the lower of "
             f"the two views; held = {HOLD} or more)"]
    if mock:
        lines.append("MOCK: stand-in bundles; no log or run was checked; nothing here is a result")
    lines.append("")
    for gate, cell in gates.items():
        lines.append(f"gate {gate}: {'passes' if cell['passes'] else 'FAILS'} ({cell['note']})")
    lines.append("")
    for arm, cell in report["arms"].items():
        r1 = report["R1"][arm]
        lines.append(f"== {LABEL[arm]}: the spot's own part held in {r1['held']} of {len(SEEDS)}: {r1['word']}"
                     f" (complete by stage 96's rule: {cell['complete']})")
        lines.append("   median read  " + " ".join(f"{n[:5]} {cell['parts'][n]['median']:.2f}" for n in names))
        lines.append("   codes holding " + " ".join(f"{n[:5]} {cell['parts'][n]['held']}" for n in names))
        lines.append(f"   the spot, each code: {' '.join(f'{v:.2f}' for v in cell['parts']['spot']['reads'])}")
        if "untrained" in cell:
            lines.append("   untrained    " + " ".join(f"{n[:5]} {cell['untrained'][n]['median']:.2f}" for n in names))
        if arm in report["control"]:
            c = report["control"][arm]
            lines.append(f"   control: the loss halved in {c['loss_halved']} of {c['runs']} runs, brain held in "
                         f"{c['brain_held']}: {'passes' if c['passes'] else 'FAILS (the arm reads not trained)'}")
    lines.append("")
    for arm, cell in report["R2"].items():
        lines.append(f"R2, {arm} against W: p = {cell['p']:.4f}: {'passes' if cell['passes'] else 'does not pass'}")
    effect = report.get("effect")
    lines.append(f"R3 (the region arm: {report.get('R3_arm')}): {report['R3']}")
    if effect:
        lines.append("   " + effect["gate"]["text"].strip().replace("\n", "\n   "))
        for view, cell in effect["views"].items():
            b = cell["bias"]
            lines.append(f"   {view}: bias with the spot on: W alone {b['on']['alone']:+.4f}, joined {b['on']['joined']:+.4f}, "
                         f"shuffled join {b['on']['shuffled']:+.4f}, W with the true spot {b['on']['given']:+.4f}; "
                         f"off: {b['off']['alone']:+.4f}, {b['off']['joined']:+.4f}, {b['off']['shuffled']:+.4f}, {b['off']['given']:+.4f}")
            for kind in ("joined", "shuffled", "given"):
                lines.append(f"      {kind:8s} " + "; ".join(
                    f"{key} {cell[kind][key][0]:+.4f} [{cell[kind][key][1]:+.4f}, {cell[kind][key][2]:+.4f}]"
                    for key in ("C_on", "C_off", "D")))
    lines.append(f"R4, THE READING: {report['R4']}")
    if report.get("additions"):
        lines.append("   called for by the rules (each needs the user's OK): " + "; ".join(report["additions"]))
    if report.get("described"):
        lines.append("")
        lines.append("Described, no verdict:")
        for key, cell in report["described"].items():
            lines.append(f"   {key}: " + ", ".join(f"{k} {v}" for k, v in cell.items()))
    if report["incomplete_arms"]:
        lines.append("NOT COMPLETE, arms with fewer than ten codes: " + ", ".join(report["incomplete_arms"]))
    return "\n".join(lines)


def read(letter, workers, mock=None, tasks=100):
    import tally as T

    stage = Path(mock).resolve() if mock else S
    jobs, loss_pairs, done, unfinished, have = [], {}, [], [], {}
    for arm in (WHOLE,) + REGION:
        for seed in SEEDS:
            name = run_name(letter, arm, seed)
            text = "" if mock else S6.log_text(name)
            bundle = stage / "bundles" / f"{name}.npz"
            if not ((mock or S6.finished(text)) and bundle.exists()):
                unfinished.append(name)
                continue
            done.append((arm, name))
            have[arm, seed] = bundle
            loss_pairs.setdefault(arm, []).append((2.0, 1.0) if mock else S6.losses(text))
            jobs.append((f"{arm}_s{seed}", arm, str(bundle.relative_to(ROOT))))
            floor = stage / "bundles" / f"{name}.floor.npz"
            if floor.exists():
                jobs.append((f"f{arm}_s{seed}", "f" + arm, str(floor.relative_to(ROOT))))
            jobs.append((f"v{arm}_s{seed}", "v" + arm, str(derived(stage, name, "value").relative_to(ROOT))))
            if arm in REGION:
                jobs.append((f"b{arm}_s{seed}", "b" + arm, str(derived(stage, name, "brain").relative_to(ROOT))))
                if (WHOLE, seed) in have:
                    path = derived(stage, run_name(letter, WHOLE, seed), "join", name)
                    jobs.append((f"j{arm}_s{seed}", "j" + arm, str(path.relative_to(ROOT))))
    if not done:
        raise SystemExit("no finished test run with a bundle yet")
    e10 = json.loads((D / "causal" / "stage277" / "a10.json").read_text())
    jobs += [(f"g_{label}", "g", row["path"]) for label, row in e10.items() if label.startswith("e10_")]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(pool.map(T.one, jobs))
    names = rows[jobs[0][0]]["names"]
    if names[3] != "spot" or len(names) != 8:
        raise SystemExit(f"the bundles' factors are {names}: not this stage's eight")
    for _, bundle in have.items():
        if "stage302" not in json.loads(str(np.load(bundle, allow_pickle=True)["meta"])):
            raise SystemExit(f"{bundle} was not written by bundle302.py")
    reference = [row for label, row in rows.items() if label.startswith("g_")]
    bank = json.loads((S / "gates" / letter / "gates.json").read_text())
    pilot = json.loads((S / "pilot" / letter / "scores.json").read_text())
    check = subprocess.run([sys.executable, str(S / "mask302.py"), "check", letter, "cube"], cwd=ROOT, capture_output=True, text=True)
    gates = {
        "bank": {"passes": bool(bank["passes"] and bank["brain_bar"]),
                 "note": f"rung {letter.upper()}'s bank gates B0-B3 and S " + ("pass" if bank["passes"] else "FAIL")
                         + f"; the spot's own part from the cube {bank['read_cube_lower_view']['spot']:.2f}, brain "
                           f"{bank['read_cube_lower_view']['brain']:.2f}"},
        "pilot": {"passes": bool(all(c["passes"] for c in pilot["gates"].values())
                                 and pilot["report"]["rule"].startswith("the rung is the test bank")),
                  "note": f"the pilot held the spot in {pilot['report']['held']} of {pilot['report']['codes']} codes"},
        "M": {"passes": check.returncode == 0, "note": check.stdout.strip().splitlines()[-1] if check.stdout.strip() else "no output"},
        "C": {"passes": False, "note": "mock: not checked"} if mock else gate_c(letter, done),
        "T": {"passes": not mock and not unfinished and len(done) == 3 * len(SEEDS),
              "note": ("mock: not checked" if mock else f"{len(done)} of {3 * len(SEEDS)} runs end in DONE after step {S6.STEPS}")
              + ("" if not unfinished else "; not finished: " + ", ".join(unfinished))},
        "G": {"passes": len(reference) == 10 and all(row["complete"] for row in reference),
              "note": f"stage 277's E10 codes read complete in {sum(row['complete'] for row in reference)} of {len(reference)}"},
    }
    own = {label: row for label, row in rows.items() if label.rsplit("_s", 1)[0].removeprefix("f") in (WHOLE,) + REGION}
    report = verdicts(own, names, loss_pairs)
    words = {arm: cell["word"] for arm, cell in report["R1"].items()}
    controls = {arm: cell["passes"] for arm, cell in report["control"].items()}
    gates_pass = all(cell["passes"] for cell in gates.values())
    arm = chosen_arm(report["R1"], controls) if len(words) == 3 else None
    report["R3_arm"], report["effect"] = arm, None
    if arm and (gates_pass or mock):
        import effect302 as E

        report["effect"] = E.run({s: have[WHOLE, s] for s in SEEDS}, {s: have[arm, s] for s in SEEDS},
                                 stage / "run", workers, tasks)
    report["R3"] = r3_word(report["effect"]) if (gates_pass or mock) and len(words) == 3 else "not read"
    if gates_pass:
        report["R4"], report["additions"] = reading(words, controls, {a: c["passes"] for a, c in report["R2"].items()}, report["R3"])
    else:
        sentence, _ = reading(words, controls, {a: c["passes"] for a, c in report["R2"].items()}, report["R3"])
        report["R4"], report["additions"] = "not read: a gate fails" + (f" (mock; the rules would read: {sentence})" if mock else ""), []
    i = names.index("spot")
    described = {}
    for arm_ in (WHOLE,) + REGION:
        value = [rows[f"v{arm_}_s{s}"] for s in SEEDS if f"v{arm_}_s{s}" in rows]
        if value:
            reads = [S6.lower(r, i) for r in value]
            described[f"{arm_}, the spot's value"] = {"median read": f"{np.median(reads):.2f}",
                                                       "codes at .40 or more": int(sum(v >= HOLD for v in reads))}
    for arm_ in REGION:
        seeds = [s for s in SEEDS if f"j{arm_}_s{s}" in rows]
        if seeds:
            alone, joined = [rows[f"w_s{s}"] for s in seeds], [rows[f"j{arm_}_s{s}"] for s in seeds]
            described[f"W joined with {arm_}'s code"] = {
                "codes": len(seeds), "complete alone": int(sum(r["complete"] for r in alone)),
                "complete joined": int(sum(r["complete"] for r in joined)),
                "the spot held alone": S6.held_count(alone, names, "spot"),
                "the spot held joined": S6.held_count(joined, names, "spot")}
        beside = [rows[f"b{arm_}_s{s}"] for s in SEEDS if f"b{arm_}_s{s}" in rows]
        if beside:
            described[f"{arm_} with the true brain value beside it"] = {
                "codes": len(beside), "the spot's own part held": S6.held_count(beside, names, "spot"),
                "median read": f"{np.median([S6.lower(r, i) for r in beside]):.2f}"}
    report["described"] = described
    (stage / "run").mkdir(exist_ok=True)
    (stage / "run" / "scores.json").write_text(json.dumps({"rows": rows, "report": report, "gates": gates}, indent=1) + "\n")
    text = show(letter, report, names, gates, bool(mock))
    (stage / "run" / "read.txt").write_text(text + "\n")
    print(text)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=("read",))
    p.add_argument("letter", choices=("a", "b"))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--mock", help="a folder with stand-in bundles/ (testing; its read is no result)")
    p.add_argument("--tasks", type=int, default=100, help="R3's tasks (fewer only with --mock)")
    a = p.parse_args()
    if a.tasks != 100 and not a.mock:
        raise SystemExit("R3 uses stage 298's 100 tasks")
    read(a.letter, a.workers, a.mock, a.tasks)


if __name__ == "__main__":
    main()
