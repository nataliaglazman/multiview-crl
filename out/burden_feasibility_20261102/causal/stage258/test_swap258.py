"""Stage 258's stand-in test (rules in causal/stage258/NOTES.md): must pass before burden-s258 is submitted.

  1. on a copy of stage 248's stand-in run (64 made-up subjects in ADNI's layout, stage 220's trainer copy, checkpoints
     at steps 4, 8, 12), swap258.py measure reproduces every stage 248 figure of stage 248's own test score (G0
     passes), and its swapped-in ranks equal a recomputation through warm.features and warm.recalibrated_pool;
  2. G0 fails on that score with one figure moved by one neighbour's worth;
  3. on made-up codes, swaps planted at known ranks are read back exactly; a code against itself has no swaps;
  4. the rules read made-up S values as written, edges included;
  5. no planted subject ID reaches the outputs, and a report holding one is not written.

  python causal/stage258/test_swap258.py WORKDIR SOURCE

SOURCE is stage 248's test folder (its bank, runs and score.json); it is read, never written. Run from the repo root
with this folder, stage 248's, stage 220's and the stage root first on PYTHONPATH.
"""

import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUN_NAME = "standin_codebatch_c20_s42"
CHECKPOINTS = (4, 8, 12)
THREADS = 6  # stage 248's test score was computed with 6 CPU threads

sys.path[:0] = [str(HERE), str(HERE.parent / "stage248")]
import overlap248 as o248  # noqa: E402
import swap258  # noqa: E402


def check(ok, text, results):
    results.append((bool(ok), text))
    print(("PASS " if ok else "FAIL ") + text, flush=True)


def copy_stand_in(source, work):
    """The stand-in bank and run, copied; the copied report's paths point at the copies."""
    bank, run = work / "bank", work / "runs" / RUN_NAME
    if not bank.exists():
        shutil.copytree(source / "bank", bank)
    if not run.exists():
        shutil.copytree(source / "runs" / RUN_NAME, run)
        report = json.loads((run / "report.json").read_text())
        report["args"]["bank"], report["args"]["out"] = str(bank), str(run)
        (run / "report.json").write_text(json.dumps(report, indent=1))
    return bank, run


def measure(bank, run, anchor, out, group="standin"):
    cmd = [sys.executable, str(HERE / "swap258.py"), "measure", str(out), "--bank", str(bank), "--anchor", str(anchor),
           "--threads", str(THREADS), "--group", group, ",".join(map(str, CHECKPOINTS)), str(run)]
    return subprocess.run(cmd, capture_output=True, text=True)


def recompute(bank, run):
    """Per checkpoint: (nn_s, nn_r, ranks) through features() with the stored pool and with recalibrated_pool."""
    import code_audit
    import data.cluster_batches as cb
    import torch
    import warm

    torch.set_num_threads(THREADS)
    report, residual, checkpoints = o248.load_checkpoints(run, list(CHECKPOINTS), "cpu")
    train = warm.Bank(str(bank), "train", report["args"]["t1key"], None, residual, real=True)
    assert code_audit.warm is warm
    out = {}
    for step, model, pool in checkpoints:
        stored = warm.features(model, train, "cpu", pool=pool)["code"]
        fresh = warm.recalibrated_pool(model, pool, train, "cpu")
        recomputed = warm.features(model, train, "cpu", pool=fresh)["code"]
        joined = np.concatenate(recomputed, 1)
        z = cb.standardize(joined)
        d = ((z[:, None, :] - z[None, :, :]) ** 2).sum(-1)
        np.fill_diagonal(d, -np.inf)
        ranks = np.empty((len(d), len(d)), dtype=np.int64)
        ranks[np.arange(len(d))[:, None], np.argsort(d, axis=1, kind="stable")] = np.arange(len(d))[None, :]
        out[step] = (cb.nearest_neighbours(np.concatenate(stored, 1), 31), cb.nearest_neighbours(joined, 31), ranks)
    return out


def test_stand_in(work, source, results):
    bank, run = copy_stand_in(source, work)
    anchor = source / "score.json"
    done = measure(bank, run, anchor, work / "score.json")
    check(done.returncode == 0, f"measure runs on the stand-in (exit {done.returncode})", results)
    if done.returncode:
        print(done.stdout[-3000:], done.stderr[-3000:])
        return None
    score = json.loads((work / "score.json").read_text())
    rows = score["groups"]["standin"]["runs"][RUN_NAME]
    for step in CHECKPOINTS:
        g0 = rows["checkpoints"][str(step)]["G0"]
        check(g0["passes"], f"G0 passes at step {step} (largest exact-figure difference "
                            f"{max(v for k, v in g0['largest'].items() if 'mean' not in k and 'top1' not in k):.1e})",
              results)
    check(rows["G0_drift"]["passes"], "G0 passes on training's drift (4 -> 8, 8 -> 12)", results)
    mine = recompute(bank, run)
    for step in CHECKPOINTS:
        nn_s, nn_r, ranks = mine[step]
        i, j = swap258.swapped_pairs(nn_s, nn_r)
        direct = swap258.swap_summary(ranks[i, j])
        row = rows["checkpoints"][str(step)]["swapped"]
        same = all(direct[k] == row[k] for k in ("count", "median", "q75", "q90", "mean", "share_le_62"))
        check(same, f"step {step}: swapped-in ranks equal the recomputation through features() "
                    f"({direct['count']} swaps, S {direct['median']})", results)
    return score, anchor


def test_g0_fails(score, anchor, results):
    theirs = json.loads(Path(anchor).read_text())
    run = ("standin", RUN_NAME)

    def moved(change):
        a = copy.deepcopy(theirs)
        change(a["groups"][run[0]]["runs"][run[1]])
        s = copy.deepcopy(score)
        swap258.gate_g0(s, a)
        return s["groups"][run[0]]["runs"][run[1]]

    def bump(path, by):
        def change(r):
            d = r["checkpoints"]["8"]
            for key in path[:-1]:
                d = d[key]
            d[path[-1]] += by
        return change

    for path, by, what in [(("overlap", "median"), 1 / 31, "O's median by 1/31"),
                           (("rank", "median"), 1.0, "K's median by one rank"),
                           (("overlap", "mean"), 1 / 31 / 64 * 2.5, "O's mean by about .0013"),
                           (("top1_train_all", "stored"), 3 / 1000, "stored top-1 by .003"),
                           (("gauge_noise", "overlap_lowest"), 1 / 31, "gauge noise's lowest O by 1/31")]:
        r = moved(bump(path, by))
        check(not r["checkpoints"]["8"]["G0"]["passes"] and r["checkpoints"]["4"]["G0"]["passes"],
              f"G0 fails at step 8 only, on {what}", results)

    def drift(r):
        r["drift"]["4"] += 1 / 31

    check(not moved(drift)["G0_drift"]["passes"], "G0 fails on a drift moved by 1/31", results)

    def missing(r):
        del r["checkpoints"]["12"]

    check(not moved(missing)["checkpoints"]["12"]["G0"]["passes"], "G0 fails on a checkpoint with no stage 248 figure",
          results)


def test_planted(results):
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 12))
    ranks = o248.rank_matrix(x)
    dist = swap258.distance_matrix(x)
    order = swap258.by_rank(ranks)
    check(all((order[i, 1:] == np.argsort(np.where(np.arange(300) == i, np.inf, dist[i]), kind="stable")[:-1]).all()
              for i in range(0, 300, 37)), "rank order follows the rebuild's distances", results)
    nn_r = order[:, 1:32]
    for name, planted in [("near", np.arange(40, 48)), ("far", np.arange(150, 158)), ("mixed", np.r_[33:37, 250:254])]:
        nn_s = np.concatenate([order[:, 1:24], order[:, planted]], axis=1)
        m, _ = swap258.swap_measures(ranks, dist, nn_s, nn_r)
        i, j = swap258.swapped_pairs(nn_s, nn_r)
        back = np.sort(ranks[i, j].reshape(300, 8), axis=1)
        check((back == planted[None, :]).all() and m["swapped"]["median"] == float(np.median(planted))
              and m["swapped"]["share_le_62"] == float(np.mean(planted <= 62))
              and m["swapped"]["share_le_112"] == float(np.mean(planted <= 112))
              and m["reach"]["median"] == planted.max() and m["swapped"]["ratio_median"] >= 1,
              f"planted {name} swaps (ranks {planted.min()}-{planted.max()}) read back exactly: S "
              f"{m['swapped']['median']}, F62 {m['swapped']['share_le_62']:.2f}, ratio {m['swapped']['ratio_median']:.3f}",
              results)
        k = o248.median_rank_per_subject(ranks, nn_s)
        check(np.median(k) == 16, f"  while stage 248's K reads {np.median(k):.0f} for the same {name} swaps", results)
    m, _ = swap258.swap_measures(ranks, dist, nn_r, nn_r)
    check(m["swapped"]["count"] == 0 and m["swapped"]["median"] is None and m["reach"]["median"] == 31,
          "a code against itself: no swaps, S reported as none, reach 31", results)


def fake_score(s_by_run, g0=True, drop=None):
    runs = {}
    for name, values in s_by_run.items():
        cps = {str(s): {"swapped": {"median": v}, "G0": {"passes": g0}} for s, v in zip(swap258.RULE_STEPS, values)}
        if drop and name in drop:
            cps.pop(str(drop[name]))
        runs[name] = {"checkpoints": cps, "G0_drift": {"passes": True}}
    return {"groups": {"cv": {"runs": runs}}}


def test_rules(results):
    nine = lambda v: [v] * 9  # noqa: E731
    cases = [
        ("every S 50", {"a": nine(50), "b": nine(50), "c": nine(50)}, {}, "near"),
        ("every S exactly 62", {"a": nine(62), "b": nine(62), "c": nine(62)}, {}, "near"),
        ("one S 63", {"a": nine(50), "b": nine(50), "c": [63] + [50] * 8}, {}, "in between"),
        ("a checkpoint with no swaps, the rest 50", {"a": [None] + [50] * 8, "b": nine(50), "c": nine(50)}, {}, "near"),
        ("5 of 9 at 112 in two seeds", {"a": [112] * 5 + [50] * 4, "b": [200] * 5 + [50] * 4, "c": nine(50)}, {},
         "far"),
        ("5 of 9 at 120 in one seed", {"a": [120] * 5 + [50] * 4, "b": [120] * 4 + [50] * 5, "c": nine(50)}, {},
         "in between"),
        ("4 of 9 at 500 in all seeds", {"a": [500] * 4 + [50] * 5, "b": [500] * 4 + [50] * 5,
                                        "c": [500] * 4 + [50] * 5}, {}, "in between"),
        ("a seed without step 18,000", {"a": nine(50), "b": nine(50), "c": nine(50)}, {"drop": {"c": 18000}},
         "incomplete"),
    ]
    for what, s, extra, want in cases:
        got = swap258.read_rules(fake_score(s, drop=extra.get("drop")))["R258"]
        check(got == want, f"rules: {what} -> {got}", results)
    got = swap258.read_rules(fake_score({"a": nine(50), "b": nine(50), "c": nine(50)}, g0=False))
    check(got["R258"] is None and "G0" in got["why"], "rules: G0 failing in A -> no reading", results)


def test_ids(work, source, score, results):
    ids = [str(v) for v in np.load(source / "bank" / "train_ids.npy", allow_pickle=False)]
    check(all(swap258.ID_PATTERN.fullmatch(v) for v in ids[:5]), f"the stand-in bank plants ADNI-format IDs ({ids[0]})",
          results)
    done = subprocess.run([sys.executable, str(HERE / "swap258.py"), "rules", str(work / "score.json"), "--summary",
                           str(work / "rules.txt")], capture_output=True, text=True)
    check(done.returncode == 0, "rules runs on the stand-in score", results)
    texts = [(work / f).read_text() for f in ("score.json", "rules.txt")]
    check(not any(v in t for v in ids for t in texts) and not any(swap258.ID_PATTERN.search(t) for t in texts),
          "no subject ID in score.json or rules.txt", results)
    bad = work / "score_id.json"
    done = measure(work / "bank", work / "runs" / RUN_NAME, source / "score.json", bad, group=ids[0])
    check(done.returncode != 0 and not bad.exists() and "subject ID" in done.stderr + done.stdout,
          "a report holding a subject ID is not written", results)


def main():
    work, source = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    work.mkdir(parents=True, exist_ok=True)
    results = []
    out = test_stand_in(work, source, results)
    if out is not None:
        test_g0_fails(*out, results)
    test_planted(results)
    test_rules(results)
    if out is not None:
        test_ids(work, source, out[0], results)
    passed = sum(ok for ok, _ in results)
    print(f"{passed} of {len(results)} checks pass")
    print("TEST SWAP258 PASSES" if passed == len(results) else "TEST SWAP258 FAILS")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
