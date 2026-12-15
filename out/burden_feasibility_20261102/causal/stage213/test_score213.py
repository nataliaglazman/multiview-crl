"""Stage 213's scorer on stand-ins (no ADNI data, no torch).

1. R213's verdicts on either side of .02, with intervals crossing zero, in 1, 2 and 3 seeds.
2. End to end on stage 197's stand-in builder (a fake 2 mm bank on a 40^3 grid, 112 subjects, a fake stage 156 work
   folder), with 256 boxes made by stage 156's geometric on the stand-in domain, a stage 212 report made with
   score212's own readout, and stand-in exports in box_infonce.py's format (trained: each box's T1 and FLAIR
   components, so they read about as the bar does; untrained: noise). Every check passes, every part of the report
   is there, no ID-like string appears and the rules print. The reads at n = 112 mean nothing.
3. The checks bite: a stage 212 read moved by .01, a code that is not finite, and an export whose subjects are out of
   the bank's order each stop the job.

    python test_score213.py OUT_DIR
"""

import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage212"), str(HERE.parent / "stage197")]
import test_score197 as T7  # noqa: E402  (puts stage197, stage179, stage156 and the repo's folder on sys.path)
import crop_gate as G  # noqa: E402
import region_adni as R  # noqa: E402
import score212 as SC2  # noqa: E402
import score213 as SC  # noqa: E402

SPLITS = ("train", "val", "test")


def test_verdicts():
    def v(*gains, g="MTL"):
        seeds = {h: {str(s): {"gain": gn, "interval": [lo, hi]} for s, (gn, lo, hi) in zip(SC.SEEDS, gains)}
                 for h in SC.RULE_GROUPS}
        return SC.verdicts(seeds)["groups"][g]

    up, flat, cross, down = (0.03, 0.01, 0.05), (0.01, -0.01, 0.03), (0.03, -0.001, 0.06), (-0.03, -0.05, -0.01)
    assert v(up, up, flat)["verdict"] == "the learned box codes read more than the box's T1 components"
    assert v(up, cross, flat)["verdict"] == "no different"  # one seed beats; the interval of the second crosses zero
    assert v(up, up, up)["beats"] == 3
    assert v(down, down, up)["verdict"] == "less"
    assert v(down, flat, up)["verdict"] == "no different"
    assert v(up, flat, flat)["calls"] == {"42": "beats", "1": "no", "2": "no"}
    print("verdicts: 2 or 3 seeds beat -> more; 2 or 3 worse -> less; otherwise no different; intervals must clear zero")


def build(out):
    bank, work = T7.build(out)
    x = np.load(bank / "train_t1.npy").astype(np.float32)
    fl = np.load(bank / "train_flair.npy").astype(np.float32)
    sd = np.maximum(x.std(0), fl.std(0))
    domain = sd > R.DOMAIN * sd.max()
    labels = R.geometric(domain, 256)
    np.savez_compressed(out / "parcels212.npz", domain=domain, GEO256=labels)
    # stage 212's report for these boxes, with score212's own readout
    z, _, _, _ = R.load_work(work)
    groups = R.column_groups()
    unique = R.unique_parts(z, groups, 8)
    targets, cols = [], {}
    for kind, src in (("raw", z), ("unique", unique)):
        for g in SC.READ_GROUPS:
            ms = list(range(len(targets), len(targets) + len(groups[g])))
            targets += [src[:, j] for j in groups[g]]
            cols[(kind, g)] = (ms, src[:, groups[g]].var(0))
    targets = np.column_stack(targets)
    t = np.column_stack([G.standardized(targets[:, j].reshape(-1, 1))[:, 0] for j in range(targets.shape[1])])
    where = R.bank_index(bank)
    ids = list(where)
    flat = labels[domain]
    reads, comps = {}, {}
    for view, key in (("t1", "t1"), ("flair", "flair")):
        dom = {sp: np.concatenate([np.load(bank / f"{sp}_{key}.npy").astype(np.float32)[:, domain]]) for sp in SPLITS}
        for c, v in SC2.parcel_names("GEO256", labels).items():
            idx = np.flatnonzero(flat == v)
            per = {sp: dom[sp][:, idx] for sp in SPLITS}
            comps[(view, v)] = {sp: R.pcs(per["train"], per[sp]) for sp in SPLITS}
            if view == "t1":
                rows = np.stack([per[where[s][0]][where[s][1]] for s in ids])
                r = SC2.read_parcel(c, per["train"], rows, targets)
                reads[c] = SC2.reads_of(t, r["pred"], cols)
    a156 = json.loads((out / "stage156_score.json").read_text())["sets"]["ANAT"]["step_a"]["regions"]
    (out / "stage212_score.json").write_text(json.dumps({
        "sets": {"GEO256": {"reads": reads}},
        "mask": {g: {"stage156": a156[c]["T1"]["unique"][g]} for c, g in (("MT", "MTL"), ("DG", "DGM"))}}))
    # stand-in exports in box_infonce.py's format, and run logs
    rng = np.random.default_rng(213)
    exports, runs = out / "exports", out / "runs"
    exports.mkdir(exist_ok=True)
    for s in SC.SEEDS:
        for kind in ("trained", "untrained"):
            arrays = {}
            for sp in SPLITS:
                m = len(np.load(bank / f"{sp}_ids.npy", allow_pickle=True))
                for view in ("t1", "flair"):
                    if kind == "trained":
                        arrays[f"{sp}_{view}"] = np.stack([comps[(view, v)][sp][:, :32] for v in range(256)], 1) + \
                            0.01 * rng.standard_normal((m, 256, 32))
                    else:
                        arrays[f"{sp}_{view}"] = rng.standard_normal((m, 256, 32))
                arrays[f"{sp}_ids"] = np.load(bank / f"{sp}_ids.npy", allow_pickle=True).astype(str)
            meta = {"run": f"s{s}", "untrained": kind == "untrained", "boxes": 256, "units": 32, "seed": s}
            np.savez(exports / f"s{s}_{kind}.npz", meta=json.dumps(meta),
                     **{k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in arrays.items()})
        (runs / f"s{s}").mkdir(parents=True, exist_ok=True)
        recs = [{"step": st, "train_loss": 9.0 - st / 1000, "fit_loss": 8.0, "fit_top1": 0.2, "val_loss": 8.5,
                 "val_top1": 0.1, "seconds": st / 10} for st in (1000, 2000)]
        (runs / f"s{s}" / "log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return bank, work


def args(out, work, name, cached="stage212_score.json", exports="exports"):
    return [str(out / name), "--work", str(work), "--bank", str(out / "bank"), "--parcels", str(out / "parcels212.npz"),
            "--cached212", str(out / cached), "--exports", str(out / exports), "--runs", str(out / "runs"),
            "--crops", str(out / "crops_anat.npz"), "--jobs", "8", "--subjects-from-bank"]


def test_end_to_end(out):
    bank, work = build(out)
    SC.VENT_RAW_CHECK = -1.0  # the stand-in's reads mean nothing
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("bar_check", "masks", "reads", "families", "picks_described", "vent_check", "gains", "acquisition",
                 "curves", "r213"):
        assert part in rep, f"the report lacks {part}"
    assert rep["bar_check"]["max_diff"] < 1e-9 and rep["bar_check"]["boxes"] == 256
    tags = {"PCA"} | {f"s{s}_trained_{v}" for s in SC.SEEDS for v in SC.VIEWS} | {f"s{s}_untrained_t1" for s in SC.SEEDS}
    assert set(rep["families"]) == tags
    for g in SC.RULE_GROUPS:
        for s in SC.SEEDS:
            d = rep["gains"][g][str(s)]
            assert d["interval"][0] <= d["gain"] + 1e-9 or d["interval"][0] <= d["interval"][1]
            assert len(rep["families"][f"s{s}_trained_t1"]["unique"][g]["picks"]) == 5
    assert len(rep["acquisition"]) == 6 and len(rep["curves"]) == 3
    assert "_S_" not in json.dumps(rep), "an ID-like string in the report"
    assert "rule R213:" in (out / "rules.txt").read_text()
    print(f"end to end: passes; {rep['r213']['verdict']} (stand-in, n = 112)")
    return work


def expect_stop(out, work, name, words, **kw):
    try:
        SC.main(args(out, work, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    rep = json.loads((out / name).read_text())
    assert words in rep["stopped"], rep["stopped"]
    return rep


def test_checks_bite(out, work):
    c = json.loads((out / "stage212_score.json").read_text())
    c["sets"]["GEO256"]["reads"]["GEO256_007"]["unique"]["DGM"] += 0.01
    (out / "stage212_moved.json").write_text(json.dumps(c))
    rep = expect_stop(out, work, "score_bad212.json", "do not reproduce stage 212", cached="stage212_moved.json")
    assert "GEO256_007" in rep["bar_check"]["worst"] and "families" not in rep

    for tag, change in (("nan", "not finite"), ("order", "bank's order")):
        bad = out / f"exports_{tag}"
        shutil.copytree(out / "exports", bad, dirs_exist_ok=True)
        e = dict(np.load(bad / "s1_trained.npz"))
        if tag == "nan":
            e["val_t1"] = e["val_t1"].copy()
            e["val_t1"][0, 3, 0] = np.nan
        else:
            e["test_ids"] = e["test_ids"][[1, 0] + list(range(2, len(e["test_ids"])))]
        np.savez(bad / "s1_trained.npz", **e)
        rep = expect_stop(out, work, f"score_bad_{tag}.json", change, exports=f"exports_{tag}")
        assert "families" not in rep
    print("checks bite: a stage 212 read moved by .01, a code that is not finite and subjects out of order each stop")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_verdicts()
    work = test_end_to_end(out)
    test_checks_bite(out, work)
    print("TEST SCORE213 PASSES")
