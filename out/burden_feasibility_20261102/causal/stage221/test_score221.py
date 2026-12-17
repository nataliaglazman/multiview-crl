"""Stage 221's scorer on stand-ins, after amendment A1 (no ADNI data).

1. The width, with the paper's procedure (stage 90 B''s shared part, chart_check's charts and certificate): a box whose
   two views carry two latents and curves of them (as an InfoNCE code does) shares several directions and charts to
   width 2; a box with nothing shared has no shared part.
2. Blocks across seeds: smooth invertible maps of the same latents agree (kernel ridge R2 high); unrelated blocks do
   not. Global share: a block driven by a factor every box shares is mostly global; one with its own factor is not.
3. R221's verdict on either side of its two lines, and the codes' choice from stage 218's verdicts.
4. End to end on stage 213's stand-in world (a fake 2 mm bank, 256 boxes, stand-in exports, n = 112; widths up to 2
   and one restart, for time): the report is complete, the blocks are written, no ID-like string appears and the
   rules print; a stopped stage 218 and a non-finite code each stop the job.

    python test_score221.py OUT_DIR
"""

import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / "stage213"), str(HERE.parent / "stage212"), str(HERE.parent / "stage197"),
                str(D), str(D.parent / "regional_pilot_20261028" / "shim")]
import test_score213 as T3  # noqa: E402  (stage 213's stand-in world; puts stage197, 179, 156 on sys.path)
import score221 as SC  # noqa: E402

N_TR, N_HO = 1121, 431


def curved_views(rng, latents, units=32, noise=0.3):
    n = N_TR + N_HO
    z = rng.standard_normal((n, latents))
    f = np.column_stack([z, np.sin(z), z ** 2 - 1])
    x = f @ rng.standard_normal((f.shape[1], units)) + noise * rng.standard_normal((n, units))
    y = f @ rng.standard_normal((f.shape[1], units)) + noise * rng.standard_normal((n, units))
    return x, y, z


def test_width():
    rng = np.random.default_rng(0)
    x, y, z = curved_views(rng, 2)
    t0 = time.time()
    row, block = SC.box_width(7, x[:N_TR], y[:N_TR], x[N_TR:], y[N_TR:])
    assert row["shared"] >= 4 and row["width_kind"] == "chart" and row["width"] == 2, row
    assert block.shape == (N_TR + N_HO, 2) and np.isfinite(block).all()
    held = slice(N_TR, None)
    r2 = SC.block_r2(block, z, np.arange(N_TR), np.arange(N_TR, N_TR + N_HO))
    assert r2 > 0.8, r2
    x2, y2 = rng.standard_normal((N_TR + N_HO, 32)), rng.standard_normal((N_TR + N_HO, 32))
    row2, block2 = SC.box_width(8, x2[:N_TR], y2[:N_TR], x2[N_TR:], y2[N_TR:])
    assert row2["shared"] == 0 and row2["width"] == 0 and block2 is None, row2
    print(f"width: two latents with curves share {row['shared']} directions and chart to width {row['width']} "
          f"(bounds {row['bounds']}); the block holds the latents (held-out R2 {r2:.2f}); nothing shared: no shared "
          f"part ({time.time() - t0:.0f} s)")


def test_agreement_and_global():
    rng = np.random.default_rng(1)
    n_tr, n_ho = 800, 300
    train, held = np.arange(n_tr), np.arange(n_tr, n_tr + n_ho)
    n = n_tr + n_ho
    z = rng.standard_normal((n, 2))
    # smooth invertible maps (Jacobians near the identity), as two seeds' chart codes would differ; sharper maps
    # (a saturating tanh, a cubic) read about .68 here, the limit noted in amendment A1
    a = np.column_stack([z[:, 0] + 0.3 * np.sin(2 * z[:, 1]), z[:, 1] + 0.3 * np.tanh(z[:, 0])])
    b = np.column_stack([z[:, 0] - 0.5 * z[:, 1], z[:, 1] + 0.2 * z[:, 0] + 0.1 * np.sin(z[:, 0])])
    r_same = SC.block_r2(a, b, train, held)
    r_other = SC.block_r2(a, rng.standard_normal((n, 2)), train, held)
    assert r_same > 0.9 and r_other < 0.05, (r_same, r_other)
    g = rng.standard_normal(n)
    blocks = {k: np.column_stack([g + 0.3 * rng.standard_normal(n), g + 0.3 * rng.standard_normal(n)]) for k in range(20)}
    blocks[20] = rng.standard_normal((n, 2))
    share0, share20 = SC.global_share(blocks, 0, train, held), SC.global_share(blocks, 20, train, held)
    assert share0 > 0.8 and share20 < 0.05, (share0, share20)
    blocks[21] = np.column_stack([g + rng.standard_normal(n), rng.standard_normal(n), rng.standard_normal(n)])
    fast = SC.global_shares(blocks, train, held, 4)
    gap = max(abs(fast[k] - SC.global_share(blocks, k, train, held)) for k in blocks)
    assert gap < 1e-9, gap
    print(f"blocks across seeds: two smooth invertible maps of the same latents R2 {r_same:.3f}, unrelated {r_other:.3f}; "
          f"global share: a shared factor {share0:.2f}, a box's own factor {share20:.2f}; in parallel the same "
          f"(largest gap {gap:.1e})")


def test_verdict_and_choice(out):
    def v(shares, ag):
        widths = {s: {b: (1 if b < shares[i] * 10 else 0) for b in range(10)} for i, s in enumerate(SC.SEEDS)}
        return SC.verdict(widths, {b: ag for b in range(4)})

    assert v((0.6, 0.5, 0.9), 0.75)["verdict"] == "the features go to the causal stage"
    assert v((0.6, 0.4, 0.9), 0.75)["verdict"] == "they do not"
    assert v((0.6, 0.6, 0.9), 0.65)["verdict"] == "they do not"
    for verdicts, want in (({"R218 MTL": "no different", "R218 DGM": "longer training improves"}, "160k"),
                           ({"R218 MTL": "no different", "R218 DGM": "longer training lowers it"}, "80k")):
        p = out / "fake218.json"
        p.write_text(json.dumps({"rules": {"rules": {k: {"verdict": x} for k, x in verdicts.items()}}}))
        assert SC.choose(p)[0] == want
    print("verdict: both lines needed; codes: 160,000 steps unless stage 218 reads 'lowers it'")


def build(out):
    bank, work = T3.build(out)
    ex = out / "exports"
    for d, tag in ((out / "long", "160k"), (out / "fallback", "80k")):
        d.mkdir(exist_ok=True)
        for s in SC.SEEDS:
            shutil.copy(ex / f"s{s}_trained.npz", d / f"s{s}_{tag}.npz")
    (out / "s218.json").write_text(json.dumps({"rules": {"rules": {"R218 MTL": {"verdict": "no different"},
                                                                   "R218 DGM": {"verdict": "no different"}}}}))
    return bank, work


def args(out, work, name, s218="s218.json", long="long"):
    return [str(out / name), "--stage218", str(out / s218), "--long", str(out / long), "--fallback",
            str(out / "fallback"), "--work", str(work), "--bank", str(out / "bank"), "--features-out",
            str(out / f"{name}.features"), "--jobs", "8", "--subjects-from-bank"]


def expect_stop(argv, words):
    try:
        SC.main(argv)
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads(Path(argv[0]).read_text())["stopped"]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_agreement_and_global()
    test_verdict_and_choice(out)
    test_width()
    bank, work = build(out)
    SC.MAX_WIDTH, SC.RESTARTS = 2, 1  # the stand-in run's time; the real job charts widths 1-8 with 3 restarts
    t0 = time.time()
    SC.main(args(out, work, "score.json"))
    SC.main(["rules", str(out / "score.json"), "--summary", str(out / "rules.txt")])
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("codes", "r221", "boxes", "seed_agreement", "global_share", "naming", "group_boxes", "anchors"):
        assert part in rep, f"the report lacks {part}"
    assert rep["codes"]["length"] == "160k" and len(rep["boxes"]["42"]) == 256 and rep["max_width"] == 2
    f = np.load(out / "score.json.features" / "features_s42.npz")
    assert len(f["ids"]) == 112
    assert "_S_" not in json.dumps(rep) and "rule R221:" in (out / "rules.txt").read_text()
    kinds = {}
    for x in rep["boxes"]["42"].values():
        kinds[x["width_kind"]] = kinds.get(x["width_kind"], 0) + 1
    print(f"end to end: passes in {time.time() - t0:.0f} s; seed 42 kinds {kinds}; {rep['r221']['verdict']} "
          "(stand-in, n = 112)")
    (out / "s218_stopped.json").write_text(json.dumps({"stopped": "a check failed"}))
    expect_stop(args(out, work, "bad218.json", s218="s218_stopped.json"), "cannot be read")
    bad = out / "long_bad"
    shutil.copytree(out / "long", bad, dirs_exist_ok=True)
    e = dict(np.load(bad / "s1_160k.npz"))
    e["test_flair"] = e["test_flair"].copy()
    e["test_flair"][3, 7, 2] = np.inf
    np.savez(bad / "s1_160k.npz", **e)
    expect_stop(args(out, work, "badcode.json", long="long_bad"), "not finite")
    print("checks: a stopped stage 218 and a non-finite code each stop the job")
    print("TEST SCORE221 PASSES")
