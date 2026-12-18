"""Stage 264's tests on made-up data (no ADNI data). Each part ends with "TEST264 <part> PASSES with <score264.py's
checksum>"; submit_s264.sh requires both parts to have passed on the code it copies.
    python test_score264.py basics
    python test_score264.py standin OUT_DIR      (OUT_DIR: a new folder, removed when the part passes)
basics: the measures, the words, and stage 221's own functions against score264's use of them.
standin: made-up banks with a known answer (twins worse, the same, better), the stand-in stage 221 report made by stage
221's own functions, every gate made to fail once.
"""

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CHECKSUMS = f"score264.py {hashlib.sha256((HERE / 'score264.py').read_bytes()).hexdigest()[:12]}"

import score221 as S221  # noqa: E402
import score264 as S  # noqa: E402

JOBS = int(os.environ.get("JOBS", "2"))
SIZES = {"train": 400, "val": 120, "test": 80}
BOXES_TEST, LATENTS = 6, 6


def say(text):
    print(text, flush=True)


# --- basics ----------------------------------------------------------------------------------------------------------


def test_measures():
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(0)
    n = 50
    y = rng.normal(size=(n, 3))
    yh = y + rng.normal(scale=0.5, size=(n, 3))
    counts = S.counts_matrix(n, resamples=20, seed=1)
    assert counts.shape == (21, n) and np.all(counts[0] == 1) and np.all(counts.sum(1) == n)
    v = S.unit_mean(y, yh, counts)
    assert abs(v[0] - r2_score(y, yh, multioutput="raw_values").mean()) < 1e-12
    rows = np.repeat(np.arange(n), counts[5].astype(int))
    assert abs(v[5] - r2_score(y[rows], yh[rows], multioutput="raw_values").mean()) < 1e-10
    p, lo, hi = S.interval(np.r_[0.3, np.linspace(0, 1, 401)])
    assert p == 0.3 and abs(lo - 0.025) < 1e-9 and abs(hi - 0.975) < 1e-9
    say("measures: R2 per column averaged, point and resamples, as scikit-learn's")


def test_words():
    w = S.seed_word
    assert w(0.06, 0.01, 0.10) == "more" and w(-0.06, -0.10, -0.01) == "less"
    assert w(0.06, -0.01, 0.08) == "neither" and w(0.04, 0.02, 0.06) == "neither"
    assert w(0.08, 0.001, 0.12) == "more" and w(0.70, 0.60, 0.85) == "more"  # A3: a wide interval clear of zero
    assert w(0.02, -0.06, 0.07) == "unresolved (interval wider than +-.05)" and w(0.06, -0.01, 0.08) == "neither"
    more, less, small, wide = (0.08, 0.06, 0.10), (-0.08, -0.10, -0.06), (0.01, -0.01, 0.03), (0.02, -0.06, 0.07)
    assert S.verdict({"a": more, "b": more, "c": small}) == "training raises seed agreement"
    assert S.verdict({"a": less, "b": less, "c": more}) == "training lowers seed agreement"
    assert S.verdict({"a": more, "b": small, "c": less}) == "training changes seed agreement by less than .05"
    assert S.verdict({"a": wide, "b": wide, "c": more}) == "unresolved"
    assert S.grid_share({"seen": 19, "large end": 19}) is None and S.grid_share({"seen": 20, "large end": 3}) == 0.15
    assert S.reader_digest() == S.READER_SHA
    say("words: the margin, the interval, two of three seeds, amendments A1 and A3, the grid's end; reader W's digest")


def made_up_box(rng, n, noise, latents=LATENTS, z=None):
    """A box's (T1-side, FLAIR-side) code: tanh of the shared latents' own mixtures, plus noise."""
    z = rng.normal(size=(n, LATENTS)) if z is None else z

    def view():
        a = rng.normal(size=(latents, S.UNITS)) * 1.5 / np.sqrt(latents)
        return np.tanh(z[:, :latents] @ a) + noise * rng.normal(size=(n, S.UNITS))

    return view(), view()


def test_stage221_functions():
    """score264's shared part is stage 221's box_width without its charts; its W read of several targets at once equals
    W per target; read_box's old reader is stage 221's block_r2."""
    import core257

    rng = np.random.default_rng(2)
    n, n_tr = 500, 380
    tr, te = np.arange(n_tr), np.arange(n_tr, n)
    t1, fl = made_up_box(rng, n, 0.3)
    block, info = S.shared_part(t1, fl, tr, te)
    row, block221 = S221.box_width(0, t1[tr], fl[tr], t1[te], fl[te], max_width=0, restarts=1)
    assert np.array_equal(block, block221), "the shared part is not box_width's block"
    assert info["kept"] == row["shared"] == block.shape[1] > 0, (info["kept"], row["shared"])
    assert [round(x, 4) for x in info["agreement"][:10]] == row["agreement"]
    assert [round(x, 4) for x in info["null95"][:10]] == row["null95"]
    x, y1, y2 = block, rng.normal(size=(n, 3)) + block[:, :1], rng.normal(size=(n, 2)) - block[:, 1:2]
    both, picks = S.w_predict(x, np.hstack([y1, y2]), tr, te)
    one, p1 = S.w_predict(x, y1, tr, te)
    two, p2 = S.w_predict(x, y2, tr, te)
    assert np.abs(both - np.hstack([one, two])).max() < 1e-10 and picks == p1 + p2
    mu = y1[tr].mean(0)
    direct = core257.read(x, {}, [y1[tr] - mu], [(tr, te)])[None]
    assert np.abs(direct["pred"][te] + mu - one).max() < 1e-12
    say("stage 221's functions: the shared part equals box_width's (no charts); W on joined targets equals W per target "
        "and core257.read")


def test_read_box():
    rng = np.random.default_rng(3)
    n, n_tr = 500, 380
    tr, te = np.arange(n_tr), np.arange(n_tr, n)
    z = rng.normal(size=(n, LATENTS))
    parts = {}
    for kind, noise, latents in (("trained", 0.1, 6), ("twin", 2.0, 2)):
        for s in S.SEEDS:
            parts[(kind, s)] = S.shared_part(*made_up_box(rng, n, noise, latents, z), tr, te)[0]
    counts = S.counts_matrix(len(te), resamples=50)
    r = S.read_box(7, parts, tr, te, counts)
    assert r["k"] == min(p.shape[1] for p in parts.values()) >= 1
    assert set(r["W"]) == set(r["old"]) == {f"{k}|{m}" for k in S.KINDS for m in S.READS}
    for key, v in r["W"].items():
        assert set(v) == {f"s{s}" for s in S.SEEDS} and all(x.shape == (51,) for x in v.values()), key
    k = r["k"]
    want = np.mean([S221.block_r2(parts[("twin", 1)], parts[("twin", 42)][:, :k], tr, te),
                    S221.block_r2(parts[("twin", 2)], parts[("twin", 42)][:, :k], tr, te)])
    assert abs(r["old"]["twin|matched"]["s42"] - want) < 1e-12
    for kind in S.KINDS:  # the matched read equals W reading the cut targets alone (W chooses per column)
        alone = []
        for src in (1, 2):
            pred, _ = S.w_predict(parts[(kind, src)], parts[(kind, 42)][:, :k], tr, te)
            alone.append(S.unit_mean(parts[(kind, 42)][te][:, :k], pred, counts))
        assert np.abs(np.mean(alone, axis=0) - r["W"][f"{kind}|matched"]["s42"]).max() < 1e-10, kind
    assert r["W"]["trained|matched"]["s42"][0] > 0.8, "six clean shared latents should be found by the other seeds"
    d = S.box_d(r, "matched")
    assert d > 0.1, f"trained should agree more than the noisy twins here ({d:.3f})"
    t = r["tally"]["trained|matched"]
    assert t["seen"] > 0 and sum(t["gamma"].values()) == sum(t["alpha"].values()) == 3 * 2 * k
    say(f"read_box: k {k}, both kinds and reads, the old reader as block_r2, trained − twins {d:+.3f} on a made-up box")


def basics():
    test_measures()
    test_words()
    test_stage221_functions()
    test_read_box()
    say(f"TEST264 basics PASSES with {CHECKSUMS}")


# --- the stand-in banks ----------------------------------------------------------------------------------------------


WORLDS = {  # (trained noise, trained latents, twins: noise and latents, or "copy" = the trained codes + a little noise)
    "raises": ((0.1, 6), (1.0, 2)),
    "same": ((0.3, 6), "copy"),
    "lowers": ((1.0, 2), (0.1, 6)),
}


def build(d, world, seed=0):
    """A made-up bank and both kinds' exports in stage 213's and 218's form, for one world. Returns the folders."""
    rng = np.random.default_rng(seed)
    n = sum(SIZES.values())
    bank, trained, twins = d / "bank", d / "trained", d / "twins"
    for p in (bank, trained, twins):
        p.mkdir(parents=True, exist_ok=True)
    ids, at = {}, 0
    for sp, m in SIZES.items():
        ids[sp] = np.array([f"P{at + i:05d}" for i in range(m)])
        np.save(bank / f"{sp}_ids.npy", ids[sp])
        at += m
    z = rng.normal(size=(BOXES_TEST, n, LATENTS))
    (tn, tl), twin_kind = WORLDS[world]
    for s in S.SEEDS:
        tc = [made_up_box(rng, n, tn, tl, z[b]) for b in range(BOXES_TEST)]
        if twin_kind == "copy":
            wc = [tuple(v + 0.01 * rng.normal(size=v.shape) for v in c) for c in tc]
        else:
            wc = [made_up_box(rng, n, twin_kind[0], twin_kind[1], z[b]) for b in range(BOXES_TEST)]
        for kind, cs, folder in (("trained", tc, trained), ("twin", wc, twins)):
            t1 = np.stack([c[0] for c in cs], axis=1).astype(np.float32)
            fl = np.stack([c[1] for c in cs], axis=1).astype(np.float32)
            stage = "stage213" if kind == "twin" else "stage218"
            meta = {"run": f"out/burden_feasibility_20261102/adni/{stage}/runs/s{s}", "untrained": kind == "twin",
                    "boxes": BOXES_TEST, "units": S.UNITS, "seed": s}
            arrays, at = {}, 0
            for sp, m in SIZES.items():
                arrays.update({f"{sp}_ids": ids[sp], f"{sp}_t1": t1[at:at + m], f"{sp}_flair": fl[at:at + m]})
                at += m
            np.savez(folder / S.FILES[kind].format(s), meta=json.dumps(meta), **arrays)
    return bank, trained, twins


def stage221_report(bank, trained, path):
    """The stand-in for stage 221's report, made by stage 221's own functions on the trained exports: box_width without
    charts (max_width=0) for each box's row, seed_agreement_box for each box's agreement."""
    codes = {s: S221.load_export(trained / S.FILES["trained"].format(s), bank) for s in S.SEEDS}
    tr, te = codes[S.SEEDS[0]][2], codes[S.SEEDS[0]][3]
    boxes, blocks = {str(s): {} for s in S.SEEDS}, {s: {} for s in S.SEEDS}
    for s in S.SEEDS:
        t1, fl = codes[s][0], codes[s][1]
        for b in range(t1.shape[1]):
            row, block = S221.box_width(b, t1[tr, b], fl[tr, b], t1[te, b], fl[te, b], max_width=0, restarts=1)
            boxes[str(s)][str(b)], blocks[s][b] = row, block
    agree = {str(b): S221.seed_agreement_box(b, {s: blocks[s][b] for s in S.SEEDS}, tr, te)[1]
             for b in range(len(boxes["42"]))}
    path.write_text(json.dumps({"stage": 221, "codes": {"length": "160k"}, "boxes": boxes, "seed_agreement": agree}))
    return path


def score(out, bank, trained, twins, s221):
    args = ["run", str(out), "--bank", str(bank), "--trained", str(trained), "--twins", str(twins), "--stage221",
            str(s221), "--jobs", str(JOBS), "--stand-in"]
    try:
        S.main(args)
    except SystemExit as e:
        say(f"  ({e})")
    return json.loads(Path(out).read_text())


def expect_stop(name, gate, out, *paths):
    rep = score(out, *paths)
    assert rep.get("stopped", "").startswith(gate), f"{name}: expected a stop at {gate}, got {rep.get('stopped')}"
    assert "rule R264" not in rep and "boxes" not in rep, f"{name}: a stopped report keeps reads"
    say(f"{name}: stops at {gate}")


def standin(out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise SystemExit(f"{out_dir} exists; give a new folder")
    want = {"raises": "training raises seed agreement", "same": "training changes seed agreement by less than .05",
            "lowers": "training lowers seed agreement"}
    for world in WORLDS:
        d = out_dir / world
        bank, trained, twins = build(d, world, seed=len(world))
        s221 = stage221_report(bank, trained, d / "score221.json")
        rep = score(d / "score.json", bank, trained, twins, s221)
        assert "stopped" not in rep, rep.get("stopped")
        rule = rep["rule R264"]
        assert rule["words alone"] == want[world], (world, rule["words"], rule["seeds (point, low, high)"])
        assert rule["words"] == want[world] + (" (grid-limited)" if rule["grid-limited by"] else ""), rule["words"]
        assert rep["g3"]["problems"] == 0 and rep["g4"]["boxes checked"] == BOXES_TEST
        assert rep["g4"]["largest difference"] < 1e-12, rep["g4"]
        assert rule["boxes in the rule"] == BOXES_TEST, (rule["boxes in the rule"], rep["described"]["matched width k"])
        assert len(rep["boxes"]) == BOXES_TEST and all(v["d matched"] is not None for v in rep["boxes"].values())
        text = d / "rules.txt"
        S.main(["rules", str(d / "score.json"), "--summary", str(text)])
        assert rule["words"].upper() in text.read_text()
        assert "_S_" not in (d / "score.json").read_text()
        say(f"{world}: {rule['words']}, grid's end {rule['grid-limited by'] or 'none'} ("
            + ", ".join(f"{s} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for s, v in rule["seeds (point, low, high)"].items())
            + f"; k median {rep['described']['matched width k']['median']:g})")

    d = out_dir / "raises"
    bank, trained, twins, s221 = d / "bank", d / "trained", d / "twins", d / "score221.json"
    good = json.loads(s221.read_text())

    def edited(name, change):
        rep = json.loads(json.dumps(good))
        change(rep)
        p = d / f"score221_{name}.json"
        p.write_text(json.dumps(rep))
        return p

    def bump_count(r):
        r["boxes"]["42"]["0"]["shared"] += 3

    def bump_first(r):
        r["boxes"]["1"]["2"]["agreement"][0] += 0.01

    def bump_agree(r):
        r["seed_agreement"]["1"] += 0.01

    def bump_agree_charted(r):
        r["seed_agreement"]["1"] += 0.01
        r["boxes"]["2"]["1"]["width_kind"] = "chart"

    def ten_k(r):
        r["codes"]["length"] = "80k"

    expect_stop("a count stage 221 did not keep", "G3", d / "g3a.json", bank, trained, twins, edited("count", bump_count))
    expect_stop("a first direction off by .01", "G3", d / "g3b.json", bank, trained, twins, edited("first", bump_first))
    expect_stop("a seed agreement off by .01", "G4", d / "g4.json", bank, trained, twins, edited("agree", bump_agree))
    rep = score(d / "g4ok.json", bank, trained, twins, edited("charted", bump_agree_charted))
    assert "stopped" not in rep and rep["g4"]["boxes checked"] == BOXES_TEST - 1
    say("the same off agreement in a box one seed charted: not checked, the job goes on")
    expect_stop("stage 221 on the 80,000-step codes", "G1", d / "g1a.json", bank, trained, twins, edited("80k", ten_k))

    def rewrite(folder, name, change, meta_change=None):
        """A copy of one export with `change` applied to its arrays (and its meta)."""
        z = dict(np.load(folder / name))
        meta = json.loads(str(z["meta"]))
        change(z)
        if meta_change:
            meta_change(meta)
        z["meta"] = json.dumps(meta)
        new = d / f"{folder.name}_{len(list(d.glob(folder.name + '_*')))}"
        shutil.copytree(folder, new)
        np.savez(new / name, **z)
        return new

    def flat_unit(z):
        z["train_t1"] = z["train_t1"].copy()
        z["train_t1"][:, 3, 5] = 0.25

    def trained_arrays(z):
        t = np.load(trained / "s1_160k.npz")
        for k in ("train", "val", "test"):
            z[f"{k}_t1"], z[f"{k}_flair"] = t[f"{k}_t1"], t[f"{k}_flair"]

    def wrong_seed(meta):
        meta["seed"] = 2

    expect_stop("a twin's unit constant on the training people", "G2", d / "g2.json", bank, trained,
                rewrite(twins, "s2_untrained.npz", flat_unit), s221)
    expect_stop("a twin that is its trained code", "G5", d / "g5.json", bank, trained,
                rewrite(twins, "s1_untrained.npz", trained_arrays), s221)
    expect_stop("a twin saved as another seed", "G1", d / "g1b.json", bank, trained,
                rewrite(twins, "s1_untrained.npz", lambda z: None, wrong_seed), s221)
    say(f"TEST264 standin PASSES with {CHECKSUMS}")
    shutil.rmtree(out_dir)


if __name__ == "__main__":
    part = sys.argv[1]
    {"basics": lambda: basics(), "standin": lambda: standin(sys.argv[2])}[part]()
