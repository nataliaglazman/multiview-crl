"""Stage 261's tests on made-up data (no ADNI data). Each part ends with "TEST261 <part> PASSES with <the code's
checksums>", which submit_s261.sh looks for.

    python test_score261.py basics            core261's pieces, reader W against core257.read, the rule words, the pooling
    python test_score261.py sanity            the measures on a made-up box whose content is known
    python test_score261.py noise OUT_DIR     noise261.py --quick end to end
    python test_score261.py standin OUT_DIR   score261.py on a made-up bank of 256 boxes, then every gate made to bite
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D, CAUSAL = HERE.parents[1], HERE.parent
STAGES = (257, 254, 249, 240, 187, 219, 223, 213, 212, 156, 90)  # 249, 240, 187, 219: noise249's own order
sys.path[:0] = [str(HERE)] + [str(CAUSAL / f"stage{s}") for s in STAGES] + [
    str(D), str(D.parent / "regional_pilot_20261028" / "shim"), str(D.parents[1])]
import core257 as W  # noqa: E402
import core261 as K  # noqa: E402
import noise261 as N  # noqa: E402
import score261 as SC  # noqa: E402

T0 = time.time()
JOBS = int(os.environ.get("JOBS", 6))
ENV = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
           OPENBLAS_NUM_THREADS="1")
CODE = ("core261.py", "score261.py", "noise261.py")
PY = sys.executable


def say(text):
    print(f"[{time.time() - T0:5.0f} s] {text}", flush=True)


CHECKSUMS = ", ".join(f"{f} {hashlib.sha256((HERE / f).read_bytes()).hexdigest()[:12]}" for f in CODE)  # as imported


# --- basics ----------------------------------------------------------------------------------------------------------


def test_cca():
    rng = np.random.default_rng(1)
    n, tr = 400, np.arange(300)
    z = rng.standard_normal((n, 10))
    t = np.hstack([z, rng.standard_normal((n, 54))]) @ rng.standard_normal((64, 64))
    f = np.hstack([z @ rng.standard_normal((10, 10)), rng.standard_normal((n, 54))]) @ rng.standard_normal((64, 64))
    vt, vf, rho = K.cca(t, f, tr)
    assert vt.shape == vf.shape == (n, 32) and rho.shape == (32,)
    assert K.cca_check(vt, vf, rho, tr) < 1e-9
    assert np.all(np.diff(rho) <= 1e-12) and rho[0] <= 1 + 1e-9 and rho[-1] >= 0
    assert rho[9] > 0.99 and rho[10] < 0.9, rho[:12]  # ten shared directions stand out (64 + 64 on 300: chance ~.77)
    vt2, _, rho2 = K.cca(t @ rng.standard_normal((64, 64)) + 3.0, f, tr)  # any invertible linear map of a side
    assert np.abs(rho2 - rho).max() < 1e-8
    tied = np.linalg.lstsq(vt[tr, :10], vt2[tr, :10], rcond=None)[0]  # the ten tied at 1 span the same space
    assert np.abs(vt[tr, :10] @ tied - vt2[tr, :10]).max() < 1e-6
    assert np.abs(np.abs((vt2[tr] * vt[tr]).mean(0)) - 1)[10:].max() < 1e-6  # the rest: the same variates, up to sign
    bad = vt.copy()
    bad[tr[:5], 0] += 0.01
    assert K.cca_check(bad, vf, rho, tr) > 1e-6
    say("CCA: the identities hold to 1e-9, a linear map of one side changes nothing, a broken variate is caught")


def test_shares():
    from sklearn.metrics import r2_score

    rng = np.random.default_rng(2)
    n = 120
    y = rng.standard_normal((n, 6)) * np.arange(1, 7)
    yh = y + rng.standard_normal((n, 6))
    counts = K.counts_matrix(n, 50, seed=3)
    assert counts.shape == (51, n) and np.all(counts[0] == 1) and np.all(counts.sum(1) == n)
    v, u = K.share(y, yh, counts), K.unit_mean(y, yh, counts)
    assert abs(v[0] - r2_score(y, yh, multioutput="variance_weighted")) < 1e-12
    assert abs(u[0] - r2_score(y, yh, multioutput="uniform_average")) < 1e-12
    for r in (1, 7, 50):
        idx = np.repeat(np.arange(n), counts[r].astype(int))
        assert abs(v[r] - r2_score(y[idx], yh[idx], multioutput="variance_weighted")) < 1e-10
        assert abs(u[r] - r2_score(y[idx], yh[idx], multioutput="uniform_average")) < 1e-10
    assert np.allclose(K.column_r2(y, yh), r2_score(y, yh, multioutput="raw_values"))
    p, lo, hi = K.interval(np.r_[0.5, np.linspace(0, 1, 101)])
    assert p == 0.5 and abs(lo - 0.025) < 1e-9 and abs(hi - 0.975) < 1e-9
    assert np.array_equal(K.counts_matrix(431), K.counts_matrix(431))  # the same resamples for every representation
    say("P and Q: the point and every resample equal scikit-learn's R2 on the resampled people")


def test_reader():
    rng = np.random.default_rng(4)
    n, tr, te = 150, np.arange(110), np.arange(110, 150)
    first, second = rng.standard_normal((n, 8)), rng.standard_normal((n, 12))
    y = np.tanh(first[:, :3]) @ rng.standard_normal((3, 4)) + 0.5 * second[:, :4] + 0.1 * rng.standard_normal((n, 4))
    a, b = K.read_w(first, second, [y[tr] - y[tr].mean(0)], [(tr, te)])
    w = W.read(first, {"s": second}, [y[tr] - y[tr].mean(0)], [(tr, te)])
    assert np.array_equal(a["pred"], w[None]["pred"]) and np.array_equal(b["pred"], w["s"]["pred"])
    assert a["picks"] == w[None]["picks"] and b["picks"] == w["s"]["picks"]
    (p, pg), (pk, pgk) = K.predict(first, second, y, tr, te)
    assert np.allclose(p, w[None]["pred"][te] + y[tr].mean(0)) and np.allclose(pg, w["s"]["pred"][te] + y[tr].mean(0))
    assert K.share(y[te], pg, np.ones((1, 40)))[0] > K.share(y[te], p, np.ones((1, 40)))[0]
    (p1, none), _ = K.predict(first, None, y, tr, te)
    assert none is None and np.array_equal(p1, p)
    assert {x[3][2] for x in pgk} <= {0.0, 0.25, 0.5, 0.75, 1.0} and all(x[3] == (1.0, 0.0, 0.0) for x in pk)
    assert K.GAMMAS == W.GAMMAS and K.WEIGHTS == W.WEIGHTS
    say("reader W: core261 reads exactly as core257.read, alone and beside a second block")


def test_words():
    c = lambda *x: {f"s{i}": v for i, v in enumerate(x)}  # noqa: E731
    up, up2, low, flat = (0.05, 0.01, 0.09), (0.03, 0.005, 0.06), (0.01, 0.005, 0.02), (0.0, -0.02, 0.02)
    down, down2 = (-0.05, -0.09, -0.01), (-0.03, -0.06, -0.001)
    assert K.words("R1", c(up, up2, flat), 0.02) == "the training adds"
    assert K.words("R1", c(up, low, flat), 0.02) == "no different"  # the second seed is below m
    assert K.words("R1", c(up, up2, flat), 0.04) == "no different"  # the margin matters
    assert K.words("R1", c(down, down2, up), 0.02) == "CCA does better"
    assert K.words("R1", c(down, up, flat), 0.02) == "no different"
    assert K.words("R3", c(up, flat, up2), 0.02) == "cleaner than CCA"
    assert K.words("R3", c(flat, down, down2), 0.02) == "less clean than CCA"
    assert K.words("R2", c(up, up2, flat), 0.02) == "incomplete"
    assert K.words("R2", c((0.0, -0.01, 0.015), (0.005, -0.005, 0.019), up), 0.02) == "complete"
    assert K.words("R2", c((0.0, -0.01, 0.025), (0.005, -0.005, 0.019), up), 0.02) == "unresolved"
    assert K.words("R2", c((0.03, -0.001, 0.06), low, flat), 0.02) == "unresolved"  # interval touches zero
    assert K.grid_share(19, 19) is None and K.grid_share(20, 3) == 0.15
    assert K.words_a1("R1", c(up, up2, flat)) == "the training adds"
    assert K.words_a1("R1", c(up, low, flat)) == "not decidable"
    assert K.words_a1("R1", c(down, down2, up)) == "not decidable"  # a shortfall is never read under A1
    assert K.words_a1("R1", c(up, (0.03, -0.001, 0.06), flat)) == "not decidable"  # interval touches zero
    assert K.words_a1("R1", c((0.024, 0.01, 0.04), up, flat)) == "not decidable"  # under .025
    assert K.words_a1("R3", c(up, flat, up2)) == "cleaner than CCA" and K.words_a1("R3", c(flat, down, down2)) == "not decidable"
    assert K.words_a1("R2", c((0.0, -0.01, 0.024), (0.005, -0.005, 0.019), up)) == "complete"
    assert K.words_a1("R2", c((0.0, -0.01, 0.026), (0.005, -0.005, 0.019), up)) == "not decidable"
    assert K.words_a1("R2", c(up, up2, flat)) == "not decidable"  # an excess is never read as incomplete
    say("rule words: two of three seeds, the margin and the interval each matter; A1 reads one side only")


def fake_results(boxes=4, ends=0):
    """read_box-like results with P(code) - P(cca) = .03, G(code) = .01, Q(code) - Q(cca) = -.04 in every box."""
    rng = np.random.default_rng(5)
    out = []
    for b in range(boxes):
        r = {"box": f"GEO256_{b:03d}", "rho": [0.5] * 32, "dropped": 0, "P": {}, "PG": {}, "Q": {}, "seeds": {},
             "cross": {}, "tally": {}}
        for side in SC.SIDES:
            noise = lambda: rng.normal(0, 0.002, 1001)  # noqa: E731
            r["P"][f"{side}|own"] = 0.5 + noise()
            for rep, p, q in (("cca", 0.40, 0.70), ("pca32", 0.35, 0.50)):
                r["P"][f"{side}|{rep}"], r["PG"][f"{side}|{rep}"] = p + noise(), p + 0.05 + noise()
                r["Q"][f"{side}|{rep}"] = q + noise()
            for s in SC.SEEDS:
                r["P"][f"{side}|s{s}"], r["PG"][f"{side}|s{s}"] = 0.43 + noise(), 0.44 + noise()
                r["Q"][f"{side}|s{s}"] = 0.66 + noise()
                for s2 in SC.SEEDS:
                    if s2 != s:
                        r["seeds"][f"{side}|s{s}|s{s2}"] = 0.8 + noise()
        for s in SC.SEEDS:
            for side in SC.SIDES:
                r["cross"][f"s{s}|{side}"] = 0.9 + noise()
        for kind in ("P", "PG", "Q"):
            for rep in ("cca", "pca32", "s42", "s1", "s2"):
                r["tally"][f"{kind}|{rep}"] = {"seen": 30, "large end": 0, "small end": 1, "settings": {"gamma": {"0.01": 30}}}
        r["tally"]["P|s42"]["large end"] = ends
        out.append(r)
    return out


def test_summary():
    m = {"R1": 0.02, "R2": 0.02, "R3": 0.02}
    s = SC.summarise(fake_results(), m)
    words = {k: v["words"] for k, v in s["rules"].items()}
    assert words == {"R1": "the training adds", "R2": "complete", "R3": "not decidable"}, words
    assert all(v["margin"] == 0.025 and v["noise check margin (not used)"] == 0.02 for v in s["rules"].values())
    assert abs(s["rules"]["R1"]["seeds"]["s42"][0] - 0.03) < 0.003 and abs(s["rules"]["R2"]["seeds"]["s1"][0] - 0.01) < 0.003
    assert abs(s["completeness gap G per representation"]["cca"][0] - 0.05) < 0.003
    assert s["W's fits (reads above .02 at each end; every fit's settings)"]["P|s42"]["seen"] == 120
    limited = SC.summarise(fake_results(ends=4), m)  # 16 of 120 fits at the end: more than a tenth
    lw = {k: (v["words"], v["grid-limited by"]) for k, v in limited["rules"].items()}
    assert lw == {"R1": ("grid-limited", ["P s42"]), "R2": ("grid-limited", ["P s42"]),
                  "R3": ("not decidable", [])}, lw
    assert SC.summarise(fake_results(ends=3), m)["rules"]["R1"]["words"] == "the training adds"  # 12 of 120: not
    tally = K.merge_tally([r["tally"] for r in fake_results()])
    assert tally["Q|cca"]["settings"]["gamma"]["0.01"] == 120 and tally["Q|cca"]["small end"] == 4
    say("pooling: the rules read the pooled differences, and a tenth at the grid's end marks a rule grid-limited")


def basics():
    test_cca()
    test_shares()
    test_reader()
    test_words()
    test_summary()


# --- sanity ----------------------------------------------------------------------------------------------------------


def sanity():
    """A made-up box (noise261's generator, 600 and 300 people): the exact shared latents are complete and clean, a
    representation missing some is incomplete, one with its own scan's latents is less clean; CCA in between."""
    plan = dict(N.QUICK, n_fit=600, n_read=300)
    tr, te = N.rows(plan)
    s, own, scans = N.box_world(plan, 8, 0.6, (8, 0, 0, 0))
    tc, fc = N.components(plan, scans)
    vt, vf, _ = K.cca(tc, fc, tr)
    mix = N.mixings((8, 0, 0, 0), 8)
    reps = {side: {"exact": s @ mix["A"], "miss": s[:, :6] @ mix["miss"],
                   "own3": np.hstack([s, own[side][:, :3]]) @ mix["own3"], "noise": np.random.default_rng(6).standard_normal((900, 32)),
                   "cca": cca} for side, cca in (("T1", vt), ("FLAIR", vf))}
    counts = K.counts_matrix(len(te), 100)
    m = K.measures(tc, fc, reps, tr, te, counts)
    pt = lambda kind, rep: float(np.mean([m[kind][f"{side}|{rep}"][0] for side in SC.SIDES]))  # noqa: E731
    g = {r: pt("PG", r) - pt("P", r) for r in reps["T1"]}
    q = {r: pt("Q", r) for r in reps["T1"]}
    p = {r: pt("P", r) for r in ("own",) + tuple(reps["T1"])}
    say("sanity: P " + ", ".join(f"{r} {v:.3f}" for r, v in p.items()) + "; G " + ", ".join(f"{r} {v:+.3f}" for r, v in g.items())
        + "; Q " + ", ".join(f"{r} {v:.3f}" for r, v in q.items()))
    assert 0.1 < p["own"] < 0.95 and abs(p["noise"]) < 0.03 and abs(q["noise"]) < 0.03
    assert abs(g["exact"]) < 0.05 and g["miss"] > g["exact"] + 0.02 and g["noise"] > 0.1
    assert q["own3"] < q["exact"] - 0.05 and p["miss"] < p["exact"] - 0.02
    assert set(m["tally"]) >= {"P|own", "PG|exact", "Q|cca"} and m["dropped"] == 0
    bad = SC.read_box("GEO256_000", np.full((900, 80), np.nan, np.float32), scans["FLAIR"][:, :80],
                      {42: (reps["T1"]["exact"], reps["FLAIR"]["exact"])}, tr, te, counts)
    assert "not finite" in bad["bad"], bad
    narrow = SC.read_box("GEO256_000", scans["T1"][:, :200], scans["FLAIR"][:, :200],
                         {42: (reps["T1"]["exact"][:, :31], reps["FLAIR"]["exact"])}, tr, te, counts)
    assert "31 wide" in narrow["bad"], narrow
    say("sanity: complete and clean where the content says so; G3 catches a non-finite block and a wrong width")


# --- noise -----------------------------------------------------------------------------------------------------------


def noise(out):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    import noise249 as N249

    assert "/stage249/" in N249.__file__ and "/stage240/" in N249.MEM.__file__, (N249.__file__, N249.MEM.__file__)
    f0 = N.flow_form(np.ones((3, 4)), np.ones(4), (4, 0, 0, 0), 0, 0.0, np.eye(4, 32))
    assert np.array_equal(f0, np.ones((3, 4)) @ np.eye(4, 32))  # no curvature: the mixing alone
    x = np.random.default_rng(7).standard_normal((50, 8))
    fa = N.flow_form(x, np.ones(8), (8, 0, 0, 0), 0, 1.0, np.eye(8, 32))
    fb = N.flow_form(x, np.ones(8), (8, 0, 0, 0), 1, 1.0, np.eye(8, 32))
    assert not np.allclose(fa, fb) and not np.allclose(fa[:, :8], x)  # A and B: own flows
    r = subprocess.run([PY, str(HERE / "noise261.py"), "run", str(out), "--workers", str(JOBS), "--quick"], env=ENV,
                       capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    assert r.returncode == 0, r.returncode
    rep = json.loads((out / "margins.json").read_text())
    assert rep["quick"] is True and rep["worlds"] == 1 and set(rep["margins"]) == {"R1", "R2", "R3"}
    assert all(v >= 0.02 for v in rep["margins"].values()) and rep["values per null"] == {"R1": 9, "R2": 6, "R3": 9}
    w = json.loads((out / "worlds.json").read_text())[0]
    cal = json.loads((out / "calibration.json").read_text())
    assert abs(cal["t"][0]["P own"] - 0.4) <= 0.011 or len(cal["t"][0]["trail"]) == N.STEPS, cal["t"]
    assert abs(cal["g"][0]["recovery at g*"] - 0.9) <= 0.0031 or cal["g"][0]["g*"] >= N.G_MAX, cal["g"]
    assert cal["g"][0]["recovery at g*/2"] > cal["g"][0]["recovery at g*"]
    assert w["null a, |dP|"]["A0-B0"] < 0.05 and rep["largest CCA deviation"] < 1e-6
    say(f"noise (quick): t {cal['t'][0]['t']} reads P own {cal['t'][0]['P own']}; g* {cal['g'][0]['g*']:.3g}; "
        f"margins {rep['margins']}; {rep['seconds']} s")
    shutil.rmtree(out)


# --- standin ---------------------------------------------------------------------------------------------------------


def build(d, n=(200, 40, 40), side=30):
    """A made-up bank: 6 shared latents as smooth fields in both scans (FLAIR through tanh), 4 own fields per scan,
    noise; a 30-cube domain cut into 256 boxes; three seeds' 'codes': per box a random projection of each scan's box."""
    from sklearn.cluster import KMeans

    rng = np.random.default_rng(8)
    d = Path(d)
    (d / "bank").mkdir(parents=True)
    (d / "exports").mkdir()
    shape = (side,) * 3
    domain = np.ones(shape, bool)
    xyz = np.argwhere(domain).astype(np.float64)
    labels = np.full(shape, -1, np.int16)
    labels[domain] = KMeans(SC.BOXES, n_init=1, random_state=0).fit_predict(xyz)
    np.savez(d / "parcels212.npz", domain=domain, GEO256=labels)
    total, grid = sum(n), xyz / side

    def fields(m):
        c, w = rng.uniform(0, 1, (m, 3)), rng.uniform(0.3, 0.6, m)
        return np.exp(-((grid[None] - c[:, None]) ** 2).sum(-1) / (2 * w[:, None] ** 2))

    s = rng.standard_normal((total, 6))
    t1 = s @ fields(6) + rng.standard_normal((total, 4)) @ fields(4) + 0.2 * rng.standard_normal((total, len(xyz)))
    fl = np.tanh(s) @ fields(6) + rng.standard_normal((total, 4)) @ fields(4) + 0.2 * rng.standard_normal((total, len(xyz)))
    ids = np.array([f"standin_{i:04d}" for i in range(total)], dtype=object)
    at, cut = 0, {}
    for split, k in zip(SC.SPLITS, n):
        for key, x in (("t1", t1), ("flair", fl)):
            vol = np.zeros((k, *shape), np.float16)
            vol[:, domain] = x[at:at + k]
            np.save(d / "bank" / f"{split}_{key}.npy", vol)
        np.save(d / "bank" / f"{split}_ids.npy", ids[at:at + k])
        cut[split] = slice(at, at + k)
        at += k
    t1, fl = t1.astype(np.float16).astype(np.float64), fl.astype(np.float16).astype(np.float64)
    flat = labels[domain]
    for seed in SC.SEEDS:
        r2 = np.random.default_rng(seed + 1000)
        codes = {"t1": np.zeros((total, SC.BOXES, 32), np.float32), "flair": np.zeros((total, SC.BOXES, 32), np.float32)}
        for b in range(SC.BOXES):
            idx = np.flatnonzero(flat == b)
            proj = r2.standard_normal((len(idx), 32)) / np.sqrt(len(idx))
            codes["t1"][:, b], codes["flair"][:, b] = t1[:, idx] @ proj, fl[:, idx] @ proj
        arrays = {"meta": np.array(json.dumps({"stand-in": True, "seed": seed}))}
        for split in SC.SPLITS:
            arrays[f"{split}_ids"] = ids[cut[split]]
            for view in ("t1", "flair"):
                arrays[f"{split}_{view}"] = codes[view][cut[split]]
        np.savez(d / "exports" / f"s{seed}_160k.npz", **arrays)
    margins(d / "margins.json")


def margins(path, **change):
    rep = {"stage": 261, "quick": False, "plan": N.FULL, "worlds": 18, "margins": {"R1": 0.02, "R2": 0.03, "R3": 0.025},
           "stop": None}
    rep.update(change)
    Path(path).write_text(json.dumps(rep) + "\n")


def score(d, out, *extra, margins_file=None, bank=None, exports=None, stand_in=True):
    args = [PY, str(HERE / "score261.py"), "run", str(out), "--bank", str(bank or d / "bank"), "--parcels",
            str(d / "parcels212.npz"), "--exports", str(exports or d / "exports"), "--margins",
            str(margins_file or d / "margins.json"), "--jobs", str(JOBS)] + (["--stand-in"] if stand_in else []) + list(extra)
    r = subprocess.run(args, env=ENV, capture_output=True, text=True)
    rep = json.loads(Path(out).read_text()) if Path(out).exists() else None
    return r, rep


def stops(d, name, gate, **kw):
    r, rep = score(d, d / f"{name}.json", **kw)
    assert r.returncode != 0 and rep is not None and rep["stopped"].startswith(gate), (name, r.returncode, rep, r.stderr[-2000:])
    assert set(rep) <= {"stage", "seed", "resamples", "reader W", "g0", "g1", "stopped", "seconds"}, rep.keys()
    say(f"{gate} bites ({name}): {rep['stopped']}")


def edited_exports(d, name, change):
    e = d / name
    shutil.copytree(d / "exports", e)
    z = dict(np.load(e / "s1_160k.npz", allow_pickle=True))
    change(z)
    np.savez(e / "s1_160k.npz", **z)
    return e


def standin(out):
    d = Path(out)
    if d.exists():
        shutil.rmtree(d)
    build(d)
    say("stand-in built: 200 + 40 + 40 people, 256 boxes of about 105 voxels, three seeds' codes")
    r, rep = score(d, d / "score.json")
    print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
    assert r.returncode == 0 and "stopped" not in rep, (r.returncode, rep.get("stopped"))
    text = (d / "score.json").read_text()
    assert "standin_" not in text and "_S_" not in text
    assert rep["people"] == {"fitting": 200, "read": 80} and rep["g2"]["largest deviation"] <= 1e-6
    assert set(rep["rules"]) == {"R1", "R2", "R3"} and rep["g0"]["margins"]["R2"] == 0.03
    assert len(rep["boxes"]) == 256 and len(rep["seed agreement"]["pairs"]) == 12
    assert set(rep["pooled (point, low, high); 'None' = both sides"]["P"]["None"]) == {"own", "cca", "pca32", "s42", "s1", "s2"}
    t = subprocess.run([PY, str(HERE / "score261.py"), "rules", str(d / "score.json"), "--summary", str(d / "rules.txt")],
                       env=ENV, capture_output=True, text=True)
    assert t.returncode == 0 and (d / "rules.txt").read_text().count("rule R") == 3, t.stdout + t.stderr
    print(t.stdout, flush=True)
    say(f"stand-in read in {rep['seconds']} s: " + "; ".join(f"{k} {v['words']}" for k, v in rep["rules"].items()))

    margins(d / "m_quick.json", quick=True)
    stops(d, "g0_quick", "G0", margins_file=d / "m_quick.json")
    stops(d, "g0_sha", "G0", stand_in=False)  # a full-plan file, but not the one amendment A1 rests on
    stops(d, "g1_sha", "G1", stand_in=False, margins_file=HERE / "noise" / "margins.json")
    stops(d, "g1_order", "G1", exports=edited_exports(d, "e_order", lambda z: z.update(val_ids=z["val_ids"][::-1])))

    def nan(z):
        z["test_flair"] = z["test_flair"].copy()
        z["test_flair"][3, 7, 5] = np.nan

    stops(d, "g1_nan", "G1", exports=edited_exports(d, "e_nan", nan))
    stops(d, "g1_width", "G1", exports=edited_exports(d, "e_width", lambda z: z.update(train_t1=z["train_t1"][:, :, :31])))
    stops(d, "g1_missing", "G1", exports=edited_exports(d, "e_missing", lambda z: z.pop("val_flair")))
    b = d / "bank_overlap"
    shutil.copytree(d / "bank", b)
    v = np.load(b / "val_ids.npy", allow_pickle=True)
    v[0] = np.load(b / "train_ids.npy", allow_pickle=True)[5]
    np.save(b / "val_ids.npy", v)
    stops(d, "g4_overlap", "G4", bank=b)

    # G2 runs after the boxes are read: held to an impossible tolerance, in this process
    import argparse
    import io
    from contextlib import redirect_stdout

    old = K.CCA_TOL
    K.CCA_TOL = -1.0
    a = argparse.Namespace(bank=str(d / "bank"), parcels=str(d / "parcels212.npz"), exports=str(d / "exports"),
                           margins=str(d / "margins.json"), jobs=JOBS, stand_in=True)
    try:
        with redirect_stdout(io.StringIO()):
            SC.run(d / "g2.json", a)
        raise AssertionError("G2 did not stop the job")
    except SystemExit as e:
        assert "G2" in str(e), e
    finally:
        K.CCA_TOL = old
    rep = json.loads((d / "g2.json").read_text())
    assert rep["stopped"].startswith("G2") and "rules" not in rep
    say(f"G2 bites: {rep['stopped']}")
    shutil.rmtree(d)


def main():
    part = sys.argv[1]
    {"basics": basics, "sanity": sanity, "noise": lambda: noise(sys.argv[2]),
     "standin": lambda: standin(sys.argv[2])}[part]()
    print(f"TEST261 {part} PASSES with {CHECKSUMS}", flush=True)


if __name__ == "__main__":
    main()
