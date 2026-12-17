"""Stage 241's scorer on stand-ins (no ADNI data, no torch).

1. The verdicts: R241a and R241b gain, lose or neither at m_ab, in the rules' words; R241c gains, is closed (upper
   end under m_c) or unresolved.
2. G2: on stage 156's real column keys the bases are the rules' lists (N removes exactly the near-copies, G is
   GLOBAL); a missing or repeated key, or a near-copy list that does not match, stops.
3. C uses only the fitting rows: changing the held rows' features and base leaves the fitting rows' residualized
   features unchanged, and a feature that is an exact linear function of the base becomes zero.
4. A null world at n = 1,014 (a brain-wide latent in every measure, own latents read by two of three boxes, near-copies
   that carry only the brain-wide latent, whole-brain noise): R241a and R241b "no different", R241c "closed".
5. A planted world at n = 1,014: MTL's near-copies also carry MTL's shared own factor; every box and the whole brain
   carry the brain-wide latent; DGM's shared own factor is in the whole brain and in no box. R241a MTL "near-copies
   cost reads", DGM "no different"; R241b "the current read understates" for both; R241c DGM "the whole brain still
   adds", MTL does not.
6. G1 bites: a stage 235 read moved by .01 stops; the run's own reads pass.
7. End to end, run as a script, on stage 235's stand-in world (its own test's banks, table, codes and score.json;
   n = 109): G1 reproduces stage 235's pass-B corrected T1 and FLAIR box reads and the codes' reads exactly; every
   part is in the report; each comparison's gain is its reads' difference; no ID-like string; the rules print.
8. The checks bite end to end: a stopped stage 235 report, a report without pass-B reads and a reordered new bank.

    python test_score241.py OUT_DIR WORLD_DIR
WORLD_DIR holds stage 235's stand-in world (bank, bank_same, bank_reordered, work, exports, parcels212.npz) and its
score.json as stage235_score.json.
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage235"), str(HERE.parent / "stage223"),
                str(HERE.parent / "stage218"), str(HERE.parent / "stage214"), str(HERE.parent / "stage213"),
                str(HERE.parent / "stage212"), str(HERE.parent / "stage179"), str(HERE.parent / "stage156"),
                str(HERE.parent / "stage90"), str(HERE.parent.parent), str(HERE.parent.parent.parent.parent)]
import noise241 as NZ  # noqa: E402
import region_adni as R  # noqa: E402
import score241 as SC  # noqa: E402

T0 = time.time()
JOBS = int(os.environ.get("TEST_JOBS", "6"))


def say(text):
    print(f"{text} ({time.time() - T0:.0f} s)", flush=True)


def comp(gain, lo, hi):
    return {"gain": gain, "interval": [lo, hi], "read": 0.1, "against_read": 0.1}


def test_verdicts():
    up, flat, down = comp(0.03, 0.01, 0.05), comp(0.01, -0.01, 0.03), comp(-0.03, -0.05, -0.01)
    small_up, crossing = comp(0.015, 0.005, 0.025), comp(0.03, -0.001, 0.06)
    c = {"R241a": {"MTL": up, "DGM": down}, "R241b": {"MTL": small_up, "DGM": crossing},
         "R241c": {"MTL": up, "DGM": comp(0.0, -0.03, 0.019)}}
    v = SC.rule_verdicts(c)
    assert v["R241a MTL"]["verdict"] == "near-copies cost reads" and v["R241a DGM"]["verdict"] == "near-copies help reads"
    assert v["R241b MTL"]["verdict"] == "no different" and v["R241b DGM"]["verdict"] == "no different"
    assert v["R241c MTL"]["verdict"] == "the whole brain still adds" and v["R241c DGM"]["verdict"] == "closed"
    v = SC.rule_verdicts({**c, "R241b": {"MTL": up, "DGM": down}, "R241c": {"MTL": flat, "DGM": small_up}})
    assert v["R241b MTL"]["verdict"] == "the current read understates" and v["R241b DGM"]["verdict"] == "it overstates"
    assert v["R241c MTL"]["verdict"] == "unresolved", v["R241c MTL"]  # upper end .03 >= m_c
    assert v["R241c DGM"]["verdict"] == "unresolved"  # interval above zero but gain under m_c, upper end .025
    assert all(x["margin"] == (SC.M_C if k.startswith("R241c") else SC.M_AB) for k, x in v.items())
    say("verdicts: the rules' words and thresholds (m_ab for R241a and R241b, m_c and the upper end for R241c)")


def test_g2():
    keys, groups = SC.measure_keys(), R.column_groups()
    assert len(keys) == 37 and keys[35] == "asym:ST29SV/ST88SV" and keys[36] == "asym:ST37SV/ST96SV"
    base = SC.bases(groups, keys)
    g2 = SC.check_g2(base, keys, groups)
    assert g2["MTL"]["N_removes"] == sorted(["ST30SV", "ST89SV", "asym:ST29SV/ST88SV"])
    assert g2["DGM"]["N_removes"] == sorted(["ST37SV", "ST96SV", "ST127SV", "asym:ST37SV/ST96SV"])
    assert len(g2["VENT"]["N_removes"]) == 10 and g2["MTL"]["G"] == list(SC.GLOBAL_KEYS)
    assert g2["MTL"]["A_columns"] == 37 - 12 and g2["DGM"]["A_columns"] == 37 - 8 and g2["VENT"]["A_columns"] == 31
    missing, repeated = list(keys), list(keys)
    missing[keys.index("ST30SV")] = "ST30SVx"
    repeated[5] = keys[4]
    for bad, words in ((missing, "no column ST30SV"), (repeated, "names two columns")):
        try:
            SC.bases(groups, bad)
        except ValueError as e:
            assert words in str(e), e
        else:
            raise AssertionError(words)
    saved = SC.NEAR_COPIES["MTL"]
    SC.NEAR_COPIES["MTL"] = saved + ("ST12SV",)  # an MTL column: never in MTL's base, so N removes one fewer
    try:
        SC.bases(groups, keys)
    except ValueError as e:
        assert "N for MTL removes" in str(e), e
    else:
        raise AssertionError("a near-copy list that does not match")
    finally:
        SC.NEAR_COPIES["MTL"] = saved
    say("G2: the bases are the rules' lists by key; a missing key, a repeated key and an unmatched list stop")


def test_c_fitting_rows():
    rng = np.random.default_rng(241)
    n = 200
    base = rng.standard_normal((n, 5))
    x = np.column_stack([base @ rng.standard_normal(5) + 2.0, rng.standard_normal((n, 3))])
    tr, te = np.arange(150), np.arange(150, n)
    r1 = NZ.residualized(x, base, tr)
    x2, b2 = x.copy(), base.copy()
    x2[te] += rng.standard_normal((len(te), x.shape[1])) * 5
    b2[te] += rng.standard_normal((len(te), base.shape[1])) * 5
    r2 = NZ.residualized(x2, b2, tr)
    assert np.allclose(r1[tr], r2[tr], atol=1e-12), "held rows entered the fit"
    assert np.abs(r1[:, 0]).max() < 1e-9, "an exact function of the base should vanish"
    say("C: the fit uses the fitting rows only; an exact function of the base vanishes on every row")


def world(n, seed, planted):
    """A 37-column table in stage 156's layout and three candidate boxes. Every column: a brain-wide latent S (share
    about .4), its group's shared own factor and its own latent, plus noise. Boxes 0 and 1 carry every group's
    shared own factor and own latents; box 2 is noise. planted: MTL's near-copies also carry MTL's shared own
    factor, the boxes and the whole brain carry S, and DGM's shared own factor moves from the boxes to the whole
    brain."""
    rng = np.random.default_rng([241, seed])
    groups = R.column_groups()
    keys = SC.measure_keys()
    s = rng.standard_normal((n, 2))
    gfac = {g: rng.standard_normal(n) for g in groups}
    own = rng.standard_normal((n, 37))
    z = np.zeros((n, 37))
    for g, cols in groups.items():
        for j in cols:
            load = rng.standard_normal(2)
            load *= np.sqrt(0.8 / (load ** 2).sum())
            z[:, j] = s @ load + 0.5 * gfac[g] + 0.4 * own[:, j] + rng.standard_normal(n)
    if planted:
        for k in ("ST30SV", "ST89SV"):
            z[:, keys.index(k)] += 1.5 * gfac["MTL"]
    carried = np.column_stack([gfac[g] for g in (("VENT", "MTL") if planted else ("VENT", "MTL", "DGM"))] +
                              [own[:, j] for g in ("VENT", "MTL", "DGM") for j in groups[g]])
    feats = []
    for b in range(3):
        f = rng.standard_normal((n, 64))
        if b < 2:
            f += 0.8 * carried @ rng.standard_normal((carried.shape[1], 64)) / np.sqrt(carried.shape[1]) * 3
        if planted:
            f += 3.0 * s @ rng.standard_normal((2, 64))
        feats.append(f)
    whole = rng.standard_normal((n, 64))
    if planted:
        whole += 3.0 * s @ rng.standard_normal((2, 64)) + 3.0 * np.outer(gfac["DGM"], rng.standard_normal(64))
    tasks = [(f"T1|box{b}", "pair", (f, whole)) for b, f in enumerate(feats)] + [("T1WB|whole", "feats", whole)]
    sets = {"T1 B": [f"T1|box{b}" for b in range(3)], "T1 X": [f"T1X|box{b}" for b in range(3)],
            "T1 WB": ["T1WB|whole"]}
    return z, groups, keys, tasks, sets


def test_worlds():
    out = {}
    for name, planted in (("null", False), ("planted", True)):
        z, groups, keys, tasks, sets = world(1014, 1, planted)
        part = SC.analyse(z, groups, keys, tasks, sets, JOBS, note=lambda t: None)
        v = {k: x["verdict"] for k, x in part["rules"].items()}
        out[name] = (part, v)
        say(f"{name} world: " + "; ".join(f"{k} {SC.fmt(x)} {x['verdict']}" for k, x in part["rules"].items()))
        d = part["described"]["T1"]
        say(f"   described X - B under (A, U): " + ", ".join(f"{g} {SC.fmt(d['X - B, own AU'][g])}" for g in
                                                             SC.READ_GROUPS)
            + "; base R2 MTL A/N/G " + "/".join(f"{part['base_r2'][x]['MTL']['mean']:.2f}" for x in SC.DEFS))
    _, v = out["null"]
    assert v["R241a MTL"] == v["R241a DGM"] == "no different", v
    assert v["R241b MTL"] == v["R241b DGM"] == "no different", v
    assert v["R241c MTL"] == v["R241c DGM"] == "closed", v
    part, v = out["planted"]
    assert v["R241a MTL"] == "near-copies cost reads" and v["R241a DGM"] == "no different", v
    assert v["R241b MTL"] == v["R241b DGM"] == "the current read understates", v
    assert v["R241c DGM"] == "the whole brain still adds" and v["R241c MTL"] != "the whole brain still adds", v
    for p, _ in out.values():
        for k, x in p["rules"].items():
            rule = k.split()[0]
            _, xs, ys, _, _ = next(r for r in SC.RULES if r[0] == rule)
            g = k.split()[1]
            assert abs(x["gain"] - (p["reads"]["T1 " + xs[0]][SC.cell_name(xs[1])][g]
                                    - p["reads"]["T1 " + ys[0]][SC.cell_name(ys[1])][g])) < 1e-12
        assert set(p["reads"]["T1 B"]) == {SC.cell_name(c) for c in SC.CELLS}
        assert len(p["picks"]["T1 B"]["own AU"]["MTL"]) == 5
        assert p["base_r2"]["A"]["MTL"]["mean"] > p["base_r2"]["G"]["MTL"]["mean"]
    assert out["planted"][0]["base_r2"]["A"]["MTL"]["mean"] > out["planted"][0]["base_r2"]["N"]["MTL"]["mean"] + 0.05
    say("worlds: the null calls nothing and closes R241c; the planted world calls what was planted")


def test_g1_bites():
    z, groups, keys, tasks, sets = world(150, 2, False)
    flair = [(name.replace("T1", "FLAIR", 1), kind, payload) for name, kind, payload in tasks]
    sets.update({k.replace("T1", "FLAIR"): [m.replace("T1", "FLAIR", 1) for m in v] for k, v in sets.items()})
    part = SC.analyse(z, groups, keys, tasks + flair, sets, JOBS, note=lambda t: None)
    cached = {src: part["reads"][f"{src} B"]["own AU"] for src in ("T1", "FLAIR")}
    again = SC.analyse(z, groups, keys, tasks + flair, sets, JOBS, note=lambda t: None, cached_reads=cached)
    assert again["g1"]["max_diff"] == 0.0 and again["g1"]["reads"] == 6
    moved = {src: dict(v) for src, v in cached.items()}
    moved["FLAIR"]["DGM"] += 0.01
    try:
        SC.analyse(z, groups, keys, tasks + flair, sets, JOBS, note=lambda t: None, cached_reads=moved)
    except ValueError as e:
        assert "G1" in str(e), e
    else:
        raise AssertionError("a moved stage 235 read was not caught")
    say("G1 bites: the run's own reads pass exactly, one moved by .01 stops")


def args(world, out, name, new="bank_same", cached="stage235_score.json"):
    return [str(out / name), "--old-bank", str(world / "bank"), "--new-bank", str(world / new), "--work",
            str(world / "work"), "--parcels", str(world / "parcels212.npz"), "--exports160k", str(world / "exports"),
            "--cached235", str(world / cached) if not Path(cached).is_absolute() else cached, "--jobs", str(JOBS),
            "--subjects-from-bank"]


def test_end_to_end(world, out):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p), OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    run = subprocess.run([sys.executable, str(HERE / "score241.py")] + args(world, out, "score.json"), env=env,
                         capture_output=True, text=True)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    print(run.stdout, end="")
    run = subprocess.run([sys.executable, str(HERE / "score241.py"), "rules", str(out / "score.json"), "--summary",
                          str(out / "rules.txt")], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]
    rep = json.loads((out / "score.json").read_text())
    assert "stopped" not in rep, rep.get("stopped")
    for part in ("subjects", "g2", "base_r2", "reads", "picks", "g1", "codes_check (described)", "rules", "reading",
                 "described", "earlier_comparisons (described)", "seconds"):
        assert part in rep, f"the report lacks {part}"
    assert rep["subjects"] == 109
    assert rep["g1"]["reads"] == 6 and rep["g1"]["max_diff"] < 1e-9, rep["g1"]
    assert rep["codes_check (described)"]["reads"] == 18 and rep["codes_check (described)"]["max_diff"] < 1e-9
    sets = {f"{s} {r}" for s in ("T1", "FLAIR") for r in ("B", "X", "WB")} | \
        {f"s{s}{x}" for s in SC.SEEDS for x in ("", "_flair")}
    assert set(rep["reads"]) == sets
    assert set(rep["rules"]) == {f"{r} {g}" for r in ("R241a", "R241b", "R241c") for g in SC.RULE_GROUPS}
    for k, x in rep["rules"].items():
        rule, g = k.split()
        _, xs, ys, _, _ = next(r for r in SC.RULES if r[0] == rule)
        assert abs(x["gain"] - (rep["reads"]["T1 " + xs[0]][SC.cell_name(xs[1])][g]
                                - rep["reads"]["T1 " + ys[0]][SC.cell_name(ys[1])][g])) < 1e-12
    r = rep["reads"]["T1 B"]
    assert max(abs(r["own AU"][g] - r["own AC"][g]) for g in SC.READ_GROUPS) > 1e-6, "U and C read alike"
    assert max(abs(r["own AU"][g] - r["own NU"][g]) for g in SC.READ_GROUPS) > 1e-6, "A and N read alike"
    assert set(rep["earlier_comparisons (described)"]) == {"T1 box - FLAIR box"} | \
        {f"code s{s} - {b} box" for s in SC.SEEDS for b in ("FLAIR", "T1")}
    assert len(rep["described"]["FLAIR"]) == len(rep["described"]["T1"]) == 5 + 3 + 2 * len(SC.CELLS)
    assert "_S_" not in json.dumps(rep)
    text = (out / "rules.txt").read_text()
    assert "READING:" in text and "rule R241c DGM" in text and "null's mean X - B" in text
    say(f"end to end, as a script: G1 reproduces stage 235 within {rep['g1']['max_diff']:.1e} (codes "
        f"{rep['codes_check (described)']['max_diff']:.1e}); {rep['reading']} (stand-in, n = 109)")


def expect_stop(world, out, name, words, **kw):
    try:
        SC.main(args(world, out, name, **kw))
    except SystemExit as e:
        assert words in str(e), e
    else:
        raise AssertionError(f"not caught: {words}")
    assert words in json.loads((out / name).read_text())["stopped"]


def test_checks_bite(world, out):
    (out / "stopped235.json").write_text(json.dumps({"stage": 235, "stopped": "a check"}))
    expect_stop(world, out, "bad_stopped.json", "stage 235's score.json is a stopped report",
                cached=str(out / "stopped235.json"))
    d = json.loads((world / "stage235_score.json").read_text())
    d["reads"]["corrected"].pop("pass_b")
    (out / "nopassb235.json").write_text(json.dumps(d))
    expect_stop(world, out, "bad_nopassb.json", "lacks its pass-B corrected reads", cached=str(out / "nopassb235.json"))
    expect_stop(world, out, "bad_order.json", "minus the dropped, in order", new="bank_reordered")
    say("checks bite: a stopped stage 235 report, a report without pass-B reads and a reordered new bank")


if __name__ == "__main__":
    out, world_dir = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        assert os.environ.get(k) == "1", f"run single-threaded: {k}=1"
    test_verdicts()
    test_g2()
    test_c_fitting_rows()
    test_checks_bite(world_dir, out)
    test_g1_bites()
    test_worlds()
    test_end_to_end(world_dir, out)
    print("TEST SCORE241 PASSES")
