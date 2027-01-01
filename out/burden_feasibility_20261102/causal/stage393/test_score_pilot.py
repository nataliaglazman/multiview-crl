"""score_pilot.py on stage 330's made-up world: the made-up left-right code carries less noise than the usual one, so it must read more; the join is checked number by number; the shares
of the job give the same report; the main number is counted again from the kept reads; the gate and wrong files are refused.   python test_score_pilot.py"""
import json
import pickle
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

C = Path("/home/ng24/projects/multiview-crl/out/burden_feasibility_20261102/causal")
sys.path[:0] = [str(Path(__file__).resolve().parent), str(C / "stage330")]
import test_score330 as W  # noqa: E402
import score_pilot as X  # noqa: E402

P, S, TP = W.P, W.S, W.TP
S.ARMS = {"F16": 16}
with tempfile.TemporaryDirectory(dir=sys.argv[1] if len(sys.argv) > 1 else None) as tmp, TP.tables():
    adni, stage = Path(tmp) / "adni", "stage999"
    W.world(adni)
    S.join(adni)
    a = SimpleNamespace(adni=str(adni), stage=stage, out=Path(tmp) / "score.json", anchors=None, freesurfer=None, manifest=None, part=None)
    old = S.Reader(a)
    first, their = P.export_of(adni / "stage330/joined/F16_s42.npz")[:2]
    for s in X.SEEDS:
        if s != 42:  # the made-up world holds one copy: two noisy ones beside it
            g = np.random.default_rng(s)
            np.savez(adni / f"stage330/joined/F16_s{s}.npz", **{f"code_{k}": (v + .1 * g.standard_normal(v.shape)).astype(np.float32) for k, v in first.items()}, **{f"ids_{k}": v for k, v in their.items()}, meta="{}")
            old.codes[f"F16_s{s}"] = (adni / f"stage330/joined/F16_s{s}.npz", None, [32] * 16)
        old.read(f"F16_s{s}")
    names = old.names
    # the made-up table has other names: its first sixteen stand for the memory measures
    TWELVE = "ST29SV ST88SV ST12SV ST71SV ST24CV ST24TA ST83CV ST83TA ST44CV ST44TA ST103CV ST103TA".split()
    assert set(TWELVE) == set(P.GROUPS["medial temporal"]) and len(names) >= 16
    at_names = TWELVE + list(X.EXTRA) + [f"made-up {i}" for i in range(16, len(names))]
    first_reader = X.reader_of
    def renamed(a):
        r = first_reader(a); r.names = at_names; return r
    X.reader_of = renamed
    (adni / "stage330/score_r2.json").write_text(json.dumps({"names": at_names, "people": old.people, "tables": {"own": {"readable": list(range(len(names)))}}}))
    (adni / stage / "exports").mkdir(parents=True); (adni / stage / "curves").mkdir()
    rng, truth = np.random.default_rng(3), {}
    for s in X.SEEDS:
        base, ids, _ = P.export_of(adni / f"stage330/joined/F16_s{s}.npz")
        for arm in X.ARMS:
            for t, step in (("last", 20000), ("lowest", 5000)):
                noise = {"usual": 3.0, "leftright": .05}[arm] * (1 if t == "last" else 2)
                code = {k: (v[:, :, :64] + noise * rng.standard_normal(v[:, :, :64].shape)).astype(np.float32) for k, v in base.items()}
                truth[arm, s, t] = code
                np.savez(adni / stage / f"exports/{arm}_s{s}_{t}.npz", **{f"code_{k}": v for k, v in code.items()}, **{f"ids_{k}": ids[k] for k in ids}, meta=json.dumps({"arm": arm, "seed": str(s), "step": step}))
    X.join(adni, stage)
    for s in X.SEEDS:
        base = P.export_of(adni / f"stage330/joined/F16_s{s}.npz")[0]
        for arm in X.ARMS:
            for t in X.STEPS:
                plus, alone = (P.export_of(adni / stage / f"joined/{X.label(k, arm, t, s)}.npz")[0] for k in ("plus", "alone"))
                assert all(np.array_equal(plus[k], np.concatenate([base[k], truth[arm, s, t][k]], 2)) and np.array_equal(alone[k], truth[arm, s, t][k]) for k in base)
    print("ok   join: today's 512 numbers, then the arm's 64", flush=True)
    for i in range(4):
        a.part = f"{i}/4"; X.score(a)
    a.part = None
    kept = {f.name: f.stat().st_mtime_ns for f in (adni / stage / "parts").iterdir()}
    X.score(a)
    assert len(kept) == len(X.LABELS) == 27 and kept == {f.name: f.stat().st_mtime_ns for f in (adni / stage / "parts").iterdir()}
    sc = json.loads(a.out.read_text())
    r = {(arm, s): pickle.loads((adni / stage / "parts" / f"plus_{arm}_last_s{s}.pkl").read_bytes())["result"] for arm in X.ARMS for s in X.SEEDS}
    cols = [len(names) + at_names.index(n) for n in P.GROUPS["medial temporal"]]
    one = lambda arm, f: sum(f(r[arm, s], v)[..., c] for s in X.SEEDS for v in ("T1", "FLAIR") for c in cols) / (6 * len(cols))
    gap = [one("leftright", f) - one("usual", f) for f in (lambda x, v: np.asarray(x["r2h"][v]["kernel"]), lambda x, v: x["boot"][v])]
    g = sc["sets"]["12 medial temporal own parts"]["left-right minus usual"]["plus last"]
    assert np.allclose([gap[0], *np.percentile(gap[1], [2.5, 97.5])], [g["point"], g["lo"], g["hi"]], atol=1e-12)
    alone = sc["sets"]["16 memory measures, whole"]["left-right minus usual"]["alone last"]
    assert alone["point"] > 0 and alone["lo"] > 0, alone
    print(f"ok   main number counted again: {P.fmt(g)}; the cleaner code reads more alone: {P.fmt(alone)}", flush=True)
    for point, lo, beyond, want in ((.015, .001, .001, True), (.0149, .001, .01, False), (.02, 0.0, .01, False), (.02, -.001, .01, False), (.02, .01, -.001, False)):
        assert X.verdict({"point": point, "lo": lo}, {"point": beyond}) is want
    X.rules(a.out, adni / stage / "rule.txt")
    shutil.copy(a.out, adni / stage / "score.json")
    def recount():
        r = subprocess.run([sys.executable, str(Path(X.__file__).parent / "recount393.py"), str(adni), stage], capture_output=True, text=True)
        return (r.stdout + r.stderr).strip().splitlines()
    out = recount(); assert out[-1].startswith("RECOUNT AGREES"), out
    print("ok  ", " | ".join(out), flush=True)
    wrong = json.loads(a.out.read_text()); wrong["sets"]["12 medial temporal own parts"]["left-right minus usual"]["plus last"]["lo"] += 1e-4
    (adni / stage / "score.json").write_text(json.dumps(wrong)); assert recount()[-1].startswith("RECOUNT DISAGREES")
    print("ok   the recount notices a changed number", flush=True)
    f = adni / stage / "exports/usual_s1_last.npz"
    with np.load(f) as d: d = {k: d[k] for k in d.files}
    np.savez(f, **{**d, "meta": json.dumps({"arm": "usual", "seed": "1", "step": 15000})}); TP.refused("records arm", X.join, adni, stage)
    np.savez(f, **{**d, "meta": json.dumps({"arm": "leftright", "seed": "1", "step": 20000})}); TP.refused("records arm", X.join, adni, stage)
    k = adni / "stage330/parts/F16_s1.pkl"; x = pickle.loads(k.read_bytes()); x["result"]["r2h"]["T1"]["kernel"] = np.asarray(x["result"]["r2h"]["T1"]["kernel"]) + .01; k.write_bytes(pickle.dumps(x))
    TP.refused("away from", X.score, a)
    print("ok   a wrong step, a wrong arm and a changed saved read are refused\nSCORER TESTS PASS")
