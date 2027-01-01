"""Stage 368's scorer on stage 330's made-up world: the new four regions carry less noise, so every new code must read more there; the join puts each
region where it belongs; the gate and wrong files are refused; the job's three shares give the same report as one process."""
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage330")]
import test_score330 as W  # noqa: E402
import score368 as X  # noqa: E402

P, S, TP = W.P, W.S, W.TP
S.ARMS = {"F16": 16}


def main():
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni = Path(tmp) / "adni"
        W.world(adni)
        S.join(adni)
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None, part=None)
        old = S.Reader(a)
        old.read("F16_s42")
        names = old.names
        print(len(names), "measures, such as", names[:4])
        if X.LEFT not in names:  # the made-up table has other names: two of them stand for the hippocampi
            X.LEFT, X.RIGHT = names[0], names[1]
        P.GROUPS = {**P.GROUPS, "medial temporal": tuple(names[:6])}  # the made-up table lacks most of the twelve
        (adni / "stage330" / "score_r2.json").write_text(json.dumps({"names": names, "people": old.people, "tables": {"own": {"readable": list(range(len(names)))}}}))
        X.Q.codes_of = X.codes_of
        (adni / "stage368" / "exports").mkdir(parents=True)
        (adni / "stage368" / "curves").mkdir()
        rng, truth = np.random.default_rng(3), {}
        for k, g in enumerate(X.NEW):
            base, ids, meta = P.export_of(S.export_file(adni, "F16", g, 42, 20000))
            for step in (20000, 34000, 48000):
                run = X.RUN.format(region=g, s=42)
                code = {s: x + rng.standard_normal(x.shape) * 1e-3 * step / 1000 for s, x in base.items()}
                np.savez(adni / "stage368" / "exports" / f"{run}_step{step:05d}.npz", **{f"code_{s}": x for s, x in code.items()}, **{f"ids_{s}": ids[s] for s in ids},
                         meta=json.dumps({**meta, "run": f"{run}_step{step:05d}", "step": step}))
                truth[g, step] = code["val"].astype(np.float32)
            (adni / "stage368" / "curves" / f"F16_{g}_s42.json").write_text(json.dumps({"stop": 34000, "curve": [{"step": s, "heldout_loss": 1.0} for s in range(0, 48001, 2000)]}))
        a.stops = X.join(adni)
        folder = adni / "stage368" / "joined"
        codes = {k: P.export_of(folder / f"{k}_s42.npz")[0]["val"] for k in X.NAMES}
        for i in range(16):
            g, at = f"g{i:02d}", slice(32 * i, 32 * i + 32)
            assert np.array_equal(codes["OLD"][:, :, at], P.export_of(S.export_file(adni, "F16", g, 42, 20000))[0]["val"]), g
            for label, step in (("NEW48", 48000), ("NEW20", 20000), ("NEWstop", 34000)):
                assert np.array_equal(codes[label][:, :, at], truth[g, step] if g in X.NEW else codes["OLD"][:, :, at]), (label, g)
        for part in ("0/3", "1/3", "2/3"):
            a.part = part
            X.score(None, a)
        a.part = None
        kept = {f.name: f.stat().st_mtime_ns for f in (adni / "stage368" / "parts").iterdir()}
        X.score(Path(tmp) / "score.json", a)
        assert kept == {f.name: f.stat().st_mtime_ns for f in (adni / "stage368" / "parts").iterdir()} and len(kept) == 5
        sc = json.loads((Path(tmp) / "score.json").read_text())
        # the main number again, straight from the kept reads
        import pickle
        r = {k: pickle.loads((adni / "stage368" / "parts" / f"{k}_s42.pkl").read_bytes())["result"] for k in ("OLD", "NEW48")}
        cols = [len(names) + names.index(X.LEFT), len(names) + names.index(X.RIGHT)]
        one = lambda k, f: sum(f(r[k], v)[..., c] for v in ("T1", "FLAIR") for c in cols) / 4
        d = one("NEW48", lambda x, v: np.asarray(x["r2h"][v]["kernel"])) - one("OLD", lambda x, v: np.asarray(x["r2h"][v]["kernel"]))
        b = one("NEW48", lambda x, v: x["boot"][v]) - one("OLD", lambda x, v: x["boot"][v])
        g = sc["sets"]["hippocampus own part, mean of left and right"]["gains"]["NEW48"]
        assert np.allclose([d, *np.percentile(b, [2.5, 97.5])], [g["point"], g["lo"], g["hi"]], atol=1e-12)
        for point, want in ((0.015, True), (0.0149, False)):
            sc["sets"]["hippocampus own part, mean of left and right"]["gains"]["NEW48"]["point"] = point
            (Path(tmp) / "s.json").write_text(json.dumps(sc))
            assert X.rules(Path(tmp) / "s.json") is want
        kept = adni / "stage330" / "parts" / "F16_s42.pkl"
        x = pickle.loads(kept.read_bytes()); x["result"]["r2h"]["T1"]["kernel"] = np.asarray(x["result"]["r2h"]["T1"]["kernel"]) + 0.01; kept.write_bytes(pickle.dumps(x))
        TP.refused("away from its saved numbers", X.score, Path(tmp) / "score.json", a)
        f = adni / "stage368" / "exports" / f"{X.RUN.format(region='g06', s=42)}_step48000.npz"
        f.write_bytes((adni / "stage368" / "exports" / f"{X.RUN.format(region='g09', s=42)}_step48000.npz").read_bytes())
        TP.refused("records step", X.join, adni)
    print("TEST SCORE 368 PASSES")


main()
