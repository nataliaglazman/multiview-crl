"""Stage 375 on stage 330's made-up world (no real person): files to verdict. The small regions and the public features are made to hold what the big regions lack."""
import contextlib
import json
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage330")]
import test_score330 as W  # noqa: E402
import recount375 as RC  # noqa: E402
import score375 as X  # noqa: E402

P, S, TP, T = W.P, W.S, W.TP, W.T
S.ARMS = {"F16": 16, "F64": 64, "B64": 64}
MAPS, BOXES = HERE.parent / "stage330/maps330.npz", HERE.parent / "stage212/run/parcels212.npz"


def main():
    with tempfile.TemporaryDirectory() as tmp, TP.tables():
        adni, rng = Path(tmp) / "adni", np.random.default_rng(5)
        W.world(adni)
        S.join(adni)
        folder = adni / "stage330" / "joined"
        with np.load(folder / "F16_s42.npz") as d:
            f16 = {k: d[k] for k in d.files}
        for s in (1, 2):
            np.savez(folder / f"F16_s{s}.npz", **{k: v + 0.5 * rng.standard_normal(v.shape).astype(np.float32) if k.startswith("code_") else v for k, v in f16.items()})
        a = SimpleNamespace(adni=str(adni), anchors=None, freesurfer=None, manifest=None, part=None)
        codes_of = X.Q.codes_of
        old = S.Reader(a)
        for s in (42, 1, 2):
            old.read(f"F16_s{s}")
        names = old.names
        (adni / "stage368" / "parts").mkdir(parents=True)
        (adni / "stage368" / "parts" / "F16_s42.pkl").write_bytes((adni / "stage330" / "parts" / "F16_s42.pkl").read_bytes())
        (adni / "stage330" / "score_r2.json").write_text(json.dumps({"names": names, "people": old.people, "tables": {"own": {"readable": list(range(len(names)))}}}))
        fake = tuple(names[:12])
        X.HIPPO = fake[:2]
        X.SPLIT_UP = {"hippocampus": fake[:2], "amygdala": fake[2:4], "entorhinal": fake[4:8], "parahippocampal": fake[8:12]}
        P.GROUPS = {**P.GROUPS, "medial temporal": fake, "ventricles": fake[:6]}
        RC.MTL[:] = fake
        RC.QUESTIONS = {"B": ("FS", list(fake)), "A": ("FV", list(fake[:2]))}
        region = X.region_of_box(MAPS, BOXES)
        assert len(region) == 256 and set(region) == set(range(16))
        shared, local, _, _ = TP.factors()
        who = np.concatenate([T.IDS[s] for s in X.SPLITS])
        sig = np.stack([np.hstack([shared, 1.5 * local[:, [g * T.LOCAL // 16]]]) for g in region])
        feats = np.stack([np.einsum("bnk,bkc->bnc", sig, rng.standard_normal((256, sig.shape[2], 128))) + 2.0 * rng.standard_normal((256, len(who), 128)) for _ in range(2)]).astype(np.float16)
        (adni / "stage256").mkdir()
        np.savez(adni / X.FEATURES, features=feats, ids=who)
        X.join(adni, MAPS, BOXES)
        j = lambda label: P.export_of(adni / "stage375" / "joined" / f"{label}.npz")[0]
        assert np.array_equal(j("FF_s421")["val"], np.concatenate([j("F_s42")["val"], j("F_s1")["val"]], axis=2)) and j("FL_s1")["val"].shape[2] == 2560 and j("FSV_s1")["val"].shape[2] == 1536
        # the components are the training people's: changing the others' features leaves them alone
        ids = P.export_of(adni / "stage375" / "joined" / "F_s42.npz")[1]
        changed = feats.copy(); changed[:, :, len(ids["train"]):] *= 3
        np.savez(adni / "f2.npz", features=changed, ids=who)
        one, two = X.public(adni / X.FEATURES, region, ids), X.public(adni / "f2.npz", region, ids)
        assert np.allclose(one["train"], two["train"], atol=1e-4) and not np.allclose(one["val"], two["val"], atol=1e-2)
        for part in range(4):
            a.part = f"{part}/4"
            X.score(None, a)
        a.part = None
        X.score(Path(tmp) / "score.json", a)
        words = X.rules(Path(tmp) / "score.json")
        sc = json.loads((Path(tmp) / "score.json").read_text())
        RC.kept(adni, Path(tmp) / "kept.json")
        kept = json.loads((Path(tmp) / "kept.json").read_text())
        for q, (x, y, name) in X.MAIN.items():
            d = sc["sets"][name]["gains"][f"{x} - {y}"]
            assert np.allclose(kept[q], [d["point"], d["lo"], d["hi"]], atol=1e-10), (q, kept[q], d)
        for x in ("FS", "FV"):  # the bases' mean is the gain
            b = sc["sets"][X.B_SET]
            assert np.isclose(np.mean([b["by base"][f"{x} - FF, base {s}"]["point"] for s in X.SEEDS]), b["gains"][f"{x} - FF"]["point"])
        RC.refit(adni, Path(tmp) / "refit.json", a)
        for (p, lo, hi), want in (((.03, .001, .06), "adds something"), ((.03, -.001, .06), "can't tell"), ((.029, .01, .04), "can't tell"), ((.0, -.02, .029), "nothing worth having")):
            assert X.verdict({"point": p, "lo": lo, "hi": hi}) == want
        np.savez(adni / X.FEATURES, features=feats, ids=who[::-1])
        TP.refused("another order", X.join, adni, MAPS, BOXES)
        f = adni / "stage330" / "parts" / "F16_s1.pkl"
        x = pickle.loads(f.read_bytes()); x["result"]["r2h"]["T1"]["kernel"] = np.asarray(x["result"]["r2h"]["T1"]["kernel"]) + 0.01; f.write_bytes(pickle.dumps(x))
        TP.refused("away from its saved numbers", X.score, Path(tmp) / "score.json", a)
        print("verdicts in the made-up world", words)
    print("TEST 375 PASSES")


main()
