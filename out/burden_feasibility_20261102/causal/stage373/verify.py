"""Verify the frozen measurements against the exported codes, without reading outcomes."""
import json
import numpy as np

from roster import S, D, OLD, NEW, TEST, runs, sha
from score import log_volume


def verify():
    m = json.loads((S/"manifest.json").read_text())
    assert m["decisions"] == sha(S/"decisions.csv") and m["program"] == sha(S/"score.py")
    assert m["rules"] == sha(S/"rules.md")
    checks = {}
    for group, seed, name, folder in runs():
        path = S/"blind"/f"{name}.npz"
        identity = m["models"][name]
        assert sha(path) == identity["scores"] and sha(folder/"model.pt") == identity["model"]
        with np.load(path) as d, np.load(D/"causal"/(folder.name + ".npz")) as f:
            ref = np.stack([f["emb_view1"], f["emb_view2"]]).astype(float)
            assert ref.shape == d["raw"].shape == (2, 1000, 8)
            rms = float((np.sqrt(((ref-d["raw"])**2).mean(1)) / ref.std(1)).max())
            assert np.isfinite(rms)
            info = dict(rms=rms)
            if group not in NEW:
                old = OLD / ("more" if group in ("e100", "harm", "tau1") else "")
                orig = old / "blind" / f"{name}.npz"
                with np.load(orig) as b:
                    assert b["model"] == d["model"]
                    gap = np.abs(log_volume(d["eig"][:, :, 0]) - b["metrics"][:, TEST, 0])
                    info.update(mean_gap=float(gap.mean()), max_gap=float(gap.max()),
                                above_limit=int((gap > .05).sum()), exact_replay=np.array_equal(b["raw"], d["raw"]))
                    assert gap.mean() <= .05 and (gap > .05).mean() <= .01
                if rms > .001 and info["exact_replay"]:
                    prev = json.loads((old / "replay.json").read_text())[name]
                    assert sha(orig) == prev["scores"] and identity["model"] == prev["checkpoint"]
                    assert prev["source"] == folder.name + ".npz"
                    assert abs(prev["score_vs_archive"] - rms) <= 1e-12
                    assert max(prev[k] for k in ("tf32_vs_archive", "fp32_vs_score", "fp32_b16_vs_score")) <= .001
                    info["precision"] = "byte-identical outputs to verified stage 372 replay"
            checks[name] = info
    (S/"replay.json").write_text(json.dumps(checks, indent=2, allow_nan=False)+"\n")
    exceptions = [k for k, v in checks.items() if v["rms"] > .001]
    unresolved = [k for k in exceptions if "precision" not in checks[k]]
    print(len(checks), "raw comparisons, exceptions", exceptions, "unresolved", unresolved)
    print("Largest absolute log-volume difference", max(v.get("max_gap", 0) for v in checks.values()))
    assert not unresolved


if __name__ == "__main__":
    verify()
