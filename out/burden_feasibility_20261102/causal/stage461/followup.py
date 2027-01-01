"""Descriptive checks after the first ADNI decomposition. Inputs are group means and draws."""
import json

import numpy as np
import pandas as pd

from anatomy import ARMS, ORDER, ROOT, describe, save


def entry(mm, outcome, comparison, samples, own=False):
    return dict(mm=mm, outcome=outcome, comparison=comparison,
                **dict(zip(("mean", "lo", "hi", "s42", "s1", "s2"), describe(samples, own))))


def compare(mm):
    stage = "stage427/back" if mm == 1 else "stage420/back"
    for outcome in ("whole", "all", "faint"):
        own = outcome != "whole"
        folder = ("stage447/back/late" if mm == 1 else "stage447/back/now") if own else stage
        with np.load(ROOT.parent / folder / "draws.npz") as z:
            def contrast(k):
                a, b = [z[f"{k}|{h}|{outcome}"] if own else z[f"{k}_{h}"][:, :, 0]
                        for h in ORDER[:2]]
                return a - b
            c, a, cross, ae, *within = map(contrast, ARMS[mm, own])
            yield entry(mm, outcome, "T1 minus FLAIR, change in lead", cross - ae - c + a, own)
            if within:
                yield entry(mm, outcome, "T1 minus FLAIR, within over cross", within[0] - cross, own)
                if not own:
                    yield entry(mm, outcome, "within over cross without thickness",
                                z["a_side"][:, :, 1] - z["m_side"][:, :, 1])
    with np.load(ROOT.parent / stage / "bias_draws.npz") as z:
        for method in ("bias", "usual"):
            c, a, cross, ae, *within = [z[f"{k}_{method}"][:, :, 0] for k in ARMS[mm, False]]
            for name, diff in (("cross over localAE", ae - cross), ("plain", a - c)):
                yield entry(mm, method, name, diff)
            if within:
                yield entry(mm, method, "within over localAE", ae - within[0])
                yield entry(mm, method, "within over cross", cross - within[0])


def targets():
    parts = []
    estimates = pd.read_csv(ROOT / "anatomy.csv")
    for mm, folder, cols in [(1, "stage427/after/r2-1mm-ae-small.csv", ("one match", "contrastive small")),
                              (2, "stage428/after/r2-sizes-2mm.csv", ("one 512", "small 512"))]:
        x = pd.read_csv(ROOT.parent / folder).set_index("ADNI name")
        assert len(x) == 253 and x.index.is_unique
        p, q = cols
        x["Cgain"] = x[q] - x[p]
        x["Again"] = x["autoencoder small"] - x["autoencoder"]
        x["local"] = x[q] - x["autoencoder small"]
        x["plain"] = x[p] - x["autoencoder"]
        target = estimates.query("mm==@mm and measure=='whole' and metric=='both'").set_index("comparison")
        for col in ("local", "plain", "Cgain", "Again"):
            np.testing.assert_allclose(x.groupby("kind")[col].mean().mean(), target.loc[col, "mean"], atol=.0002)
        if parts:
            pd.testing.assert_frame_equal(parts[0][["FreeSurfer name","kind"]], x[["FreeSurfer name","kind"]])
        parts.append(x)
    rows = []
    x, y = parts
    for family in ["all", *x.kind.unique()]:
        idx = x.index if family == "all" else x.index[x.kind == family]
        a, b = x.loc[idx], y.loc[idx]
        row = dict(family=family, count=len(a), corr_local=a.local.corr(b.local),
                   corr_plain=a.plain.corr(b.plain), both_positive=((a.local > 0) & (b.local > 0)).sum(),
                   both_over=((a.local >= .015) & (b.local >= .015)).sum(),
                   both_under=((a.local <= -.015) & (b.local <= -.015)).sum())
        for mm, d in [(1, a), (2, b)]:
            gains = d[["Cgain", "Again"]]
            centred = gains - gains.groupby(d.kind).transform("mean")
            row.update({f"{mm}mm_{k}": v for k, v in dict(
                positive=(d.local > 0).sum(), over=(d.local >= .015).sum(), under=(d.local <= -.015).sum(),
                corr_gain=d.Cgain.corr(d.Again), corr_centred=centred.Cgain.corr(centred.Again),
                both_gain=((d.Cgain > 0) & (d.Again > 0)).sum()).items()})
        rows.append(row)
    save("measures.csv", rows)


def external(folder):
    report = json.loads((folder / "result.json").read_text())
    assert report["people"] == 1354 and report["measures"] == 146
    assert report["penalty chosen"]["usable"]
    rows = []
    with np.load(folder / "draws.npz") as z:
        for mm, codes, name in [(1,"nb","local"),(2,"oe","withinLead"),(2,"tu","tuned"),
                                (2,"os","withinOverCross"),(2,"se","local"),(1,"ca","plain"),(2,"pq","plain")]:
            a, b = codes
            t, f, j = [z[a+s] - z[b+s] for s in ("_T1","_FLAIR","")]
            for view, diff in zip(("T1","FLAIR","both","added by FLAIR","T1 minus FLAIR"),
                                  (t, f, j, j-t, t-f)):
                rows.append(entry(mm, view, name, diff))
            if codes in ("nb","oe","tu"):
                q = ("nb","oe","tu").index(codes) + 1
                ref, = [v for k, v in report["gaps"].items() if k.startswith(f"question {q},")]
                np.testing.assert_allclose(describe(j, False)[:3], ref[:3], atol=1e-9)
    save("external.csv", rows)


if __name__ == "__main__":
    save("differences.csv", [row for mm in (1, 2) for row in compare(mm)])
    targets()
    folder = ROOT.parent / "stage460/back"
    if (folder / "result.json").exists() and (folder / "recount.log").exists():
        assert "RECOUNT AGREES" in (folder / "recount.log").read_text()
        external(folder)
