"""Stage 365: reads the rules (NOTES.md) from what five365.py and stage 323's part 4 saved. Plain NumPy. The checks come first; if one fails, nothing else is
computed. Group results only.

  python read365.py OUT.json --new DIR --saved DIR [--out TXT]           # DIR: five365.py's parts; stage 323d's parts
"""

import argparse
import json
from pathlib import Path

import numpy as np

MAIN, PLAIN = ("E", "R", "A"), ("W", "Wraw", "P", "Praw")
NAMES = {"E": "contrastive, 16 regions", "R": "contrastive, whole brain", "A": "autoencoder", "W": "plain, whole, natural", "Wraw": "plain, whole, equal sizes", "P": "plain, regions, natural",
         "Praw": "plain, regions, equal sizes", "X": "people shuffled", "true": "the true five"}
SCANS, NOW, TENTH = ("both", "T1", "FLAIR"), "as now", "a tenth"
SMALL, SAME, KNOWN, BLIND = 0.04, 0.001, 0.05, (0.95, 1.05)


def files(folder, how, code):
    """The arrays of one code's files side by side (the sets are the last axis), sets in the order of their names."""
    found = sorted(Path(folder).glob(f"{how}_{code}_*of*.npz"))
    assert found and len(found) == int(found[0].stem.split("of")[-1]), (folder, how, code, "a file is missing")
    got = []
    for f in found:
        with np.load(f, allow_pickle=False) as d:
            got.append({k: d[k] for k in d.files})
    assert len({(tuple(g["ways"]), int(g["held"])) for g in got}) == 1
    names = np.concatenate([g["names"].astype(str) for g in got])
    order = np.argsort(names)
    assert len(set(names)) == len(names)
    out = {k: np.concatenate([g[k] for g in got], axis=-1)[..., order] for k in got[0] if k == "price" or k.startswith(("unread ", "several "))}
    return {**out, "names": names[order], "ways": [str(x) for x in got[0]["ways"]], "held": int(got[0]["held"])}


def point(x):
    """(1 + resamples,) -> [everyone once, low, high], as in stage 304."""
    return [float(x[0]), *(float(v) for v in np.percentile(x[1:], [2.5, 97.5]))]


def missed(found, price, share):
    """found (copies, 1 + resamples, sets), price (1 + resamples, sets), share as found. Per copy and resample: the rule's miss, the simple guess's miss, the
    signed miss, the correlation of the predicted and the found shares over the sets."""
    said = price * share
    guess = price * (found.mean(2) / price.mean(1))[..., None]
    p, f = share, found / price
    p, f = p - p.mean(2, keepdims=True), f - f.mean(2, keepdims=True)
    return np.abs(found - said).mean(2), np.abs(found - guess).mean(2), (found - said).mean(2), (p * f).sum(2) / np.sqrt((p**2).sum(2) * (f**2).sum(2))


def read(found, price, share):
    miss, guess, signed, together = missed(found, price, share)
    mid = lambda x: point(np.median(x, 0))
    return {"miss": mid(miss), "guess": mid(guess), "better": mid(guess - miss), "better, medians first": point(np.median(guess, 0) - np.median(miss, 0)), "signed": mid(signed), "correlation": mid(together),
            "predicted %": mid(100 * (price * share).mean(2) / price.mean(1)), "found %": mid(100 * found.mean(2) / price.mean(1)), "copies": {"miss": miss[:, 0].tolist(), "guess": guess[:, 0].tolist(), "correlation": together[:, 0].tolist()}}


def verdict(rows):
    """rows: {code: read()} of the three codes."""
    one, two = {c: v["miss"][2] <= SMALL for c, v in rows.items()}, {c: v["better"][1] > 0 for c, v in rows.items()}
    word = ("IT HOLDS" if all(one.values()) and all(two.values()) else "ONLY ON AVERAGE" if all(one.values()) else "IT FAILS" if any(v["miss"][1] > SMALL for v in rows.values()) else "UNCLEAR")
    return one, two, word


def checks(new, old):
    """The checks of the rules: ({name: number}, passed)."""
    out = {"price": 0.0, "unread share of u": 0.0}
    for key, n in new.items():
        o = old[key]
        assert np.array_equal(n["names"], o["names"]) and n["held"] == o["held"] and n["ways"] == [NOW, TENTH] and o["ways"][0] == NOW, key
        assert n["unread u"][:, 0].shape == o["several unread"].shape, (key, "copies")
        out["price"] = max(out["price"], float(np.abs(n["price"] - o["several price"]).max()))
        out["unread share of u"] = max(out["unread share of u"], float(np.abs(n["unread u"][:, 0] - o["several unread"]).max()))
    left = lambda key: float((new[key]["price"][0] * new[key]["unread both"][0, 0, 0]).mean() / new[key]["price"][0].mean())
    out["left with the true five"], out["left with the people shuffled"] = left(("both", "true")), left(("both", "X"))
    beside = {f"left with the people shuffled, {h}": left((h, "X")) for h in SCANS[1:]}
    ok = {"price": out["price"] <= SAME, "unread share of u": out["unread share of u"] <= SAME, "left with the true five": out["left with the true five"] <= KNOWN,
          "left with the people shuffled": BLIND[0] <= out["left with the people shuffled"] <= BLIND[1]}
    return {"numbers": out, "passed": ok, "beside": beside}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("--new", required=True)
    p.add_argument("--saved", required=True)
    p.add_argument("--out")
    a = p.parse_args()
    keys = [(h, c) for h in SCANS for c in (*MAIN, *PLAIN, "X")] + [("both", "true")]
    new, old = ({k: files(folder, *k) for k in keys} for folder in (a.new, a.saved))
    d = {"checks": checks(new, old), "sets": len(new["both", "R"]["names"]), "held out": new["both", "R"]["held"], "resamples": len(new["both", "R"]["price"]) - 1}
    c, lines = d["checks"], []
    good = all(c["passed"].values())
    lines.append(f"{d['sets']} sets of five measures, {d['held out']} people, {d['resamples']} resamples")
    lines += [f"Check, {k}: {'largest distance ' + format(max(v, 1e-12), '.1e') if k in ('price', 'unread share of u') else format(100 * v, '.1f') + '%'}: {'PASSES' if c['passed'][k] else 'FAILS'}" for k, v in c["numbers"].items()]
    lines += [f"  beside: {k} {100 * v:.1f}%" for k, v in c["beside"].items()]
    lines.append("ALL CHECKS PASS" if good else "A CHECK FAILS: NOTHING IS READ")
    if good:
        found = lambda k, way: old[k]["several bias"][:, old[k]["ways"].index(way)]
        f, s = lambda x, n=3: f"{x[0]:.{n}f} [{x[1]:.{n}f}, {x[2]:.{n}f}]", lambda x: f"{x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}]"
        rows = {k: read(found(("both", k), NOW), old["both", k]["several price"], new["both", k]["unread both"][:, 0]) for k in MAIN}
        one, two, word = verdict(rows)
        lines.append("\nTHE RULES. Both scans, usual adjustment")
        for k, v in rows.items():
            lines.append(f"  {NAMES[k]:25s} miss {f(v['miss'], 4)}, copies " + ", ".join(f"{x:.4f}" for x in v["copies"]["miss"]) + f": line 1 {'PASSES' if one[k] else 'NOT PASSED'}")
            lines.append(f"  {'':25s} simple guess's miss {f(v['guess'], 4)}, minus the rule's {s(v['better'])}: line 2 {'PASSES' if two[k] else 'NOT PASSED'}   (medians first, then the difference: {s(v['better, medians first'])})")
        lines.append(f"VERDICT: {word}")
        d["rules"] = {"codes": rows, "line 1": one, "line 2": two, "verdict": word}
        d["each set"] = {k: {"names": new["both", k]["names"].tolist(), "predicted share": np.median(new["both", k]["unread both"][:, 0, 0], 0).tolist(),
                             "found share": np.median(found(("both", k), NOW)[:, 0] / old["both", k]["several price"][0], 0).tolist(), "price": old["both", k]["several price"][0].tolist()} for k in MAIN}
        lines.append("\nShown beside it, no verdict. Predicted % and found % of the bias with nothing adjusted; miss; simple guess's miss minus it; average signed miss (found minus predicted); correlation over the sets")
        d["beside"] = {}
        for way, forms in ((NOW, (("u and v", "both", 0), ("u only", "u", 0))), (TENTH, (("u and v, usual reading", "both", 0), ("u only, usual reading", "u", 0), ("u and v, read gently", "both", 1)))):
            for name, what, j in forms:
                for h in SCANS:
                    lines.append(f"{way}; {name}; {h}")
                    for k in (*MAIN, *PLAIN):
                        v = d["beside"][f"{way}; {name}; {h}; {k}"] = read(found((h, k), way), old[h, k]["several price"], new[h, k][f"unread {what}"][:, j])
                        lines.append(f"  {NAMES[k]:28s} {f(v['predicted %'], 1)}, {f(v['found %'], 1)}; {f(v['miss'])}; {s(v['better'])}; {s(v['signed'])}; {v['correlation'][0]:+.2f} [{v['correlation'][1]:+.2f}, {v['correlation'][2]:+.2f}]")
        d["unread share of v"] = {f"{h} {k}": point(np.median(new[h, k]["unread v"][:, 0].mean(2), 0)) for h in SCANS for k in (*MAIN, *PLAIN)}
        lines.append("\nMean unread share of v (usual reading): " + "; ".join(f"{k} {v[0]:.3f}" for k, v in d["unread share of v"].items()))
    Path(a.result).write_text(json.dumps(d, indent=1))
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
