"""Stage 479 (RULES.md): the four questions, from stage 463's result and from the readings of the made-up changes. Group results only.   python answer479.py O"""
import json
import sys
from pathlib import Path

import numpy as np

import netlist as N
import score425 as S
import words479 as W


def main(O):
    res, way = json.loads((O / "result.json").read_text()), json.loads((O / "way.json").read_text())
    p = S.People(O)
    main_, part = S.weights(p)["both kinds"], {f"{k}{s}": dict(np.load(O / f"changes/{k}{s}.npz")) for k in N.NAME for s in N.COPIES[k]}
    if not all(np.isfinite(v).all() for x in part.values() for v in x.values()):
        raise SystemExit("C3 FAILS: not finite")
    raw = {n: np.load(O / f"parts/{n}.npz")[("" if way["way"] == "left out" else "kept_") + "all"] @ main_ for n in part}
    far = max(abs(float(part[n]["volumes, clean"][0] @ main_) - float(raw[n][0])) for n in part)
    if way["way"] == "left out" and not far <= 1e-6:
        raise SystemExit(f"C4 FAILS: the reading from unchanged scans comes back only within {far:.1e}")
    full = lambda x: S.ends(x) + [x[:, 0].tolist()]
    of = lambda k, what: np.stack([part[f"{k}{s}"][what] if part[f"{k}{s}"][what].ndim == 1 else part[f"{k}{s}"][what] @ main_ for s in N.COPIES[k]])
    one, two, four = (tuple(res["gaps"][q]) for q in (N.Q1, N.Q2, N.Q4))
    studies = [tuple(res["differences, by study"][f"{N.Q1}; {S.STUDIES[s]}"][:3]) for s in np.unique(p.study)]
    bright, place = full(of("n", "brightness") - of("p", "brightness")), (float(of("n", "position")[:, 0].mean()), float(of("p", "position")[:, 0].mean()))
    words = {"question 1": W.holds(one), "question 2": W.lost(two), "question 3": W.out(bright, place)}
    words |= {"the repair": W.repair(*words.values()), "question 4": W.lead(four), "may say 'in each study'": W.in_each_study(studies)}
    if not way["usable"]:
        words = dict.fromkeys(words, "NO ANSWER: exchanged people do not read about 0")
    out = {"answers": words, "question 1": one, "question 1, by study": dict(zip([S.STUDIES[s] for s in np.unique(p.study)], studies)), "question 2": two, "question 3, brightness": bright, "question 3, position": place, "question 4": four}
    out["changes"] = {f"{N.NAME[k]}; {what}": full(of(k, what)) for k in N.NAME for what in ("brightness", "position", "volumes, clean", "volumes, curve", "volumes, moved")}
    out["study told from one scan's code (chance .25), T1 and FLAIR"] = {N.NAME[k]: np.mean([np.load(O / f"changes/study_{k}{s}.npz")["study"] for s in N.THREE], 0).tolist() for k in "nlpwca"}
    f3 = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]" + (" (" + " ".join(f"{x:+.4f}" for x in v[3]) + ")" if len(v) > 3 else "")
    lines = [f"{k}: {v}" for k, v in words.items()] + ["", f"question 1, LD after NP minus usual as it is: {f3(one)}"] + [f"  {k}: {f3(v)}" for k, v in out["question 1, by study"].items()]
    lines += [f"question 2, LD after NP minus LD: {f3(two)}", f"question 3, brightness, LD after NP minus usual as it is: {f3(bright)}; position {place[0]:+.4f} against {place[1]:+.4f}", f"question 4, contrastive minus autoencoder: {f3(four)}", ""]
    lines += [f"{k}: {f3(v)}" for k, v in out["changes"].items()] + [f"study told from one scan's code, {k}: T1 {v[0]:.3f}, FLAIR {v[1]:.3f}" for k, v in out["study told from one scan's code (chance .25), T1 and FLAIR"].items()]
    (O / "answer.json").write_text(json.dumps(out, indent=1))
    (O / "answer.txt").write_text("\n".join(lines) + "\n")
    print("ANSWER WRITTEN", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
