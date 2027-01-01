"""Stage 413's reading (rules: RULES.md, AMENDMENT.md).   From the repository root with stage 398's env398.sh.

    python score413.py rival                  the 128 and 512 loudest patterns and stage 326's ten 128-number codes with this stage's reader -> rival.json
    python score413.py codes new:512:6 ...    the codes of finished runs (card): last checkpoint, every kept checkpoint, the layer before the code
    python score413.py read                   everything whose codes are there -> scores.json, read.txt
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
D, ROOT = S.parents[1], S.parents[3]
OUT = S
sys.path[:0] = [str(S.parent / q) for q in ("stage267", "stage277", "stage413", "stage398", "stage302", "stage296", "stage414")]
import wide413 as W  # noqa: E402

NAME = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a{}_nb1999_codebatch_predict0_c{}_20k_s{}"
KIND, SCANS, STEPS = {"new": "_quiet398", "old": ""}, ("T1", "FLAIR"), range(2000, 20001, 2000)
PLAN = [("new", 512, s) for s in range(6, 11)] + [("new", 128, s) for s in (6, 7, 8)] + [("old", 512, s) for s in (6, 7)]
name = lambda k, c, s: NAME.format(KIND[k], c, s)
label = lambda k, c, s: f"{'turned up' if k == 'new' else 'as drawn'}, {c} numbers, seed {s}"


def rival():
    names, own = W.truth()
    with np.load(S.parent / "stage398/loud.npz") as z:
        jobs = {(f"{k} patterns", t): (z[t][:, :k], own) for k in (128, 512) for t in SCANS}
    for kind in ("", "_nb1999"):
        for s in range(6, 11):
            with np.load(S.parent / f"stage326/bundles/ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s326a40{kind}_codebatch_predict0_c128_50k_s{s}.s50000.npz", allow_pickle=True) as b:
                seven = [names.index(n) for n in json.loads(str(b["meta"]))["content_factor_names"]]     # the same people; these bundles leave the spot out of the list
                assert len(seven) == 7 and np.allclose(b["z_own"], own[:, seven], atol=1e-5)
                jobs |= {(f"stage 326, 128 numbers, {'random' if kind else 'look-alike'} batches, seed {s}", t): (b[e], own) for t, e in zip(SCANS, ("emb_view1", "emb_view2"))}
    out = {}
    with ProcessPoolExecutor(4) as pool:
        for (n, t), r in zip(jobs, pool.map(W.read, jobs.values())):
            out.setdefault(n, {})[t] = r
            print(n, t, " ".join(f"{q} {x:.2f}" for q, x in zip(names, r)), flush=True)
    (S / "rival.json").write_text(json.dumps({"names": names, "reads": out}, indent=1) + "\n")


def codes(which):
    sys.path.insert(0, str(S.parent / "stage267"))
    import warm                               # stage 267's, before any module puts another folder with a warm.py in front
    assert Path(warm.__file__).parent.name == "stage267"
    import score398 as P
    from layer398 import inputs
    (OUT / "codes").mkdir(exist_ok=True)
    for w in which:
        k, c, s = w.split(":")
        n, at = name(k, c, s), OUT / "codes" / w.replace(":", "_")
        assert (D / "logs" / f"{n}.log").read_text().strip().endswith("DONE"), n
        P.codes_of(D / "runs" / n, Path(f"{at}.npz")), P.course(D / "runs" / n, Path(f"{at}_course.npz"))
        code, maps, last = inputs(str((D / "runs" / n).relative_to(ROOT)), True)
        with np.load(f"{at}.npz") as z:
            gap = max(np.abs(code[i] - z["test"][i]).max() / z["test"][i].std() for i in range(2))
        assert gap < 1e-2, f"the caught layer's code differs by {gap}"
        np.savez(f"{at}_layer.npz", T1=maps[0].astype(np.float32), FLAIR=maps[1].astype(np.float32))
        print("codes of", w, flush=True)


def one(job):
    os.sched_setaffinity(0, range(os.cpu_count()))      # an import pins the workers to one core
    kind, args = job
    if kind == "training people":
        from clean414 import fitted_on_training
        x, own, x_new, own_new = args
        keep = x.std(0) > W.FLAT
        return fitted_on_training((x[:, keep].astype(float), own, x_new[:, keep].astype(float), own_new))
    if kind == "matching":
        import score398 as P
        return P.matching(*args)
    if kind == "layer":
        import torch
        torch.set_num_threads(1)
        import layer398 as L                  # stage 384's reader for the layer, as in stage 398's point 7
        return [float(r) for r in L.read(L.z(args[0]), args[1])]
    return W.read(args)


def checked(k, c, s):
    import score296 as S6
    text = (D / "logs" / f"{name(k, c, s)}.log").read_text()
    a, b = S6.losses(text)
    args = [json.loads((D / "runs" / n / "report.json").read_text())["args"] for n in (name(k, c, s), name(k, 11, s))]
    differ = sorted(q for q in args[0].keys() | args[1].keys() if args[0].get(q) != args[1].get(q))
    return {"DONE": S6.finished(text), "loss at 50 and 20,000": [a, b], "differs in": differ, "width": args[0]["content_units"],
            "passes": bool(S6.finished(text) and a and b is not None and b <= .5 * a and set(differ) <= {"out", "content_units"} and args[0]["content_units"] == str(c))}


def read():
    from clean414 import own_parts
    from quiet398 import OLD
    names, own = W.truth()
    assert np.allclose(own_parts(OLD)[2], own, atol=1e-4), "the own parts are not the bundles'"
    train, i = own_parts(OLD)[1], names.index("spot")
    was = json.loads((OUT / "scores.json").read_text())["runs"] if (OUT / "scores.json").exists() else {}
    out, jobs = {}, {}
    for r in PLAN:
        at, key = OUT / "codes" / "_".join(map(str, r)), label(*r)
        if not Path(f"{at}_layer.npz").exists():
            continue
        if key in was:
            out[key] = was[key]
            continue
        with np.load(f"{at}.npz") as z, np.load(f"{at}_course.npz") as h, np.load(f"{at}_layer.npz") as m:
            a, b = z["train"], z["test"]
            check = {**checked(*r), "finite": bool(np.isfinite(a).all() and np.isfinite(b).all())}
            out[key] = {"check": check, "numbers with a spread": [int((q.std(0) > W.FLAT).sum()) for q in b]}
            if not (check["passes"] and check["finite"]):
                print("A CHECK FAILS, NOT READ:", key, check)
                continue
            jobs[key, "matching", ""] = "matching", (a, b)
            for v, t in enumerate(SCANS):
                jobs[key, "reads", t] = "code", (b[v], own)
                jobs[key, "fitted on the training people", t] = "training people", (a[v], train, b[v], own)
                jobs[key, "layer before the code", t] = "layer", (m[t], own)
                for q in STEPS:
                    jobs[key, f"step {q}", t] = "code", (h[f"test_{q}"][v], own)
    with ProcessPoolExecutor(5) as pool:
        for (key, what, t), r in zip(jobs, pool.map(one, jobs.values())):
            if t:
                out[key].setdefault(what, {})[t] = r
            else:
                out[key][what] = r
    (OUT / "scores.json").write_text(json.dumps({"names": names, "runs": out}, indent=1) + "\n")
    L, ok = [], {k: x for k, x in out.items() if "reads" in x}
    spot = lambda x: min(x[t][i] for t in SCANS)
    for k, x in out.items():
        L.append(f"{k}: check {'passes' if k in ok else 'FAILS'} {x['check']}; numbers with a spread {x['numbers with a spread']}")
        if k in ok:
            L += [f"  {w} {t:5s} " + " ".join(f"{n} {r:.2f}" for n, r in zip(names, x[w][t])) for w in ("reads", "layer before the code", "fitted on the training people") for t in SCANS]
            L += ["  the spot by step (weaker scan) " + " ".join(f"{q // 1000}k {spot(x[f'step {q}']):.2f}" for q in STEPS), "  " + ", ".join(f"{q} {v:.3f}" for q, v in x["matching"].items())]
    held = lambda k, c: [spot(ok[label(k, c, s)]["reads"]) >= W.BAR for kk, cc, s in PLAN if (kk, cc) == (k, c) and label(k, c, s) in ok]
    a, b = held("new", 512), held("new", 128)
    L.append(f"MAIN QUESTION: {sum(a)} of {len(a)} read so far (of 5): " + ("PASSES" if sum(a) >= 3 else "DOES NOT PASS" if len(a) - sum(a) >= 3 else "open"))
    L.append(f"128 NUMBERS: {sum(b)} of {len(b)} read so far (of 3): " + ("YES" if sum(b) == 3 else "NO" if len(b) > sum(b) else "open"))
    (OUT / "read.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"rival": rival, "codes": lambda: codes(sys.argv[2:]), "read": read}[sys.argv[1]]()
