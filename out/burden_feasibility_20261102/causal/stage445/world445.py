"""Stage 445, rehearsal only: made-up people, with known answers. No real data.
   python world445.py make ADNI PEOPLE TRAIN USED   a folder with made-up IDs, brain volumes and codes: S is read with the damage in it, D without
   python world445.py driver SCRIPT ARGS            SCRIPT run as the job runs it, with the made-up table of measures
   python world445.py answers ADNI                  the three made-up codes of RULES.md, the reader against stage 371's own, both programs against each other"""
import csv
import json
import os
import runpy
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
LATENT = 12
SPLITS = ("train", "val", "test")


def world(adni):
    """Everybody's IDs, hidden numbers, the used rows, and 253 measures that are straight lines of the hidden numbers."""
    ids = [np.load(adni / f"bank_n4_96/{s}_ids.npy", allow_pickle=True).astype(str) for s in SPLITS]
    n, total = len(ids[0]), sum(map(len, ids))
    r = np.random.default_rng(7)
    z = r.standard_normal((total, LATENT))
    used = int(os.environ.get("W445_USED", 982)), int(os.environ.get("W445_HELD", 272))
    rows = np.sort(np.r_[r.choice(n, used[0] - used[1], replace=False), n + r.choice(total - n, used[1], replace=False)])
    y = z @ r.standard_normal((LATENT, 253))
    return ids, z, rows, y


def patch(adni):
    import both304 as B

    import all371 as X

    names = [x["name"] for x in json.loads((Path(X.__file__).parent / "measures371.json").read_text())["measures"]]
    order = np.random.default_rng(5).permutation(253)
    ids, _, rows, y = world(adni)

    def table(name, given, _a):
        assert name == "whole" and np.array_equal(np.concatenate(given), np.concatenate(ids))
        return [names[i] for i in order], rows, y[rows][:, order], None, 1

    B.table, X.PEOPLE, X.NEW_PEOPLE = table, len(rows), int((rows >= len(ids[0])).sum())


def make(adni, total, n):
    import encode445 as E

    held = total - n
    cut = {"train": slice(0, n), "val": slice(n, n + held // 2), "test": slice(n + held // 2, total)}
    (adni / "bank_n4_96").mkdir(parents=True), (adni / "bank_n4_64").mkdir()
    ids = np.array([f"made{i:05d}" for i in range(total)])
    for s, c in cut.items():
        np.save(adni / f"bank_n4_96/{s}_ids.npy", ids[c])
    _, z, _, _ = world(adni)
    with open(adni / "bank_n4_64/manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([["subject", "mask_ml_t1"], *([i, 1000 + 100 * v] for i, v in zip(ids, z[:, 0]))])
    (u, v), (who, two) = E.study_amounts(total), E.cleaners(n)
    lines = []
    for kind, size, loud in (("S", 1.0, 0.25), ("D", 0.02, 0.25), ("AE", 1.0, 0.4)):
        for s in (1, 2, 3):
            r = np.random.default_rng([ord(kind[0]), s])
            wide, way = r.standard_normal((LATENT, 512)), r.standard_normal(512) * 3
            code = lambda rows, amount: (np.stack([np.tanh(0.3 * (z[rows] @ wide)) * 2 + size * way * amount[:, None] + loud * r.standard_normal((len(rows), 512)) for _ in range(2)])).astype(np.float32)
            every = np.arange(total)
            (adni / "stage445/codes").mkdir(parents=True, exist_ok=True)
            np.savez(adni / f"stage445/codes/{kind}_s{s}.npz", far=0.0, study=code(every, u), other=code(every, v)[1], one=code(who, two[0]), two=code(who, two[1]))
            x, file = code(every, u), adni / f"{E.KINDS[kind].format(s)}_step20000.npz"
            file.parent.mkdir(parents=True, exist_ok=True)
            np.savez(file, **{f"code_{a}": x[:, c] for a, c in cut.items()}, **{f"ids_{a}": ids[c] for a, c in cut.items()})
            lines.append(f"CHECK {kind} seed {s} gives its saved codes again: made up")
    (adni / "stage445/codes/checks.txt").write_text("\n".join(lines) + "\n")


def answers(adni):
    patch(adni)
    import torch
    import ways323 as M

    import all371 as X
    import code_to_code as T
    import score445 as Q
    import second445 as R

    bad = 0
    ids, z, rows, y = world(adni)
    u, held = np.random.default_rng([445, 1]).random(len(z))[rows], rows >= len(ids[0])
    st, r = Q.Studies(y[rows], X.NAMES, u, held), np.random.default_rng(3)
    d = st.d
    for name, code, want in (("a code that is M", z[rows], (0, 1)), ("a code that is M and d", np.column_stack([z[rows], d]), (0, 0)), ("pure noise", r.standard_normal((len(rows), 512)), (1, None))):
        got = Q.share(Q.study(code, st)[0][Q.WAYS[0]], st)
        ok = all(w is None or abs(g - w) <= 0.10 for g, w in zip(got, want))
        bad += not ok
        print(f"{name}: left {got[0]:.3f}, kept {got[1]:.3f} (wanted near {want[0]} and {'-' if want[1] is None else want[1]}): {'passes' if ok else 'FAILS'}", flush=True)
    got = Q.share(st.exact(), st)
    print(f"M itself, by the formulas: left {got[0]:.3f}, kept {got[1]:.3f}")
    # the reader against stage 371's own program (ways323.estimate), on its own studies
    q, k = 4, 20
    x = np.tanh(z[rows] @ r.standard_normal((LATENT, 60))) + 0.5 * r.standard_normal((len(rows), 60))
    m = (y[rows][:, :q] - y[rows][:, :q].mean(0)) / y[rows][:, :q].std(0)
    ways = M.estimate(x, y[rows][:, :q], X.NAMES[:q], held, 1, k)[2][:, 0]
    draws = [M.F.studies(m[:, j], X.NAMES[j], k) for j in range(q)]
    a, o = (Q.put(np.hstack([p[i] for p in draws])) for i in (0, 1))
    far = []
    for own, light, way in ((False, 0.1, M.GENTLE), (True, 1.0, "as now")):
        ra, ro = a.clone(), o.clone()
        for h in T.fold_list(len(x)):
            fit = np.setdiff1d(np.arange(len(x)), h)
            f = Q.Fold(Q.put(x)[fit], Q.put(x)[h])
            s = f.pick(o[fit])
            ra[h] -= f.predict(a[fit], f.pick(a[fit]) if own else s, light)
            ro[h] -= f.predict(o[fit], s, light)
        i = np.flatnonzero(held)
        mine = ((ra[i] * ro[i]).sum(0) / (ra[i] ** 2).sum(0) - 1).reshape(q, k).mean(1).cpu().numpy()
        far.append(float(np.abs(mine - ways[M.WAYS.index(way)]).max()))
    print(f"the reader against stage 371's own program: gentler {far[0]:.1e}, usual {far[1]:.1e}")
    bad += max(far) > 1e-6
    # the split is exact: the two parts add up to the slope of the whole outcome
    f = Q.Fold(Q.put(x)[:700], Q.put(x)[700:])
    s, dd = f.pick(o[:700]), Q.put(d)[:, None].expand(len(x), o.shape[1])
    gap = float((f.predict(o[:700], s, 0.1) + f.predict(dd[:700], s, 0.1) - f.predict((o + dd)[:700], s, 0.1)).abs().max())
    print(f"the adjustment is linear: the two parts miss the whole by {gap:.1e}")
    bad += gap > 1e-8
    # both programs, on a code with everything in it, a tenth of the measures
    S = lambda l, k: [(l[i], k[i]) for i in range(3)]
    for l, k, l2, k2, want in (((.3, .3, .3), (.3, .35, .4), (.3, .3, .3), (.8, .85, .9), "PASS"), ((.3, .3, .3), (.7, .75, .8), (.3, .3, .3), (.9, .9, .9), "NO ROOM"), ((.3, .3, .3), (.3, .3, .3), (.36, .36, .36), (.9, .9, .9), "IN PART"),
                               ((.3, .3, .3), (.3, .3, .3), (.3, .3, .3), (.69, .9, .9), "IN PART"), ((.3, .3, .3), (.3, .3, .3), (.3, .3, .3), (.5, .5, .6), "FAIL"), ((.3, .3, .3), (.6, .6, .6), (.3, .3, .3), (.65, .65, .7), "FAIL"),
                               ((.3, .3, .3), (.7, .6, .5), (.3, .3, .3), (.9, .9, .9), "IN PART")):
        word = Q.verdict(S(l, k), S(l2, k2))
        bad += not word.startswith(want)
    print("the verdict on seven made-up sets of numbers:", "as RULES.md says" if not bad else "see above")
    print("ANSWERS PASS" if not bad else "ANSWERS FAIL")


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "make":
        make(Path(rest[0]), int(rest[1]), int(rest[2]))
    elif what == "answers":
        answers(Path(rest[0]))
    else:
        patch(Path(rest[rest.index("--adni") + 1]) if "--adni" in rest else None) if "--adni" in rest else None
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")
