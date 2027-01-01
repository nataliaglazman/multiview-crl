"""Stage 338's test: the six new runs (rules in causal/stage338/NOTES.md, approved 25 Dec 2026; this file written while they trained, before
any of their scores). pairs.py and the reading of the result are unchanged from the practice run and the old runs.

  python test338.py read OUT.npz --kind R|P|Pown|U --adni DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python test338.py join SCORE.json --parts DIR --adni DIR                                                    # cluster
  python test338.py rules SCORE.json [--txt TXT]                                                              # PC

R contrastive; P autoencoder at its partner's step (the test); Pown at its own stopping step; U the untrained network. Only group results.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import pairs as P
import score338 as S
import swap336 as W

SEEDS = (3, 4, 5)
KINDS = ("R", "P", "Pown", "U")
OLD = {"R": "R1", "P": "P1t", "Pown": "P1"}  # the old runs whose no-mapping scores must repeat
NAME = "adni_n4_192_codebatch_predict0_c512_20k_j3_{}_scanonly_s{}"
FOLDS_NEW = (0, 50, 100, "all")  # pairs, when everything is fitted only on new people


def paths(adni):
    a = Path(adni) / "stage338"
    step = {t: {s: int((a / f"stops/{t}_s{s}.txt").read_text()) for s in SEEDS} for t in ("R", "P")}
    f = lambda net, s, k: (a / f"exports/{NAME.format(net, s)}_step{k}.npz", k)
    return {"R": {s: f("aeenc5", s, step["R"][s]) for s in SEEDS}, "P": {s: f("aerecon5", s, step["R"][s]) for s in SEEDS},
            "Pown": {s: f("aerecon5", s, step["P"][s]) for s in SEEDS}, "U": {s: (a / f"exports/{NAME.format('aeenc5', s)}_untrained.npz", 0) for s in SEEDS}}


def carried(train, new, readable, y, predict, v, plan):
    """Predictions of the reader of scan type v from its own codes ("same") and from the other's, for each set of pairs in plan."""
    d, rows = P.Direction(train[1 - v], train[v], readable, y), [new[v]]
    rows += [d.carry(new[1 - v], d.learn(p)[1]) for _, p in plan]
    fit, stack = W.scaled(train[v][readable], np.concatenate(rows))
    return dict(zip(["same", *(k for k, _ in plan)], np.split(predict(fit, stack, y)["kernel"], len(rows))))


def mean_r2(y, p, keep):
    return float((1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0))[keep].mean())


def extras(train, new, fit, y, y_new, predict, keep, folds):
    """Described: each direction alone, and everything fitted only on new people (five folds, one draw of pairs)."""
    out, n = {}, train.shape[1]
    for v, view in enumerate(W.VIEWS):
        for way, p in carried(train, new, fit, y, predict, v, [("0", np.arange(0)), ("all", np.arange(n))]).items():
            out[f"reader {view}|{way}"] = mean_r2(y_new, p, keep)
        whole = {}
        for held in folds:
            rest = np.setdiff1d(np.arange(len(y_new)), held)
            plan = [(str(k), np.arange(len(rest)) if k == "all" else np.random.default_rng([P.DRAW_SEED, k]).permutation(len(rest))[:k]) for k in FOLDS_NEW]
            for way, p in carried(new[:, rest], new[:, held], np.arange(len(rest)), y_new[rest], predict, v, plan).items():
                whole.setdefault(way, np.zeros(y_new.shape))[held] = p
        for way, p in whole.items():
            out[f"only new people, reader {view}|{way}"] = mean_r2(y_new, p, keep)
    return out


def read_cmd(a):
    import adni_anchors as A
    import both304 as B
    import code_to_code as T
    import core281 as C
    import score315  # noqa: F401
    import score313 as Z

    t0, out = time.time(), {}
    Z.UNITS = {**Z.UNITS, "P1t": 512, **{k: 512 for k in KINDS}}
    first, old_ids = Z.load(a.adni, [OLD.get(a.kind, "R1")])
    names, rows, y, cov, seed = B.table("whole", old_ids, a)
    n_train = len(old_ids[0])
    n_fit, n_new = int((rows < n_train).sum()), int((rows >= n_train).sum())
    assert cov is None and (rows[:n_fit] < n_train).all() and (n_fit, n_new) == S.FIT_PEOPLE and P.SIZES[-1] == n_train, (n_fit, n_new, n_train)
    keep = np.flatnonzero(S.readable_old(a.adni, [str(x) for x in names]))
    fit, new_rows, y_fit, y_new = rows[:n_fit], rows[n_fit:] - n_train, y[:n_fit], y[n_fit:]
    predict, idx = C.predict_k("wide"), A.boot_indices(n_new, seed=seed)
    if a.kind in OLD:
        for s, (tr, new) in first[OLD[a.kind]].items():
            old = W.scores(W.one_run(tr[:, fit], new[:, new_rows], y_fit, predict, extras=True), y_new, idx)["nomap"]
            out[f"repeat|{s}"] = W.means(*old, keep)[0]
    Z.paths, Z.X.SEEDS = paths, SEEDS
    codes, ids = Z.load(a.adni, [a.kind])
    assert all(np.array_equal(p, q) for p, q in zip(ids, old_ids)), "the new runs hold other people, or another order"
    for s, (tr, new) in codes[a.kind].items():
        new = new[:, new_rows]
        got, chosen = P.one_run(tr, new, fit, y_fit, y_new, predict, idx, keep)
        for way, (r2, boot) in got.items():
            out[f"r2|{way}|{s}"], out[f"boot|{way}|{s}"] = r2, boot
        out[f"chosen|{s}"] = json.dumps(chosen)
        out[f"extra|{s}"] = json.dumps(extras(tr, new, fit, y_fit, y_new, predict, keep, T.fold_list(n_new)))
        print(f"{a.kind} run {s}: {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, measures=len(keep), steps=np.array([paths(a.adni)[a.kind][s][1] for s in SEEDS]), **out)
    print(f"READ {a.kind}: {len(keep)} measures, mapping from {n_train} people, reader fitted on {n_fit}, scored on {n_new}", flush=True)


def join_cmd(a):
    old = json.loads((Path(a.adni) / "stage336/score.json").read_text())["levels"]
    runs, out = {}, {"repeat": {}, "steps": {}, "levels": {}, "chosen": {}, "extra": {}, "rules": {}}
    for kind in KINDS:
        f = Path(a.parts) / f"read_{kind}.npz"
        if kind == "U" and not f.exists():
            print("NO UNTRAINED PART: that described line is missing", flush=True)
            continue
        with np.load(f, allow_pickle=False) as d:
            out["measures"], out["steps"][kind] = int(d["measures"]), [int(x) for x in d["steps"]]
            for key in d.files:
                what, *rest = key.split("|")
                if what == "r2":
                    way = int(rest[0]) if rest[0].isdigit() else rest[0]
                    runs.setdefault(kind, {}).setdefault(rest[1], {})[way] = (float(d[key]), d[f"boot|{rest[0]}|{rest[1]}"])
                elif what == "repeat":
                    out["repeat"][f"{OLD[kind]} {rest[0]}"] = [float(d[key]), old[f"{OLD[kind]} main"]["nomap"]["runs"][rest[0]]]
                elif what == "extra":
                    out["extra"].setdefault(kind, {})[rest[0]] = json.loads(str(d[key]))
                elif what == "chosen":
                    for size, how in json.loads(str(d[key])).items():
                        count = out["chosen"].setdefault(kind, {}).setdefault(size, {})
                        for h in how:
                            count[h] = count.get(h, 0) + 1
        out["levels"][kind] = {str(way): {"r2": {s: r[way][0] for s, r in runs[kind].items()}, "share": {s: r[way][0] / r["same"][0] for s, r in runs[kind].items()},
                                          "share_interval": W.interval(np.median([r[way][1] / r["same"][1] for r in runs[kind].values()], 0))} for way in next(iter(runs[kind].values()))}
    for other in ("P", "Pown"):
        r = P.read(runs["R"], runs[other])
        out["rules"][other] = {"gaps": {str(k): v for k, v in r["gaps"].items()}, "counts": {str(k): bool(v) for k, v in r["counts"].items()}, "caught up at": r["caught up at"], "words": r["words"]}
    text = json.dumps(out, indent=1)
    if S.ID_PATTERN.search(text):
        raise SystemExit("REFUSED: the result holds a subject ID")
    tmp = Path(str(a.out) + ".part")
    tmp.write_text(text)
    tmp.replace(a.out)
    print("JOINED; largest miss of the repeat check", max(abs(x - y) for x, y in out["repeat"].values()), flush=True)


def rules(a):
    d = json.loads(Path(a.out).read_text())
    mid = lambda q: float(np.median(list(q.values())))
    worst, last = max(abs(x - y) for x, y in d["repeat"].values()), str(P.SIZES[-1])
    shuffled, full = ({k: mid(d["levels"][k][w]["share"]) for k in ("R", "P")} for w in ("shuffled", last))
    ok = len(d["repeat"]) == 9 and worst <= S.TOL and d["measures"] == 192 and all(shuffled[k] < full[k] - .1 for k in shuffled)
    lines = [f"CHECKS: stage 336's no-mapping scores repeat, largest miss {worst:.6f} (allowed {S.TOL}); {d['measures']} measures; share kept with shuffled pairs "
             + ", ".join(f"{k} {shuffled[k]:.2f}" for k in shuffled) + f": {'PASS' if ok else 'FAIL, nothing is read'}"]
    if ok:
        gap = lambda r, size: (lambda g: f"    {size:5d} pairs: share gap {g['point']:+.3f} [{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}], run pairs {min(g['pairs']):+.3f} to {max(g['pairs']):+.3f}, counts: {r['counts'][str(size)]}")(r["gaps"][str(size)])
        r = d["rules"]["P"]
        lines += ["", f"RESULT (six new runs): caught up at {r['caught up at']} pairs -> {r['words']}",
                  "  first condition, contrastive's share with no pairs in each run (at least .90): " + ", ".join(f"{x:.3f}" for x in d["levels"]["R"]["0"]["share"].values())]
        lines += [gap(r, size) for size in P.SIZES]
        lines += ["", f"DESCRIBED, no rule. Stopping steps: {d['steps']}", "Share of the same-scan score kept (middle run) [95% interval] | R2 | each run's share"]
        for k in d["levels"]:
            q = d["levels"][k]
            lines.append(f"  {k}: same scan type R2 {mid(q['same']['r2']):.3f} (runs {', '.join(f'{x:.3f}' for x in q['same']['r2'].values())}); shuffled pairs {mid(q['shuffled']['share']):.2f}")
            for size in P.SIZES:
                c = q[str(size)]
                lines.append(f"    {size:5d} pairs: {mid(c['share']):6.3f} [{c['share_interval'][0]:.3f}, {c['share_interval'][1]:.3f}] | {mid(c['r2']):.3f} | " + ", ".join(f"{x:.3f}" for x in c["share"].values()))
            lines += [f"    {w}: R2 {np.median([e[w] for e in d['extra'][k].values()]):.3f}" for w in next(iter(d["extra"][k].values()))]
        r = d["rules"]["Pown"]
        lines += [f"Against the autoencoder at its own stopping step: caught up at {r['caught up at']} -> {r['words']}", *(gap(r, size) for size in P.SIZES)]
    text = "\n".join(lines) + "\n"
    if a.txt:
        Path(a.txt).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("read", "join", "rules"))
    p.add_argument("out")
    p.add_argument("--kind", choices=KINDS)
    for flag in ("--adni", "--bank", "--anchors", "--freesurfer", "--manifest", "--parts", "--txt"):
        p.add_argument(flag)
    a = p.parse_args()
    {"read": read_cmd, "join": join_cmd, "rules": rules}[a.cmd](a)


if __name__ == "__main__":
    main()
