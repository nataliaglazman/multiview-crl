"""Stage 346's scorer (rules in causal/stage346/NOTES.md, approved 26 Dec 2026): the readers of stage 338's saved codes, fitted on 25 to 710 people.

  python score346.py read OUT.npz --kind R|P|R1|P1t|Pown|U --adni DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python score346.py join SCORE.json --parts DIR --adni DIR                                                            # cluster
  python score346.py rules SCORE.json [--txt TXT]                                                                      # PC

New runs: R contrastive, P autoencoder at its partner's step. Old runs: R1, P1t, the same. Described: Pown the new autoencoder at its own
stopping step, U the untrained network. Only group results are written.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import few as F
import score338 as S
import swap336 as W
import test338 as T

KINDS, SETS = ("R", "P", "R1", "P1t", "Pown", "U"), {"new runs": ("R", "P"), "old runs": ("R1", "P1t")}
EXPECTED_MEASURES = 192


def read_cmd(a):
    import adni_anchors as A
    import both304 as B
    import core281 as C
    import score315  # noqa: F401  (stage 336's loader, kept the same)
    import score313 as Z

    t0, out, new_kind = time.time(), {}, a.kind in T.KINDS
    Z.UNITS = {**Z.UNITS, "P1t": 512, **{k: 512 for k in T.KINDS}}
    codes, old_ids = Z.load(a.adni, ["R1" if new_kind else a.kind])
    names, rows, y, cov, seed = B.table("whole", old_ids, a)
    n_train = len(old_ids[0])
    n_fit, n_new = int((rows < n_train).sum()), int((rows >= n_train).sum())
    assert cov is None and (rows[:n_fit] < n_train).all() and (n_fit, n_new) == S.FIT_PEOPLE and n_fit == F.SIZES[-1], (n_fit, n_new, n_train)
    keep = np.flatnonzero(S.readable_old(a.adni, [str(x) for x in names]))
    if new_kind:
        Z.paths, Z.X.SEEDS = T.paths, T.SEEDS
        codes, ids = Z.load(a.adni, [a.kind])
        assert all(np.array_equal(p, q) for p, q in zip(ids, old_ids)), "the new runs hold other people, or another order"
    predict, idx = C.predict_k("wide"), A.boot_indices(n_new, seed=seed)
    for s, (tr, new) in codes[a.kind].items():
        got, views = F.one_run(tr[:, rows[:n_fit]], new[:, rows[n_fit:] - n_train], y[:n_fit], y[n_fit:], predict, idx, keep)
        for size, (r2, boot) in got.items():
            out[f"r2|{size}|{s}"], out[f"boot|{size}|{s}"] = r2, boot
        for (size, v), r2 in views.items():
            out[f"view|{size}|{s}|{W.VIEWS[v]}"] = r2
        print(f"{a.kind} run {s}: {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, measures=len(keep), **out)
    print(f"READ {a.kind}: {len(keep)} measures, reader fitted on up to {n_fit}, scored on {n_new}", flush=True)


def earlier(adni):
    """The scores with all 710 people already read by stages 336 (old runs) and 338 (new runs), scan type to its own reader."""
    new = json.loads((Path(adni) / "stage338/test/score.json").read_text())["levels"]
    old = json.loads((Path(adni) / "stage336/score.json").read_text())["levels"]
    return {**{k: new[k]["same"]["r2"] for k in T.KINDS if k in new}, **{k: old[f"{k} main"]["same"]["runs"] for k in ("R1", "P1t")}}


def join_cmd(a):
    runs, out, was = {}, {"repeat": {}, "levels": {}, "sets": {}}, earlier(a.adni)
    size_of = lambda x: int(x) if x.isdigit() else x
    for kind in KINDS:
        with np.load(Path(a.parts) / f"read_{kind}.npz", allow_pickle=False) as d:
            out["measures"], views = int(d["measures"]), {}
            for key in d.files:
                what, *rest = key.split("|")
                if what == "r2":
                    runs.setdefault(kind, {}).setdefault(rest[1], {})[size_of(rest[0])] = (float(d[key]), d[f"boot|{rest[0]}|{rest[1]}"])
                elif what == "view":
                    views.setdefault(rest[2], {}).setdefault(rest[0], []).append(float(d[key]))
        for s, r in runs[kind].items():
            out["repeat"][f"{kind} {s}"] = [r[F.SIZES[-1]][0], was[kind][s]]
        first = next(iter(runs[kind].values()))
        out["levels"][kind] = {str(k): {"runs": {s: r[k][0] for s, r in runs[kind].items()}, "interval": W.interval(np.median([r[k][1] for r in runs[kind].values()], 0))} for k in first}
        out["levels"][kind]["views"] = {v: {k: float(np.median(x)) for k, x in q.items()} for v, q in views.items()}
    sets = {name: F.one_set(runs[c], runs[p]) for name, (c, p) in SETS.items()}
    out["sets"], out["rules"] = sets, F.read(list(sets.values()))
    out["described"] = {f"R against {k}": F.one_set(runs["R"], runs[k]) for k in ("Pown", "U")}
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
    worst, shuffled = max(abs(x - y) for x, y in d["repeat"].values()), {k: mid(d["levels"][k]["shuffled"]["runs"]) for k in KINDS}
    ok = len(d["repeat"]) == 3 * len(KINDS) and worst <= S.TOL and d["measures"] == EXPECTED_MEASURES and max(shuffled.values()) <= F.FLOOR
    lines = [f"CHECKS: scores with all people repeat, largest miss {worst:.6f} (allowed {S.TOL}); {d['measures']} measures; shuffled labels "
             + ", ".join(f"{k} {x:.3f}" for k, x in shuffled.items()) + f" (allowed {F.FLOOR}): {'PASS' if ok else 'FAIL, nothing is read'}"]
    if ok:
        lines += ["", "RESULT: " + d["rules"]["words"], "  " + json.dumps({k: v for k, v in d["rules"].items() if k != "words"})]
        titles = {"lead": "lead at the same number of people", "saved": "contrastive with this many against the autoencoder with all", "more": "lead minus the lead with all people",
                  "share": "share of its own full score kept, difference"}
        for name, q in {**d["sets"], **d["described"]}.items():
            lines += ["", name + ("" if name in d["sets"] else " (described, no rule)")]
            for what, title in titles.items():
                lines.append(f"  {title}")
                lines += [f"    {k:>4} people: {g['point']:+.3f} [{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}], run pairs {min(g['pairs']):+.3f} to {max(g['pairs']):+.3f}" for k, g in q[what].items()]
        lines += ["", "R2, middle run [95% interval] | each run | T1, FLAIR"]
        for k in KINDS:
            for size in map(str, F.SIZES):
                c = d["levels"][k][size]
                lines.append(f"  {k:>4} {size:>4} people: {mid(c['runs']):.3f} [{c['interval'][0]:.3f}, {c['interval'][1]:.3f}] | " + ", ".join(f"{x:.3f}" for x in c["runs"].values())
                             + " | " + ", ".join(f"{d['levels'][k]['views'][v][size]:.3f}" for v in W.VIEWS))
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
