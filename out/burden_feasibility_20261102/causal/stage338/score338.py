"""Stage 338's scorer (rules in causal/stage338/NOTES.md, approved 25 Dec 2026): the autoencoder's reader after the scan swap, with a mapping
learned from few or many scan pairs. Here on the old runs (stage 336's), whose result has been seen: described, not a test.

  python score338.py read OUT.npz --kind R1|P1t|P1 --adni DIR --anchors CSV --freesurfer CSV --manifest CSV   # cluster
  python score338.py join SCORE.json --parts DIR --adni DIR                                                  # cluster
  python score338.py show SCORE.json [--txt TXT]                                                             # PC

Only group results are written: no subject ID, no per-person value.
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np

import pairs as P
import swap336 as W

KINDS, TOL = ("R1", "P1t", "P1"), .002
ID_PATTERN = re.compile(r"[0-9]{3}_S_[0-9]{3,5}")
FIT_PEOPLE = (710, 272)


def readable_old(adni, names):
    ref = json.loads((Path(adni) / "stage281/score.json").read_text())["freesurfer"]["whole"]["features"]
    ok = {f["name"]: f["image_readable_old"] for f in ref}
    return np.array([bool(ok[x]) for x in names])


def read_cmd(a):
    import adni_anchors as A
    import both304 as B
    import core281 as C
    import score315  # noqa: F401  (stage 336's loader, kept the same)
    import score313 as Z

    Z.UNITS = {**Z.UNITS, "P1t": 512}
    t0 = time.time()
    codes, ids = Z.load(a.adni, [a.kind])
    names, rows, y, cov, seed = B.table("whole", ids, a)
    n_train = len(ids[0])
    held = rows >= n_train
    n_fit, n_new = int((~held).sum()), int(held.sum())
    assert cov is None and not held[:n_fit].any() and (n_fit, n_new) == FIT_PEOPLE and P.SIZES[-1] == n_train, (n_fit, n_new, n_train)
    keep = np.flatnonzero(readable_old(a.adni, [str(x) for x in names]))
    fit, y_new = rows[:n_fit], y[n_fit:]
    predict, idx, out = C.predict_k("wide"), A.boot_indices(n_new, seed=seed), {}
    for s, (tr, new) in codes[a.kind].items():
        new = new[:, rows[n_fit:] - n_train]
        got, chosen = P.one_run(tr, new, fit, y[:n_fit], y_new, predict, idx, keep)
        for way, (r2, boot) in got.items():
            out[f"r2|{way}|{s}"], out[f"boot|{way}|{s}"] = r2, boot
        out[f"chosen|{s}"] = json.dumps(chosen)
        old = W.scores(W.one_run(tr[:, fit], new, y[:n_fit], predict, extras=True), y_new, idx)["nomap"]
        out[f"repeat|{s}"] = W.means(*old, keep)[0]
        print(f"{a.kind} run {s}: {time.time() - t0:.0f} s", flush=True)
    np.savez(a.out, measures=len(keep), **out)
    print(f"READ {a.kind}: {len(keep)} measures, mapping from {n_train} people, reader fitted on {n_fit}, scored on {n_new}", flush=True)


def join_cmd(a):
    old = json.loads((Path(a.adni) / "stage336/score.json").read_text())["levels"]
    runs, out = {}, {"repeat": {}, "levels": {}, "chosen": {}, "rules": {}}
    for kind in KINDS:
        with np.load(Path(a.parts) / f"read_{kind}.npz", allow_pickle=False) as d:
            out["measures"] = int(d["measures"])
            for key in d.files:
                if key.startswith("r2|"):
                    _, way, s = key.split("|")
                    way = int(way) if way.isdigit() else way
                    runs.setdefault(kind, {}).setdefault(s, {})[way] = (float(d[key]), d["boot" + key[2:]])
                elif key.startswith("repeat|"):
                    s = key.split("|")[1]
                    out["repeat"][f"{kind} {s}"] = [float(d[key]), old[f"{kind} main"]["nomap"]["runs"][s]]
                elif key.startswith("chosen|"):
                    for size, how in json.loads(str(d[key])).items():
                        count = out["chosen"].setdefault(kind, {}).setdefault(size, {})
                        for h in how:
                            count[h] = count.get(h, 0) + 1
        out["levels"][kind] = {str(way): {"r2": {s: r[way][0] for s, r in runs[kind].items()}, "share": {s: r[way][0] / r["same"][0] for s, r in runs[kind].items()},
                                          "share_interval": W.interval(np.median([r[way][1] / r["same"][1] for r in runs[kind].values()], 0))} for way in runs[kind]["42"]}
    for other in KINDS[1:]:
        r = P.read(runs["R1"], runs[other])
        out["rules"][other] = {"gaps": {str(k): v for k, v in r["gaps"].items()}, "counts": {str(k): bool(v) for k, v in r["counts"].items()}, "caught up at": r["caught up at"], "words": r["words"]}
    text = json.dumps(out, indent=1)
    if ID_PATTERN.search(text):
        raise SystemExit("REFUSED: the result holds a subject ID")
    tmp = Path(str(a.out) + ".part")
    tmp.write_text(text)
    tmp.replace(a.out)
    print("JOINED; largest miss of the repeat check", max(abs(x - y) for x, y in out["repeat"].values()), flush=True)


def show(a):
    d = json.loads(Path(a.out).read_text())
    mid = lambda q: float(np.median(list(q.values())))
    worst = max(abs(x - y) for x, y in d["repeat"].values())
    shuffled = {k: mid(d["levels"][k]["shuffled"]["share"]) for k in KINDS}
    full = {k: mid(d["levels"][k][str(P.SIZES[-1])]["share"]) for k in KINDS}
    ok = worst <= TOL and d["measures"] == 192 and all(shuffled[k] < full[k] - .1 for k in KINDS)
    lines = [f"CHECKS: stage 336's no-mapping scores repeat, largest miss {worst:.6f} (allowed {TOL}); {d['measures']} measures; share kept with shuffled pairs "
             + ", ".join(f"{k} {shuffled[k]:.2f}" for k in KINDS) + f": {'PASS' if ok else 'FAIL, nothing is read'}"]
    if ok:
        lines += ["OLD RUNS, ALREADY SEEN: described, not a test.", "Share of the same-scan score kept (middle run) [95% interval] | R2"]
        for k in KINDS:
            q = d["levels"][k]
            lines.append(f"  {k}: same scan type R2 {mid(q['same']['r2']):.3f}")
            for size in P.SIZES:
                c = q[str(size)]
                lines.append(f"    {size:5d} pairs: {mid(c['share']):6.3f} [{c['share_interval'][0]:.3f}, {c['share_interval'][1]:.3f}] | {mid(c['r2']):.3f} | runs "
                             + ", ".join(f"{x:.3f}" for x in c["share"].values()) + f" | {d['chosen'][k][str(size)]}")
        for other in KINDS[1:]:
            r = d["rules"][other]
            lines += [f"R1 with no pairs against {other}: caught up at {r['caught up at']} -> {r['words']}"]
            lines += [f"    {size:5d} pairs: share gap {g['point']:+.3f} [{g['interval'][0]:+.3f}, {g['interval'][1]:+.3f}], run pairs {min(g['pairs']):+.3f} to {max(g['pairs']):+.3f}, counts: {r['counts'][str(size)]}"
                      for size in P.SIZES for g in [r["gaps"][str(size)]]]
    text = "\n".join(lines) + "\n"
    if a.txt:
        Path(a.txt).write_text(text)
    print(text, end="")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=("read", "join", "show"))
    p.add_argument("out")
    p.add_argument("--kind", choices=KINDS)
    for flag in ("--adni", "--bank", "--anchors", "--freesurfer", "--manifest", "--parts", "--txt"):
        p.add_argument(flag)
    a = p.parse_args()
    {"read": read_cmd, "join": join_cmd, "show": show}[a.cmd](a)


if __name__ == "__main__":
    main()
