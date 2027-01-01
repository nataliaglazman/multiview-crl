"""Part U4 (RULES_U4.md): both scans' codes side by side.   py26.sh both_U4.py pack OUT.npz NAME ... | result      Codes come from the plain packs and the training people's codes."""
import json
import sys

import numpy as np
import study_U2 as U

S = U.S


def sides():
    """{name: ((training T1, FLAIR), (new T1, FLAIR))}; the training people's codes are only used for each scan's size and the main directions"""
    out = {n: ((a[0], a[1]), (b[0], b[1])) for n, (a, b) in U.networks().items()}
    two = U.lines()
    out |= {n: tuple(tuple(two[n, t][i] for t in U.SCANS) for i in (0, 1)) for n in dict.fromkeys(k[0] for k in two)}
    for f in sorted(S.glob("U2_train*.npz")):
        with np.load(f) as h:
            out |= {k[:-6]: (tuple(h[k]), tuple(h[k[:-6] + "|new"])) for k in h.files if k.endswith("|train")}
    return out


def pack(out, *names):
    sys.path[:0] = [str(U.C / f"stage{k}") for k in (413, 326, 302, 296, 278)]
    import read326
    import wide413

    got, codes, r2, wide = sides(), {}, {}, {}
    with np.load(S / "U2_pack1.npz") as d:
        rest = {k: d[k] for k in ("z", "own", "adj", "names")}
    for n in names or got:
        size = [np.sqrt((np.asarray(q, float).std(0) ** 2).mean()) for q in got[n][0]]
        a, b = (np.concatenate([np.asarray(q, float) / s for q, s in zip(pair, size)], 1) for pair in got[n])
        codes[f"{n}|both"], wide[f"{n}|both"] = U.turned(a, b)
        x = [wide413.guarded(q) for q in got[n][1]]
        r2[f"{n}|both"] = float(read326.read(np.concatenate(x, 1), rest["own"][:, [3]], [q.shape[1] for q in x])[0])
        print(n, round(r2[f"{n}|both"], 3), flush=True)
    np.savez_compressed(out, **rest, r2=json.dumps(r2), wide=json.dumps(wide), **codes)
    print("PACKED", flush=True)


def result():
    import result_U2 as R

    keys = [k for k in R.A if k.endswith("|both")]
    lines = ["both scans side by side: code | R2 of the spot | usual: total [95%], missed spot | gentler: total [95%], missed spot"]
    lines += [f"{k[:-5]} | {R.R2[k]:.2f} | " + " | ".join(f"{R.show(R.f3(R.A[k][:, i]))}, {(R.A[k][:, i] - R.A[k][:, i + 1]).mean():+.3f}" for i in (0, 2)) for k in keys]
    lines.append("contrastive minus the other (below 0 = contrastive has less bias), usual; gentler")
    for own, wide in (("alike", 512), ("contrastive128", 128)):
        small = lambda k: "128" in k
        for k in keys:
            if k.startswith(("auto", "strong", "loudest", "match")) and small(k) == (wide == 128):
                lines += [f"  {own} {s} minus {k[:-5]}: " + "; ".join(R.show(R.f3(R.A[f"{own} {s}|both"][:, i] - R.A[k][:, i])) for i in (0, 2)) for s in R.SEEDS]
    (S / "U4_result.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"pack": pack, "result": result}[sys.argv[1]](*sys.argv[2:])
