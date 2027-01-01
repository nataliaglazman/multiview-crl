"""27 Dec 2026: the parcel model (F16: 16 regions x 32 units, 1 mm contrastive, three seeds) read with its T1 and FLAIR codes AVERAGED, with stage 313's own functions: score313.averaged and both304.table and read.
Saved codes only; nothing is trained. Group results only.
  python averaged371.py read KIND HOW OUT.npz --adni DIR ...    KIND R1 or F16; HOW average or both
  python averaged371.py check PARTS --adni DIR                  R1 averaged gives back stage 313's saved numbers; F16 side by side gives back Part A's
"""
import argparse, sys
from pathlib import Path
import numpy as np

ONE = "stage290/exports/adni_n4_192_codebatch_predict0_c512_20k_j3_aeenc5_scanonly_s{}_step{}.npz"
FILES = {"R1": {42: ONE.format(42, "16k"), 1: ONE.format(1, "10k"), 2: ONE.format(2, "12k")}, "F16": {s: f"stage330/joined/F16_s{s}.npz" for s in (42, 1, 2)}}
UNITS, PEOPLE, TABLE = 512, (1121, 431), (982, 272, 253)


def read(a):
    import adni_anchors as A
    import both304 as B
    import score313 as S

    reps, ids = A.representations({f"{a.kind}_s{s}": str(Path(a.adni) / f) for s, f in FILES[a.kind].items()}, {}, [], None)
    assert (len(ids[0]), len(ids[1])) == PEOPLE and all(r[1] == UNITS for r in reps.values()), "other people, or another width"
    names, rows, y, cov, seed = B.table("whole", ids, a)
    if a.how == "average":
        reps = {k: S.averaged(r) for k, r in reps.items()}
    r2, boot, held = B.read(reps, rows, len(ids[0]), y, cov, seed, "T1" if a.how == "average" else a.how, list(reps))
    assert (len(rows), held, len(names)) == TABLE and np.isfinite(r2).all() and np.isfinite(boot).all(), "another table"
    np.savez(a.out, kind=a.kind, how=a.how, names=np.array(names, dtype=str), r2=r2, boot=boot, held=held, n=len(rows))
    print(f"READ {a.kind} {a.how}: {len(names)} measures, {len(rows)} people, {held} held out", flush=True)


def check(a):
    P, A, ok = Path(a.parts), Path(a.adni), True
    x, z = np.load(P / "read_R1_average.npz"), np.load(A / "stage313/score/parts/read_R1_average.npz")
    f = np.load(P / "read_F16_both.npz")
    names, got = f["names"].tolist(), {}
    assert x["names"].tolist() == z["names"].tolist() == names, "the measures are in another order"
    for i in range(18):
        with np.load(A / f"stage371/parts/bias_F16_side_{i}.npz") as d:
            assert [str(k).split("_")[-1] for k in d["labels"]] == ["0", "1", "2"] and int(d["held"]) == int(f["held"])
            got.update({n: 1 - d["unread"][:, :, j] for j, n in enumerate(d["names"].astype(str))})
    side = np.stack([got[n] for n in names], -1)  # (runs, 1 + 1000 resamples, measures)
    for what, p, q, line in (("R1 averaged against stage 313, r2", x["r2"], z["r2"], 1e-6), ("R1 averaged against stage 313, resamples", x["boot"], z["boot"], 1e-5),
                             ("F16 side by side against Part A, r2", f["r2"], side[:, 0], 1e-6), ("F16 side by side against Part A, resamples", f["boot"], side[:, 1:], 1e-5)):
        far = float(np.abs(np.asarray(p, float) - np.asarray(q, float)).max()) if p.shape == q.shape else float("inf")
        ok &= far <= line
        print(f"CHECK {what}: largest difference {far:.1e} (allowed {line:.0e}), means {p.mean():.6f} and {q.mean():.6f}: {'passes' if far <= line else 'FAILS'}", flush=True)
    sys.exit(0 if ok else 1)


p = argparse.ArgumentParser()
s = p.add_subparsers(dest="cmd", required=True)
r, c = s.add_parser("read"), s.add_parser("check")
r.add_argument("kind", choices=FILES); r.add_argument("how", choices=("average", "both")); r.add_argument("out"); c.add_argument("parts")
for q in (r, c):
    for flag in "--adni --bank2 --anchors --freesurfer --manifest --demographics --apoe --plasma --mmse --tables146 --tables173 --ashs".split():
        q.add_argument(flag)
if __name__ == "__main__":
    a = p.parse_args()
    {"read": read, "check": check}[a.cmd](a)
