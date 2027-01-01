"""Second round of parts U2/U3: codes of the stronger autoencoder of seed 7 and of the one that draws the other scan (128 numbers), turned for the studies and plain for graphs and R2.   py26.sh export_U2c.py ROUND ITEM ..."""
import json
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path.insert(0, str(C / "stage267"))
import warm  # noqa: E402

assert Path(warm.__file__).parent.name == "stage267"
sys.path[:0] = [str(C / f"stage{k}") for k in (277, 398, 302, 296, 414, 326)]
import numpy as np  # noqa: E402
import torch  # noqa: E402

FRESH, HEAD = Path("/data/natalia/stage413_fresh"), "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a"


ROUND, WHICH = sys.argv[1], sys.argv[2:]   # pack number; items: drawn7, small7, small8, strong512:STEP, strong128:STEP


PATHS = {"s7": ("strong128 7", "path34r_128_s7.txt", "quiet398_rebuild4131e3still_nb1999_codebatch_predict0_c128_60k_s7"),
         "crossed": ("strong128 crossed 6", "path34o_128_s6.txt", "quiet398_rebuildother4131e3still_nb1999_codebatch_predict0_c128_40k_s6")}


def nets():   # items: s7:STEP, crossed:STEP
    for q in WHICH:
        kind, step = q.split(":")
        name, file, first = PATHS[kind]
        steps, start, last = [k.split() for k in (C / "stage413" / file).read_text().splitlines()], 0, "first"
        for n, (s, _, p) in enumerate(steps):
            if p != last:
                start, last = int(steps[n - 1][0]), p
            if int(s) == int(step):
                yield name, "_quiet398", f"{HEAD}_{first}" if p == "first" else p, int(step) - start, int(step)
                break
        else:
            raise SystemExit("no such good step")


def main():
    import bundle277
    import study_U2 as U

    device, turn, plain, wide, whole = warm.pick_device(), {}, {}, {}, {}
    for n, kind, run, local, step in nets():
        if not (D / "runs" / run).exists():
            raise SystemExit(f"{n} is not trained")
        _, model, pool, _, _ = bundle277.load(D / "runs" / run, device)
        state = torch.load(D / "runs" / run / f"model_{local:05d}.pt", map_location="cpu")
        if state["step"] != local:
            raise SystemExit("A CHECK FAILS: another step")
        model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
        made = lambda root, split, many: np.stack(warm.features(model, warm.Bank(str(root), split, "t1_04", many), device, pool=pool)["code"]).astype(np.float32)
        a, b = made(D / f"bank_causal_nofield_fixedpos_s302a{kind}", "train", 2000), made(FRESH / ("new" if kind else "old"), "test", 1000)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit("A CHECK FAILS: not finite")
        whole |= {f"{n}|train": a, f"{n}|new": b}
        for v, t in enumerate(U.SCANS):
            plain[f"{n}|{t}"] = b[v]
            turn[f"{n}|{t}"], wide[f"{n}|{t}"] = U.turned(a[v], b[v])
        print(n, "step", step, flush=True)
    sys.path[:0] = [str(C / f"stage{k}") for k in (413, 326, 302, 296, 278)]
    import wide413
    with np.load(S / "U2_pack1.npz") as d:
        rest = {k: d[k] for k in ("z", "own", "adj", "names")}
    r2 = {k: wide413.read((x, rest["own"][:, [3]]))[0] for k, x in plain.items()}
    print({k: round(v, 3) for k, v in r2.items()})
    np.savez_compressed(S / f"U2_pack{ROUND}.npz", **rest, r2=json.dumps(r2), wide=json.dumps(wide), **turn)
    np.savez_compressed(S / f"U2_pack{ROUND}_plain.npz", **rest, r2=json.dumps(r2), wide=json.dumps(wide), **plain)
    np.savez(S / f"U2_train{ROUND}.npz", **whole)
    print("PACK DONE", flush=True)


if __name__ == "__main__":
    main()
