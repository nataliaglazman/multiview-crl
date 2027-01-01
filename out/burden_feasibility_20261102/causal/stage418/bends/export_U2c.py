"""Second round of parts U2/U3: codes of the stronger autoencoders (last good step) and of copies 7 and 8, turned for the studies and plain for graphs and R2.   py26.sh export_U2c.py ROUND ITEM ..."""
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


def nets():
    for q in WHICH:
        if q.startswith("strong"):
            w, step = (int(k) for k in q[6:].split(":"))
            steps = [k.split() for k in (C / f"stage413/path34r_{w}.txt").read_text().splitlines()]
            piece = next(k[2] for k in steps if int(k[0]) == step)
            before = [int(k[0]) for k, after in zip(steps, steps[1:]) if after[2] == piece and k[2] != piece]
            run = f"{HEAD}_quiet398_rebuild4131e3still_nb1999_codebatch_predict0_c{w}_60k_s6" if piece == "first" else piece
            yield f"strong{'' if w == 512 else 128} 6", "_quiet398", run, step - (before[0] if before else 0), step
        else:
            kind, s = q[:-1], q[-1]
            yield (f"auto drawn {s}", "", f"{HEAD}_rebuild413_nb31_codebatch_predict0_c512_20k_s{s}", 20000, 20000) if kind == "drawn" else (f"auto128 alike {s}", "_quiet398", f"{HEAD}_quiet398_rebuild413_nb31_codebatch_predict0_c128_20k_s{s}", 20000, 20000)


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
