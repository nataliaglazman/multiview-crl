"""Part T (RULES_T.md). Simulated people.   bash m26/py26.sh bends/inbatch_T.py      Uses moved/sim_moved.py's moves and readers (four draws of the training's moves) on the turned-up scans."""
import json
import sys
from pathlib import Path

import numpy as np

S = Path(__file__).resolve().parent
C, D = S.parents[1], S.parents[2]
sys.path[:0] = [str(C / "stage418/moved"), str(C / "stage418/law"), str(C / "stage418/price")]
import sim_moved as V  # noqa: E402  (puts stage 267's warm.py in first)

M, warm, torch = V.M, V.warm, V.torch
RUN = "ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_s302a_quiet398_{}_codebatch_predict0_c512_20k_s{}"
SIDES = {"look-alikes": ("alike413_nb31", "alikeA_512_{}_course.npz"), "random": ("nb1999", "new_512_{}_course.npz")}
SEEDS, STEPS = (6, 7, 8), (2000, 20000)
SAID = {2000: dict(brain=.74, lr=.80, ventricle=.68, temporal=.66, sulcal=.68, burden=.67, thickness=.59, spot=.60), 20000: dict(brain=.89, lr=.88, ventricle=.80, temporal=.67, sulcal=.70, burden=.65, thickness=.53, spot=.54)}


def inside(x, y, rows):
    """Correlation of x and y over all batches, each batch's average taken out."""
    a, b = (z[rows] - z[rows].mean(1, keepdims=True) for z in (x, y))
    return (a * b).sum((0, 1)) / np.sqrt((a**2).sum((0, 1)) * (b**2).sum((0, 1)))


def main():
    import bundle277
    import causal_bundle
    import wide413
    from data.cluster_batches import nearest_neighbours

    truth, (names, test) = D / "bank_causal_nofield_fixedpos_s302a", wide413.truth()
    bank, own = str(truth) + "_quiet398", {}
    for s in ("train", "test"):
        z = np.load(truth / f"{s}_zc.npy").astype(np.float64)
        own[s] = np.insert(np.asarray(causal_bundle.own_noise(z, str(truth), [0, 1, 2, 5, 6, 7, 8]), float), 3, z[:, 3], 1)
    if np.abs(own["test"] - test).max() > 1e-4:
        raise SystemExit("A CHECK FAILS: other own parts")
    f, i, js = own["test"], names.index("spot"), {}
    said, _ = V.readings(bank, own)
    draws = range(V.DRAWS)
    everybody = np.mean([[np.corrcoef(said[d][0][:, j], said[d][1][:, j])[0, 1] for j in range(8)] for d in draws], 0)
    g = np.random.default_rng(418)
    random, first = np.stack([g.choice(1000, 32, False) for _ in range(300)]), g.choice(1000, 300, False)
    show = lambda x, n=2: " ".join(f"{a} {b:.{n}f}" for a, b in zip(names, x))
    lines = [f"agreement of the T1 and the FLAIR reading, moved scans, everybody: {show(everybody)}"]
    chance = np.mean([inside(*said[d], random) for d in draws], 0)
    lines.append(f"inside batches of 32 random people: {show(chance)}")
    js |= {"everybody": everybody.tolist(), "random batches": chance.tolist()}
    train, new = V.Moved(bank, "train", 100), {d: V.Moved(bank, "test", d) for d in draws}
    price, near = {}, {}
    for side, (tag, saved) in SIDES.items():
        for s in SEEDS:
            run = D / "runs" / RUN.format(tag, s)
            _, model, pool, _, _ = bundle277.load(run, V.CARD)
            for step in STEPS:
                state = torch.load(run / f"model_{step:05d}.pt", map_location="cpu")
                model.load_state_dict(state["model"]), pool.load_state_dict(state["pool"])
                code = lambda x: np.stack(warm.features(model, x, V.CARD, pool=pool)["code"]).astype(np.float32)
                with np.load(C / "stage413/codes" / saved.format(s)) as h:
                    still, home = h[f"test_{step}"], h[f"train_{step}"]
                mine = code(V.Moved(bank, "test", None))
                gap = float((np.abs(mine - still) / still.std(1, keepdims=True).clip(1e-9)).max())
                if not gap < 1e-2:
                    raise SystemExit(f"A CHECK FAILS: {side} {s} {step} gives its saved codes only within {gap}")
                rows = np.c_[np.arange(1000), nearest_neighbours(np.concatenate(list(still), 1), 31)][first]
                near[side, s, step] = np.mean([inside(*said[d], rows) for d in draws], 0)
                share = np.mean([f[rows].var(1, ddof=1).mean(0) / f.var(0, ddof=1)], 0)
                a, both = code(train), []
                for d in draws:
                    b = code(new[d])
                    c = [M.standard(a[v], b[v]) for v in range(2)]
                    both.append([M.priced(*c, *said[d], f, alike)[0][i, 0] for alike in (False, True)])
                price[side, s, step] = 1000 * np.mean(both, 0)
                told = everybody * share / (everybody * share + 1 - everybody)
                js[f"{side} {s} {step}"] = {"inside look-alike batches": near[side, s, step].tolist(), "share of spread": share.tolist(), "what the formula says": told.tolist(), "price x 1000 in random, look-alike batches": price[side, s, step].tolist()}
                lines += [f"{side}, seed {s}, step {step}: inside batches of its own look-alikes: {show(near[side, s, step])}", f"    formula from this spread: {show(told)}", f"    price of the spot x 1000: random batches {price[side, s, step][0]:.2f}, look-alike batches {price[side, s, step][1]:.2f}"]
                print("\n".join(lines[-3:]), flush=True)
    b = names.index("brain")
    fall = {s: chance - near["look-alikes", s, 2000] for s in SEEDS}
    t1 = [fall[s][b] >= .12 and fall[s][i] <= .05 for s in SEEDS]
    width = {q: [float(np.ptp(near["look-alikes", s, q])) for s in SEEDS] for q in STEPS}
    t2 = {q: [w <= 2 / 3 * np.ptp(chance) for w in width[q]] for q in STEPS}
    times = {s: {"own kind of batch": float(price["look-alikes", s, 20000][1] / price["random", s, 20000][0]), "random batches for both": float(price["look-alikes", s, 20000][0] / price["random", s, 20000][0])} for s in SEEDS}
    t3 = [times[s]["own kind of batch"] >= 1.5 for s in (7, 8)]
    lines += [f"(t1) {'HOLDS' if all(t1) else 'FAILS'}: step 2,000, brain size falls by {[round(float(fall[s][b]), 3) for s in SEEDS]} (.12 needed), the spot by {[round(float(fall[s][i]), 3) for s in SEEDS]} (.05 allowed)",
              *(f"(t2) step {q}: {'HOLDS' if all(t2[q]) else 'FAILS'}: best minus weakest {np.round(width[q], 3).tolist()} inside look-alikes, {np.ptp(chance):.3f} in random batches" for q in STEPS),
              f"(t3) {'HOLDS' if all(t3) else 'FAILS'}: price of the spot, look-alike network against its random partner, step 20,000: {json.dumps(times)}"]
    for q in STEPS:
        lines.append(f"predicted at step {q}: " + " ".join(f"{n} {SAID[q][n]:.2f}" for n in names) + f" | found, mean of three: {show(np.mean([near['look-alikes', s, q] for s in SEEDS], 0))}")
    js["times"] = {str(k): v for k, v in times.items()}
    (S / "inbatch_T.json").write_text(json.dumps(js, indent=1))
    (S / "inbatch_T.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nPART T DONE", flush=True)


if __name__ == "__main__":
    main()
