"""bends/RULES_Q.md.   python fineness_bends.py OUT A JOBS      One row a direction and averages only; saved codes only."""
import json
import re
import sys
from pathlib import Path

import bend418 as B
import back_things as N
import numpy as np

SEEDS = (42, 1, 2)


def blurred(maps, mm):
    """Share of each map's energy that a Gaussian blur takes away; maps: directions x 96 x 96 x 96, 2 mm."""
    from scipy.ndimage import gaussian_filter
    s = mm / 2.354820045 / 2
    return np.array([1 - (gaussian_filter(m, s, mode="constant") ** 2).sum() / (m**2).sum() for m in maps])


def main(out, A, jobs):
    import adni_bends as P
    import first_bends as F
    import read384 as Q
    from joblib import Parallel, delayed
    from scipy.stats import rankdata

    A, out = Path(A), Path(out)
    ids = tuple(np.load(A / "stage384/ids.npy").astype(str)[a:b] for a, b in ((0, 1121), (1121, 1396), (1396, 1552)))
    code = {}
    for name in ("usual contrastive", "autoencoder", "contrastive + task", "autoencoder + task"):
        stage, tag, loss, step = P.KIND[name]
        for s in SEEDS:
            code[name, s] = Q.code_file(A / stage / "exports" / (P.HEAD.format(tag, loss, s) + f"_step{step:05d}.npz"), ids)[0]
    for s in SEEDS:
        code["small matches", s] = Q.code_file(A / N.SMALL.format(s), ids)[0]
        code["16 region networks, 1 mm", s] = np.concatenate([Q.code_file(A / N.REGION.format(g, s), ids)[0] for g in range(16)], 2)
    wide = {k: np.concatenate(list(x), 1)[1121:].astype(np.float64) for k, x in code.items()}
    for name, kind in (("512 fine-detail numbers (256 a scan type)", "local"), ("512 plain patterns (256 a scan type)", "plain")):
        with np.load(A / f"stage418p/targets_{kind}.npz") as d:
            wide[name, 0] = np.asarray(d["rest"], np.float64)
    if any(len(x) != 431 or not np.isfinite(x).all() for x in wide.values()):
        raise SystemExit("A CHECK FAILS: codes")
    wide["shuffled", 0] = wide["usual contrastive", 42][np.random.default_rng(0).permutation(431)]
    r, _, _, side, loud = F.sides(A)
    value = np.mean([(x - x[:1121].mean(0)) / x[:1121].std(0) for x in side], 0)
    value = value / value[:1121].std(0)
    share = np.zeros(300)
    for p in loud:
        z, d = p[:1121] - p[:1121].mean(0), value[:1121] - value[:1121].mean(0)
        share += ((z.T @ d) ** 2).sum(0) / (d**2).sum(0) / (z**2).sum() / 2
    got = dict(zip(wide, Parallel(n_jobs=jobs)(delayed(N.one)(x, value[1121:]) for x in wide.values())))
    if got["shuffled", 0].mean() > .02:
        raise SystemExit("A CHECK FAILS: shuffled people")
    names = [n for n in dict.fromkeys(n for n, _ in wide) if n != "shuffled"]
    held = {n: np.mean([got[k] for k in got if k[0] == n], 0) for n in names}
    box = lambda h: np.array([h[(r >= low) & (r < high)].mean() for low, high in F.BINS])
    saved, far = json.loads((out / "level.json").read_text()), {}
    text = (out / "things.txt").read_text() + (out / "fine.txt").read_text()
    for n in names:
        if f"main reader | {n}" in saved:
            far[n], most = np.abs(box(held[n]) - saved[f"main reader | {n}"]["bins"]).max(), 1e-6
        else:
            line = re.search(rf"^\s*{re.escape(n)}: ([^;\n]*)", text, re.M).group(1)
            far[n], most = np.abs(box(held[n]) - [float(x) for x in line.split("|")]).max(), 6e-4
        if not far[n] <= most:
            raise SystemExit(f"A CHECK FAILS: {n} is {far[n]:.1e} from the saved averages")
    print("the saved averages come out again", {n: float(f"{x:.1e}") for n, x in far.items()}, flush=True)
    fine = {8: [], 4: []}
    d = value[:1121] - value[:1121].mean(0)
    for view in ("t1", "flair"):
        x = np.load(A / f"bank_n4_96/train_{view}.npy", mmap_mode="r")
        shape, x = x.shape[1:], np.asarray(x, np.float32).reshape(1121, -1)
        maps = ((d.T.astype(np.float32) @ (x - x.mean(0, dtype=np.float64).astype(np.float32))) / 1121).reshape(300, *shape).astype(np.float64)
        del x
        for mm in fine:
            fine[mm].append(blurred(maps, mm))
        del maps
    fine = {mm: np.mean(x, 0) for mm, x in fine.items()}
    columns = {"direction": np.arange(1, 301), "agreement": r, "loudness": share, "fineness_8mm": fine[8], "fineness_4mm": fine[4], **held}
    np.savetxt(out / "fineness.csv", np.stack(list(columns.values()), 1), fmt="%.6g", delimiter=",", header=",".join(k.replace(",", "") for k in columns), comments="")

    picks = np.random.default_rng([418, 300]).integers(0, 300, (10000, 300))

    def partial(a, b, held_fixed, w):
        a, b, *c = (rankdata(x[w]) for x in (a, b, *held_fixed))
        c = np.c_[np.ones(len(w)), np.stack(c, 1)] if c else np.ones((len(w), 1))
        a, b = (x - c @ np.linalg.lstsq(c, x, rcond=None)[0] for x in (a, b))
        return float(a @ b / np.sqrt((a @ a) * (b @ b)))

    def ends(f):
        x = np.array(Parallel(n_jobs=jobs, batch_size=200)(delayed(f)(w) for w in picks))
        return [f(np.arange(300)), *np.percentile(x, [2.5, 97.5])]
    show = lambda e: f"{e[0]:+.2f} [{e[1]:+.2f}, {e[2]:+.2f}]"
    lines, res = [], {}
    for mm in (8, 4):
        q, three = fine[mm], np.digitize(rankdata(fine[mm]), [100.5, 200.5])
        rows = {}
        for n in names:
            y = held[n]
            rows[n] = {"plain": ends(lambda w: partial(y, q, (), w)), "fine": ends(lambda w: partial(y, q, (r, share), w)), "agree": ends(lambda w: partial(y, r, (q, share), w)), "loud": ends(lambda w: partial(y, share, (q, r), w))}
        a, b = held["usual contrastive"], held["autoencoder"]
        gap = ends(lambda w: partial(a, r, (q, share), w) - partial(b, r, (q, share), w))
        adds = {k: ends(lambda w: partial(held[f"{k} + task"] - held[u], q, (), w)) for k, u in (("contrastive", "usual contrastive"), ("autoencoder", "autoencoder"))}
        both = ("usual contrastive", "autoencoder")
        ok = [max(rows[n]["plain"][0] for n in both) <= -.40, max(rows[n]["fine"][0] for n in both) <= -.20 and max(rows[n]["fine"][2] for n in both) < 0, gap[0] >= .10 and gap[1] > 0, min(x[0] for x in adds.values()) >= .30]
        lines.append(f"== blur {mm} mm" + ("" if mm == 8 else " (described only)"))
        lines += [f"q{i + 1} {'HOLDS' if x else 'FAILS'}" for i, x in enumerate(ok)]
        if mm == 8:
            word = "fineness is not shown to be the reason" if not ok[1] else ("on ADNI both kinds of network miss what is fine" + ("; the match also misses what the two scans agree on less" if ok[2] else "")) if ok[0] else "no verdict of the rules (q1 fails, q2 holds)"
            lines.append("VERDICT: " + word)
        lines.append(f"q3, agreement held against the others, contrastive minus autoencoder {show(gap)}; q4, what the task adds against fineness: contrastive {show(adds['contrastive'])}, autoencoder {show(adds['autoencoder'])}")
        lines.append("R2 against fineness | fineness, agreement and loudness fixed | agreement, the others fixed | loudness, the others fixed | mean R2 in thirds: coarse, middle, fine")
        lines += [f"  {n}: " + " | ".join(show(rows[n][k]) for k in ("plain", "fine", "agree", "loud")) + " | " + ", ".join(f"{held[n][three == t].mean():.3f}" for t in range(3)) for n in names]
        all_ = np.arange(300)
        lines.append(f"  fineness: thirds' means {', '.join(f'{q[three == t].mean():.2f}' for t in range(3))}; rank correlation with agreement {partial(q, r, (), all_):+.2f}, with loudness {partial(q, share, (), all_):+.2f}")
    (out / "fineness.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines) + "\nBENDS Q DONE", flush=True)


if __name__ == "__main__":
    import fineness_bends
    fineness_bends.main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
