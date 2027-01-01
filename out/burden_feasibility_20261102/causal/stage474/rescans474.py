"""Stage 474, looked at AFTER the results, described only: does the step also make a code change less when the same volunteer lies in another
scanner or moves? Stage 471's measure (proxy471.rescans: squared distance between two scans of a volunteer over that between two ADNI people,
each number scaled alike), its volunteers (no network and no step has seen them), the step learned on ADNI only.   python rescans474.py"""
import json

import numpy as np

import align474 as M

KINDS, TRIPS = ("one", "big", "small", "plain", "detail"), (0, .25, 1)
SAVED = {"one": (.152, .230), "big": (.275, .436), "small": (.335, .559), "plain": (.282, .272)}


def codes(rows):
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    out, names = {}, [(k, s) for k in KINDS for s in M.SEEDS]
    for view in M.VIEWS:
        nets, files = {n: M.network(*n, view).cuda() for n in names}, [r["file"] for r in rows if r["view"] == view]
        got = {n: np.empty((len(files), 512), np.float32) for n in names}
        with torch.no_grad():
            for i in range(0, len(files), 16):
                x = torch.from_numpy(np.stack([np.load(f)["x"].astype(np.float32) for f in files[i:i + 16]])).cuda()[:, None]
                for n, net in nets.items():
                    got[n][i:i + 16] = net(x).cpu().numpy()
        for n in names:
            out.setdefault(n, []).append(got[n])
        print(view, len(files), "scans", flush=True)
    return out


def main():
    import look471 as L
    import score439 as S
    import warm  # first, before S.scans() and people() bring in folders with an older module of this name

    assert hasattr(warm, "FlatEncoder")
    _, _, rows = S.scans()
    public = codes(rows)
    p = L.people()
    train, new, out = np.flatnonzero(~p.held), np.flatnonzero(p.held), {}
    for (k, s), far_codes in public.items():
        c = np.load(M.O / f"local/{k}_{s}.npz")["clean"]
        z = [M.scaled(x, train) for x in c]
        ends = [((x.astype(np.float64) - y[train].astype(np.float64).mean(0)) / (y[train].astype(np.float64).std(0) + 1e-12)) for x, y in zip(far_codes, c)]
        step = M.Step(z, train, new)
        for t in TRIPS:
            a, b = z, ends
            if t:
                a = step.change("trip", t)
                step.z, keep = ends, step.z
                b = step.change("trip", t)
                step.z = keep
            scan, move = [], None
            for v, view in enumerate(M.VIEWS):
                at, sd2 = S.index(rows, view), a[v][new].var(0) + 1e-12
                far = lambda i, j: ((b[v][i] - b[v][j]) ** 2 / sd2).mean() / 2
                people = {}
                for (q, who, where, repeat), i in at.items():
                    if q == "A" and repeat == "1":
                        people.setdefault(who, []).append(i)
                scan.append([np.mean([far(i, j) for n, i in enumerate(x) for j in x[n + 1:]]) for _, x in sorted(people.items()) if len(x) > 1])
                if view == "t1":
                    still = sorted(x[1] for x in at if x[0] == "B" and x[2] == "standard" and x[3] == "1" and ("B", x[1], "headmotion2", "1") in at)
                    move = [far(at["B", x, "headmotion2", "1"], at["B", x, "standard", "1"]) for x in still]
            out.setdefault(f"{k}|{t}", []).append([np.mean(scan, 0), np.array(move)])
    pick = np.random.default_rng(474)
    lines, result = ["network, trips: another scanner | moving (squared distance, 1 = as far as another person)"], {}
    for k in KINDS:
        for t in TRIPS:
            q = out[f"{k}|{t}"]
            row = []
            for j in range(2):
                x = np.stack([i[j] for i in q])  # copies, volunteers
                draws = [x[pick.integers(0, 3, 3)][:, pick.integers(0, x.shape[1], x.shape[1])].mean() for _ in range(1000)]
                row.append([float(x.mean()), *np.quantile(draws, (.025, .975)).tolist()])
            result[f"{k}|{t}"] = row
            lines.append(f"  {k:7s} {t:4} " + " | ".join(f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]" for v in row))
            if t == 0 and k in SAVED:
                assert all(abs(v[0] - w) < .002 for v, w in zip(row, SAVED[k])), (k, row)
            if t:
                x = [np.stack([i[j] for i in q]) - np.stack([i[j] for i in out[f"{k}|0"]]) for j in range(2)]
                lines.append(f"      volunteers whose code changes less than before: {(x[0].mean(0) < 0).mean():.0%} | {(x[1].mean(0) < 0).mean():.0%}")
    lines.append("untouched codes give stage 471's numbers")
    (M.HERE / "results/rescans.json").write_text(json.dumps(result, indent=1))
    (M.HERE / "results/rescans.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
