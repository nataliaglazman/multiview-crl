"""Stage 471 (rules: RULES.md): stage 420's test of changed scans, and stage 439's real scans, for stage 462's networks.
  python look471.py codes | gate2 | reads [--jobs N] | real | answer
Codes (a row a person) stay in /data/natalia/stage471/local; everything printed or in results/ is of groups."""
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
C, D = HERE.parent, HERE.parents[1]
sys.path[:0] = [str(C / x) for x in "stage439 stage442 stage432 stage420 stage415 stage406 stage400 stage384 stage376 stage371 stage375 stage344 stage339 stage328 stage331 stage323 stage318 stage317 stage305 stage304/quick stage281 stage260 stage251 stage208 stage187 stage90".split()] + [str(D / x) for x in ("stage187", "stage90")] + [str(D), str(D.parent / "regional_pilot_20261028/shim"), str(D.parents[1])]
O, L = Path("/data/natalia/stage471"), Path("/data/natalia/stage439/local")
SEEDS, VIEWS, KINDS = (42, 1, 2), ("t1", "flair"), ("one", "plain", "untrained", "big", "small", "auto")
OLD = {"one": "contrastive", "plain": "plain", "untrained": "untrained"}
CHANGES, SHIFT, TURN, POWER, BATCH, LINE = {"moved": 6, "curve": 1}, 1.5, 3.0, .3, 32, .05
KNOWN = {("curve", "one"): .6053, ("curve", "plain"): .3635, ("curve", "big"): .7309, ("curve", "untrained"): .1945, ("moved", "one"): .2605, ("moved", "plain"): -.0066, ("moved", "big"): .0101, ("moved", "untrained"): .5708}
RUN = "adni_n4_96_codebatch_predict0_{}_scanonly_s{}_step20000.npz"
EXPORTS = {"big": "stage420/exports/" + RUN.format("own256w4_c512_20k_j1p5_aeenc", "{}"), "small": "stage462/exports/" + RUN.format("local462_own256w4_c512_20k_j1p5_aeenc", "{}"), "auto": "stage462/exports/" + RUN.format("auto462_own256share_c512_20k_j1p5_aerecon", "{}")}


def network(kind, seed, view):
    import score439 as S
    import torch
    import warm

    if kind in OLD:
        return S.network(OLD[kind], seed, view)[0]
    s, p = torch.load(O / f"nets/{kind}_{seed}.pt", map_location="cpu"), "encoder." if view == "t1" else "encoder_v1."
    assert s["step"] == 20000
    net = warm.FlatEncoder(1, 96, 512)
    net.load_state_dict({k.removeprefix(p): v for k, v in s["model"].items() if k.startswith(p)})
    return net.net.eval()


def rows_of():
    use, p = np.load(L / "scan_rows.npy"), np.load(L / "people.npz")
    at = np.searchsorted(use, p["rows"])
    assert np.array_equal(use[at], p["rows"])
    return p, at


def truths():
    """Stage 420's own random numbers for all 1,552 people."""
    import adni439

    sizes = [len(x) for x in adni439.ids()[0]]
    n = sum(sizes)
    assert n == 1552
    t = {"moved": np.empty((2, n, 6)), "curve": np.random.default_rng([420, 9]).uniform(-POWER, POWER, (2, n))}
    for v in range(2):
        rng = np.random.default_rng([420, v])
        for j, size in enumerate(sizes):
            for i in range(0, size, BATCH):
                m, a = min(BATCH, size - i), sum(sizes[:j]) + i
                t["moved"][v, a:a + m] = np.hstack([rng.uniform(-TURN, TURN, (m, 3)), rng.uniform(-SHIFT, SHIFT, (m, 3))])
    return t


class Given:
    """Hands jitter the wanted turns, then the wanted shifts."""

    def __init__(self, x):
        self.x = [x[:, :3], x[:, 3:]]

    def uniform(self, lo, hi, shape):
        a = self.x.pop(0)
        assert a.shape == shape and abs(a).max() <= hi
        return a


def codes():
    import style420
    import torch
    import warm

    # gate 2: the card's short rounding (TF32) moved the autoencoders' codes by .012
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False

    p, at = rows_of()
    t = {k: x[:, p["rows"]] for k, x in truths().items()}
    names = [(k, s) for k in KINDS for s in SEEDS]
    out = {n: {c: np.empty((2, len(at), 512), np.float32) for c in ("clean", *CHANGES)} for n in names}
    for v, view in enumerate(VIEWS):
        bank, nets = np.load(L / f"scan_{view}.npy", mmap_mode="r"), {n: network(*n, view).cuda() for n in names}
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                scans = {"clean": x, "moved": warm.jitter(x, SHIFT, TURN, Given(t["moved"][v, j])), "curve": style420.curve(x, np.exp(t["curve"][v, j]))}
                for n, net in nets.items():
                    for c, y in scans.items():
                        out[n][c][v, j] = net(y).cpu().numpy()
        print(view, "done", flush=True)
    (O / "local").mkdir(mode=0o700, exist_ok=True)
    np.savez(O / "local/truth.npz", **t)
    for (k, s), x in out.items():
        assert all(np.isfinite(y).all() for y in x.values())
        np.savez(O / f"local/{k}_{s}.npz", **x)


def gate2():
    """Five test people's codes against the saved ones, compared on the cluster; one number a network comes back."""
    import adni439
    import score439 as S

    p, at = rows_of()
    first = sum(len(x) for x in adni439.ids()[0][:2])
    pick = np.flatnonzero(p["rows"] >= first)[:5]
    rows, blob = [int(p["rows"][k]) - first for k in pick], b""
    for k in EXPORTS:
        for s in SEEDS:
            c, path = np.load(O / f"local/{k}_{s}.npz")["clean"][:, pick].astype("<f4").tobytes(), EXPORTS[k].format(s).encode()
            blob += struct.pack("<III", len(path), 5, len(c) // 4) + path + struct.pack("<5I", *rows) + c
    far = "cd /nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/adni && python3 -c '" + S.FAR.replace("'", '"') + "'"
    r = subprocess.run(["ssh", "-o", "BatchMode=yes", "aicheadnode", far], input=blob, capture_output=True)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results/gate2.txt").write_text(r.stdout.decode())
    print(r.stdout.decode(), r.stderr.decode()[-300:])


def people():
    import adni439
    import all371 as X
    import code_to_code as T

    p, at = rows_of()
    who, _ = adni439.ids()
    *_, seed = X.table([who[0], np.concatenate(who[1:])], SimpleNamespace(anchors=L / "anchors.csv", freesurfer=adni439.FREESURFER, manifest=L / "manifest.csv"))
    n = len(at)
    return SimpleNamespace(rows=np.arange(n), y=p["y"], held=p["held"], seed=int(seed), folds=[(np.setdiff1d(np.arange(n), h), h) for h in T.fold_list(n)])


def one(kind, seed, p):
    """Stage 420's own function on this PC's codes."""
    import read420

    read420.Q.people_of = lambda *_: p
    read420.style(O / "work2", f"{kind}_{seed}")


def reads(jobs):
    from joblib import Parallel, delayed

    import look471 as me

    p = people()
    (O / "work2/parts").mkdir(parents=True, exist_ok=True)
    if not (O / "work2/style").exists():
        (O / "work2/style").symlink_to(O / "local")
    Parallel(n_jobs=jobs)(delayed(me.one)(k, s, p) for k in KINDS for s in SEEDS)


def real(jobs):
    """Stage 439's readings of the public scans, and the spread of the readings over that of the measures."""
    from joblib import Parallel, delayed

    import look471 as me

    (O / "real").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.real_one)(k, s) for k in KINDS for s in SEEDS)


def real_one(kind, seed):
    import score439 as S

    path = O / f"real/{kind}_{seed}.npz"
    if path.exists():
        return
    S.network = lambda k, s, v: (network(k, s, v), None) if k not in OLD else (OLDNET(OLD[k], s, v)[0], None)
    p, rows, c = S.codes_of(kind, seed, layer=False)
    y, held, out = p["y"].astype(float), p["held"], {}
    keys, i, j = S.both(rows)
    b = S.index(rows, "t1")
    bkeys = [k for k in b if k[0] == "B"]
    t, f = (c["adni", v][0] for v in VIEWS)
    for s, x, new, names in (("B", t, c["public", "t1"][0][[b[k] for k in bkeys]], bkeys), ("A", np.hstack([t, f]), np.hstack([c["public", "t1"][0][i], c["public", "flair"][0][j]]), keys)):
        q, r2, a = S.read(x, y, held, new)
        out |= {s: q, f"{s}_r2": r2, f"{s}_spread": a.std(0) / y[held].std(0), f"{s}_keys": np.array(["|".join(k) for k in names])}
    np.savez(path, **out)
    print("REAL", kind, seed, flush=True)


def OLDNET(k, s, v):
    import importlib.util

    spec = importlib.util.spec_from_file_location("fresh439", C / "stage439/score439.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.network(k, s, v)


def word(v, pairs, better="DROPS IT", worse="KEEPS MORE"):
    if v[0] <= -LINE and v[2] < 0 and max(pairs) < 0:
        return better
    if v[0] >= LINE and v[1] > 0 and min(pairs) > 0:
        return worse
    return "ABOUT THE SAME" if -LINE < v[1] and v[2] < LINE else "CAN'T TELL"


def answer():
    import read420 as A
    import score439 as S

    d = {k: [np.load(O / f"work2/parts/style_{k}_{s}.npz") for s in SEEDS] for k in KINDS}
    names, w = A.P.groups_of()
    assert abs(w[:, names.index(A.MAIN)][:253].sum() - 1) < 1e-9
    w = w[:253]  # the 12 own parts are not on this PC
    at, out, draws, lines, bad = names.index(A.MAIN), {}, {}, [], 0
    f = lambda v: f"{v[0]:+.4f} [{v[1]:+.4f}, {v[2]:+.4f}]"
    for c in ("curve", "moved"):
        lines.append({"curve": "BRIGHTNESS", "moved": "POSITION"}[c] + ": read from the code (R2); how far the code moves; loss on the 253 measures")
        for k in KINDS:
            r, m = (np.stack([x[f"{c}|{n}"] for x in d[k]]) for n in ("read", "moved"))
            lost = np.stack([(x[f"{c}|measures"] - x["clean|measures"]) @ w[:, at] for x in d[k]])
            draws[f"{c}|{k}"] = r.mean(1)
            v = A.over(r.mean(1))
            gate = ""
            if (c, k) in KNOWN:
                ok = abs(v[0] - KNOWN[c, k]) <= .01
                bad += not ok
                gate = f"  gate 1: stage 420 {KNOWN[c, k]:+.4f} {'ok' if ok else 'FAILS'}"
            out[f"{c}|{k}"] = dict(read=v, copies=r.mean(1)[:, 0].tolist(), T1=A.over(r[:, 0]), FLAIR=A.over(r[:, 1]), moved=A.over(m.mean(1)), lost=A.over(lost))
            lines.append(f"  {k:10s} {f(v)} T1 {r[:, 0, 0].mean():.3f} FLAIR {r[:, 1, 0].mean():.3f}; moves {f(out[f'{c}|{k}']['moved'])}; loses {f(out[f'{c}|{k}']['lost'])}{gate}")
        for q, a, b in (("1, big minus small", "big", "small"), ("2, big minus auto", "big", "auto"), ("described, small minus one", "small", "one"), ("described, small minus auto", "small", "auto")):
            x = draws[f"{c}|{a}"] - draws[f"{c}|{b}"]
            v, pairs = A.over(x), x[:, 0].tolist()
            out[f"{c}|{q}"] = dict(difference=v, pairs=pairs, word=word(v, pairs))
            lines.append(f"  QUESTION {q}: {word(v, pairs) if q[0] in '12' else ''} {f(v)}, pairs " + " ".join(f"{y:+.3f}" for y in pairs))
    lines.append("REAL SCANS (described): F over the measures' own spread; R2 of the 253 measures by the ridge reader")
    F = {}
    for t, s, pairs_of in (("movement", "B", S.movement), ("scanner", "A", S.scanners)):
        for k in KINDS:
            got, r2 = [], []
            for seed in SEEDS:
                z = np.load(O / f"real/{k}_{seed}.npz")
                who, pr = pairs_of(z[f"{s}_keys"], z[s] * z[f"{s}_spread"])
                got.append(S.fake(pr, S.weights(len(who))))
                r2.append(z[f"{s}_r2"].mean())
            F[t, k] = np.stack(got)
            m = F[t, k].mean(0)
            lines.append(f"  {t:9s} {k:10s} F {m[0]:.4f} [{np.percentile(m[1:], 2.5):.4f}, {np.percentile(m[1:], 97.5):.4f}] copies " + " ".join(f"{x[0]:.3f}" for x in got) + f"; R2 {np.mean(r2):.3f}")
        for a, b in (("big", "small"), ("big", "auto"), ("small", "one"), ("one", "plain")):
            e = F[t, a].mean(0) - F[t, b].mean(0)
            lines.append(f"    {a} minus {b}: {e[0]:+.4f} [{np.percentile(e[1:], 2.5):+.4f}, {np.percentile(e[1:], 97.5):+.4f}], pairs " + " ".join(f"{x:+.3f}" for x in F[t, a][:, 0] - F[t, b][:, 0]))
    lines.insert(0, "GATE 1 " + ("FAILS" if bad else "PASSES"))
    (HERE / "results").mkdir(exist_ok=True)
    np.savez(HERE / "results/draws.npz", **draws)
    (HERE / "results/result.json").write_text(json.dumps(out, indent=1))
    (HERE / "results/answer.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    a = sys.argv[1]
    {"codes": codes, "gate2": gate2, "reads": lambda: reads(5), "real": lambda: real(4), "answer": answer}[a]()
