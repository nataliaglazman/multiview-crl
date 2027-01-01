"""Stage 491 (RULES.md): graphs with known links from three copies of the new network. Saved networks, lab PC, no training.
  python new491.py codes | look [jobs]
Codes, reader, studies and PC: stage 489's program (itself stages 331, 418, 420 and 478's). Codes stay in this PC's memory (S491_PRIVATE)."""
import os
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path(os.environ.get("S491_PRIVATE", "/dev/shm/stage491_private"))
os.environ["S489_PRIVATE"] = str(O)  # stage 489's and 478's programs read and write there
sys.path[:0] = [str(HERE), str(HERE.parent / "stage489")]
import steps489 as F1  # noqa: E402

C, SEEDS = F1.C, (42, 1, 2)
NEW = {42: ("/data/natalia/stage486/aligned_42.pt", "067ace3d3d07ca268f5895afb457d310e3bbf6c1fa792a69cb5abac682eff77c"),
       1: ("/data/natalia/stage491/aligned_1.pt", "bd248498f19b51482964bcbdb6a50e840768f5df47647c5d50b31ecd2a71c1d1"),
       2: ("/data/natalia/stage491/aligned_2.pt", "08949a03f8a49c68a86c724a0c1e70f5aff5c1f0053a29e28205df69918b98e7")}
AGNOSTIC = ("/data/natalia/stage486/agnostic_42.pt", "agnostic")
F1.VERSIONS = {"s": ("answers", 0, 0), "n": ("aligned", 0, 0), "c": ("one", 0, 0), "e": ("plain", 0, 0), "q": ("detail", 0, 0), "f": ("detail", 1, 1), "g": ("agnostic", 0, 0)}
WIDTH = {"s": 292.0}
ONE_SCAN = ("s", "n", "c", "e", "f")
TASKS = [("true", 0, "side"), ("mixed", 42, "side")] + [(v, s, "side") for v in F1.VERSIONS for s in SEEDS if v != "g" or s == 42] + [(v, s, h) for v in ONE_SCAN for s in SEEDS for h in ("T1", "FLAIR")]


def answers(code, train, small):
    """The network's own answers: its last layer on the code, scaled over the training people as in training, then the study's fixed turn (stage 486)."""
    w, b = (small[f"say.0.{k}"].double().numpy() for k in ("weight", "bias"))
    turn = np.linalg.qr(np.random.default_rng(398).standard_normal((len(w), len(w))))[0]
    x = code.astype(np.float64)
    return ((x - x[train].mean(0)) / (x[train].std(0, ddof=1) + 1e-6) @ w.T + b) @ turn


def codes():
    F1.codes()  # usual network and LD, clean and without the look (stage 478)
    F1.people()
    import look471 as L

    if str(C / "stage484") not in sys.path:
        sys.path += [str(C / "stage484"), str(C / "stage483")]
    import align474 as M
    import analysis484 as A4
    import torch

    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    p, at = L.rows_of()
    train, states = np.flatnonzero(~p["held"]), {}
    for s, (path, want) in {**NEW, "agnostic": (AGNOSTIC[0], A4.CHECKSUMS[1])}.items():
        assert sha256(Path(path).read_bytes()).hexdigest() == want, path
        states[s] = torch.load(path, map_location="cpu", weights_only=True)
        assert states[s]["step"] == 20000
    nets = [("aligned", s) for s in SEEDS] + [("agnostic", 42)] + [("plain", s) for s in SEEDS]
    out = np.empty((len(nets), 2, len(at), 512), np.float32)
    for v, view in enumerate(("t1", "flair")):
        bank = np.load(L.L / f"scan_{view}.npy", mmap_mode="r")
        run = [(M.network(k, s, view) if k == "plain" else A4.network(states["agnostic" if k == "agnostic" else s]["model"], view)).cuda() for k, s in nets]
        with torch.no_grad():
            for i in range(0, len(at), 16):
                j = slice(i, min(i + 16, len(at)))
                x = torch.from_numpy(np.asarray(bank[at[j]], np.float32)).cuda()[:, None]
                for n, net in enumerate(run):
                    out[n, v, j] = net(x).cpu().numpy()
    assert np.isfinite(out).all()
    for (k, s), x in zip(nets, out):
        np.savez(O / f"local/{k}_{s}.npz", clean=x)
        if k == "aligned":
            np.savez(O / f"local/answers_{s}.npz", clean=np.stack([answers(y, train, states[s]["small"]) for y in x]))
    print("CODES DONE", len(nets), "networks beside stage 478's six", flush=True)


def one(version, seed, how, p):
    """steps489.one with the version's own number of numbers a scan."""
    import align474 as M
    import read420 as A

    import bias304 as F

    path = O / f"parts/{version}_{seed}_{how}.npz"
    if path.exists():
        return
    os.sched_setaffinity(0, range(os.cpu_count()))
    big, seven = F1.measures(p)
    train, new, w = np.flatnonzero(~p.held), np.flatnonzero(p.held), F.weights(int(p.held.sum()), p.seed)
    m, both, out = big[:, seven], how == "side", {}
    own = F1.own_parts(m, train)
    if version == "true":
        x = m[new]
    else:
        views = {"side": (0, 1), "T1": (0,), "FLAIR": (1,)}[how]
        made = F1.made("c" if version == "mixed" else version, seed, p)
        k = np.stack([sum(M.gram(c[v], fit) for v in views) for (fit, _), c in zip(p.folds, made)])
        if version == "mixed":  # every code goes to another person
            order = np.random.default_rng(323).permutation(len(m))
            k = k[:, order][:, :, order]
        read = A.predicted(p, k, np.full(5, WIDTH.get(version, 512.0) * len(views)), np.column_stack([m, own, big] if both else [m, own]))[new]
        x = read[:, :7]
        out |= {"whole": 1 - F.unread(w, m[new], x), "own": 1 - F.unread(w, own[new], read[:, 7:14])}
        if both:
            groups, gw = A.P.groups_of()
            out["measures"] = 1 - F.unread(w, big[new], read[:, 14:]) @ gw[:253, groups.index(A.MAIN)]
            far, at = np.empty((2, 2, 2, len(new))), np.full(len(p.held), -1)
            at[new] = np.arange(len(new))
            for (fit, o), c in zip(p.folds, made):
                t = np.intersect1d(new, o)
                far[..., at[t]] = M.agreement(c, np.intersect1d(new, fit), t)
            out["agreement"] = np.mean([1 - (w @ far[0, v, 0]) / (w @ far[0, v, 1]) for v in range(2)], 0)
    out |= F1.graphs(m, x, p.held)
    tmp = path.with_name(f".{path.name}")
    np.savez(tmp, **out)
    os.replace(tmp, path)
    print("LOOKED", version, seed, how, flush=True)


def look(jobs):
    from joblib import Parallel, delayed

    import new491 as me

    p = F1.people()
    (O / "parts").mkdir(exist_ok=True)
    Parallel(n_jobs=jobs)(delayed(me.one)(*t, p) for t in TASKS)
    print("LOOK DONE", len(TASKS), flush=True)


if __name__ == "__main__":
    import new491 as me

    a = sys.argv[1:]
    {"codes": me.codes, "look": lambda: me.look(int((a[1:] or [14])[0]))}[a[0]]()
