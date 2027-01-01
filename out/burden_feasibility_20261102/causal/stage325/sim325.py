"""Stage 325's scorer on made-up people whose truth is known: which links, regions and arrows come out. No real person.

    python sim325.py [STUDIES A WORLD] [JOBS] [PEOPLE] [SIZE OF THE LINKS, 0.6 as in the real codes]
"""
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from joblib import Parallel, delayed

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "stage322"), str(HERE.parent / "stage320")]
import graph325 as M  # noqa: E402

K, R = M.G.K, M.REGIONS
ALPHA, KNOWN, BRAIN, COG = M.ALPHA, M.KNOWN, M.BRAIN, M.COG
# what reaches the brain, and how unreliable tau PET is as a reading of the tau that does it
WORLDS = {"nothing": ({}, .12), "tau": ({"tau": .30}, .12), "tau, poorly measured": ({"tau": .30}, .30), "tau and other loss": ({"tau": .30, "loss": .34}, .12),
          "the same, curved": ({"tau": .30, "loss": .34}, .12), "tau, p-tau217, loss": ({"tau": .24, "p": .22, "loss": .34}, .12)}


def world(rng, n, kind, much=1.0):
    """Hidden amyloid, tau and other loss of tissue. The biomarkers read them with noise; the codes hold what each did to every region,
    most of it in the first regions; cognition follows tau and the brain."""
    hit, noise = {k: v * much for k, v in WORLDS[kind][0].items()}, WORLDS[kind][1]
    e = lambda size: size * rng.standard_normal(n)  # noqa: E731
    gene = rng.binomial(2, 0.2, n).astype(float)
    amyloid = 0.4 * (gene - gene.mean()) / gene.std() + e(0.92)
    tau, loss = 0.55 * amyloid + e(0.835), e(1.0)
    if "curved" in kind:
        tau = tau + 0.35 * (amyloid**2 - 1)
        tau = tau / tau.std()
    p = 0.45 * amyloid + 0.4 * tau + e(0.62)
    nodes = [gene, amyloid + e(0.2), -0.55 * amyloid + e(0.83), p, tau + e(np.sqrt(noise / (1 - noise))), 0.25 * tau + 0.45 * loss + e(0.85), 0.35 * amyloid + 0.25 * tau + e(0.85)]
    source = {"tau": tau, "loss": loss, "p": (p - p.mean()) / p.std()}
    where = {"tau": np.r_[np.full(6, 1.0), np.full(10, 0.55)], "loss": np.r_[np.full(8, 1.0), np.full(8, 0.8)], "p": np.ones(R)}
    wide, blocks = rng.standard_normal((n, 6)), []
    for g in range(R):
        b = 0.55 * wide @ rng.standard_normal((6, K)) / np.sqrt(K) + 0.85 * rng.standard_normal((n, K))
        b = b / b.std(0)
        for s, size in hit.items():
            to = rng.standard_normal(K)
            b = b + size * where[s][g] * np.outer(source[s], to / np.linalg.norm(to))
        blocks.append(b)
    seen = blocks[0] @ rng.standard_normal(K) / np.sqrt(K)
    cognition = 0.35 * tau + 0.25 * seen + (0.2 * loss if "loss" in hit else 0) + e(0.85)
    score = lambda v: M.B.normal_scores(v)  # noqa: E731
    return SimpleNamespace(nodes=np.column_stack([gene, *(score(v) for v in nodes[1:])]), base=rng.standard_normal((n, 4)), cognition=score(cognition), tested=rng.random(n) < 0.9), np.column_stack(blocks)


# PC's directions, tried here and left out of the scorer: with noisy markers some come out wrong every time (p-tau217 -> tau PET, below)
def arrows(links, first=0, last=COG):
    """PC's directions: nothing points at ``first`` and nothing leaves ``last``; two unlinked nodes meet in a third that is not in the set
    parting them; then Meek's rules. Returns head (nodes x nodes): head[a, b], the link a - b has an arrowhead at b."""
    n = 1 + max(b for _, b in links)
    on, apart, head = np.zeros((n, n), bool), {}, np.zeros((n, n), bool)
    for (a, b), (_, p, s) in links.items():
        on[a, b] = on[b, a] = p < ALPHA
        apart[a, b] = apart[b, a] = s
    head[first], head[:, last] = on[first], on[:, last]
    for m in range(n):
        for a in range(n):
            for b in range(a + 1, n):
                if on[a, m] and on[b, m] and not on[a, b] and m not in (first, last) and last not in (a, b) and not apart[a, b] >> m & 1:
                    head[a, m] = head[b, m] = True
    points = lambda a, b: head[a, b] and not head[b, a]  # noqa: E731
    open_ = lambda a, b: on[a, b] and not head[a, b] and not head[b, a]  # noqa: E731
    changed = True
    while changed:
        changed = False
        for a in range(n):
            for b in range(n):
                if a == b or not open_(a, b):
                    continue
                into = [c for c in range(n) if c not in (a, b) and on[c, b] and points(c, b)]
                if (any(points(c, a) and not on[c, b] for c in range(n) if c not in (a, b)) or any(points(a, c) for c in into)
                        or any(open_(a, c) and open_(a, d) and not on[c, d] for c in into for d in into if c < d)
                        or any(on[a, d] and points(c, d) and on[a, c] and not on[c, b] for d in into for c in range(n) if c not in (a, b, d))):
                    head[a, b] = changed = True
    return on, head


def study(i, kind, n, much):
    d, x = world(np.random.default_rng([325, 9, list(WORLDS).index(kind), i]), n, kind, much)
    links, code, pairs = M.graph(d, x)
    g = SimpleNamespace(links=links, p=code[0], pairs=pairs)
    on, head = arrows(links)
    said = [M.word(g, m, BRAIN) for m in M.MARKS]
    return [w for w, _ in said], [M.word(g, a, COG)[0] for a in (*M.MARKS, BRAIN)], (M.places(d, np.split(x, R, axis=1))[1:7, :, 1] < ALPHA).sum(1), on, head & ~head.T, [4 in by for _, by in said], code[1][1:7, 0]


if __name__ == "__main__":
    studies, jobs, n = (int(v) for v in (sys.argv[1:4] + ["24", "8", "512"][len(sys.argv[1:4]) :]))
    much = float(sys.argv[4]) if len(sys.argv) > 4 else 0.6
    t0 = time.time()
    got = Parallel(n_jobs=jobs)(delayed(study)(i, kind, n, much) for kind in WORLDS for i in range(studies))
    print(f"{n} people, links at {much:g} of the size given above, {studies} studies a world, {time.time() - t0:.0f} s. Share of studies with each word\n{'':44s}" + " ".join(f"{M.NODES[j]:>8s}" for j in M.MARKS) + "    brain")
    row = lambda name, what, values, digits=2: print(f"{name:22s}{what:>21s} " + " ".join(f"{v:8.{digits}f}" for v in values))  # noqa: E731
    for w, kind in enumerate(WORLDS):
        part = got[w * studies : (w + 1) * studies]
        for i, say in enumerate(("direct", "perhaps direct", "explained", "cannot tell", "no link even alone")):
            row(kind if i == 0 else "", say, np.mean([[x == say for x in g[0]] for g in part], 0))
        row("", "explained by tau PET", np.mean([[x == "explained" and by for x, by in zip(g[0], g[5])] for g in part], 0))
        row("", "r from the codes", np.mean([g[6] for g in part], 0))
        row("", "regions named", np.mean([g[2] for g in part], 0), 1)
        row("", "cognition: direct", np.mean([["direct" in x for x in g[1]] for g in part], 0))
    late = got[studies * 3 : studies * 4]
    known = {"amyloid-ab42_40": (1, 2), "amyloid-ptau217": (1, 3), "ptau217-tau": (3, 4), "APOE4-amyloid": (0, 1)}
    print("world 'tau and other loss': " + ", ".join(f"{k} linked {np.mean([g[3][e] for g in late]):.2f}, arrow to the right {np.mean([g[4][e] for g in late]):.2f}, to the left {np.mean([g[4][e[::-1]] for g in late]):.2f}" for k, e in known.items()))
