"""The mixed small matches: at lam = 1 they are the usual ones, at lam = 0 the partners'; and the whole trainer at lam = 1 trains the same network as without mixing.
  python test418.py unit        python test418.py train LAM INPUT WEIGHT BANK RUN cold ...   (run418.py's train, with lam held at LAM unless LAM is "free")
  python test418.py compare RUN RUN STEP"""
import sys

import numpy as np
import torch


def unit():
    import local415 as L
    import mixed418 as M

    torch.manual_seed(0)
    n, w = 32, np.random.default_rng(0).random((5, 4**3))
    w /= w.sum(1, keepdims=True)
    plain = L.SmallMatches(16, 8, w)
    mix = M.MixedMatches(16, 8, w)
    mix.load_state_dict(plain.state_dict())
    code, maps, blend = torch.randn(2, n, 16), torch.randn(2, n, 8, 4, 4, 4), torch.randn(n, 8, 4, 4, 4)
    p = np.random.default_rng(1).permutation(n)

    def usual(c, m):
        plain.seen = list(m)
        return plain(c)

    def mixed(view, lam, c, m):
        mix.seen, mix.blend, mix.codes = list(maps), (view, m), (c, code[1 - view], p, lam)
        return mix(code)

    for view in (0, 1):
        a = mixed(view, 1.0, code[view], maps[view])
        assert torch.allclose(a, usual(code, maps), rtol=1e-6), "lam 1"
        c, m = code.clone(), maps.clone()   # lam 0: row i of the blend IS person p(i), so in the blend's own order everybody is matched right
        a = mixed(view, 0.0, code[view][p], maps[view][p])
        assert torch.allclose(a, usual(code, maps), rtol=1e-5), "lam 0"
        a, b, h = (mixed(view, x, code[view], blend) for x in (0.0, 1.0, .3))
        assert torch.allclose(h, .7 * a + .3 * b, rtol=1e-5) and not torch.allclose(a, b), "straight in lam"
    print("UNIT PASSES")


class Held:
    def __init__(self, base, lam):
        self.base, self.lam, self.bit_generator = base, lam, base.bit_generator

    def beta(self, a, b):
        self.base.beta(a, b)
        return self.lam

    def permutation(self, n):
        return self.base.permutation(n)


def train(lam, *rest):
    import run418

    if lam != "free":
        make, seed = np.random.default_rng, int(rest[rest.index("--seed") + 1])
        np.random.default_rng = lambda x=None: Held(make(x), float(lam)) if isinstance(x, int) and x == seed + 5 else make(x)
    return run418.train(*rest)


def compare(a, b, step):
    x, y = (torch.load(f"{r}/model_{int(step):05d}.pt", map_location="cpu") for r in (a, b))
    start = torch.load(f"{a}/model_{int(step):05d}.pt", map_location="cpu")
    far = {part: max(float((x[part][k].float() - y[part][k].float()).abs().max()) for k in x[part]) for part in ("model", "small")}
    print("largest gap between the weights", far, "their size", {part: max(float(v.float().abs().max()) for v in start[part].values()) for part in far})


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    sys.exit({"unit": unit, "train": train, "compare": compare}[what](*rest))
