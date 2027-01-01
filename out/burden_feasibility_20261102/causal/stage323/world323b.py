"""Made-up ADNI for part 2's test and rehearsal: stage 318's (world318.py), part 1's parts of the two trained codes, the autoencoder's files and
stage 317's three files of plain components.   python world323b.py make ROOT      (writes ROOT/adni)"""
import sys
from pathlib import Path
from unittest import mock

import numpy as np

import world318 as X
import both304 as B
import score281 as S
import score305 as P


def plain(seed, blocks, columns, holding):
    """(2, people, blocks * columns): in each block the components get weaker; the first `holding` hold the factors, the others nothing."""
    r = np.random.default_rng(seed)
    size = np.tile(np.arange(1.0, columns + 1) ** -0.7, blocks)
    return np.stack([(X.Z @ (r.standard_normal((6, blocks * columns)) * np.tile(np.arange(columns) < holding, blocks)) * 0.4 + r.standard_normal((430, blocks * columns))) * size for _ in range(2)])


def make(root, world="better"):
    import ways323 as M

    adni = X.make(root, world)
    X.for_part2(root)
    for s, x in X.codes(world)[2].items():
        path = S.code_paths(adni)[0][f"ae512_s{s}"]
        X.write(path.parent, path.stem, x)
    rep = X.reps_of(world)[S.IMAGE]
    for name, x in (("image_s0", np.concatenate([rep[3], rep[4]], axis=1)), ("W512_s0", plain(1, 1, 512, 24)), ("P32_s0", plain(2, 16, 32, 32))):
        X.write(adni / "stage317" / "codes", name, x)
    old = adni / "stage304" / "bias" / "parts"
    for c, n in (("A", 6), ("image", 2)):  # in as many files as the cluster keeps them
        x = dict(np.load(old / f"best_both_{c}_0of1.npz"))
        for i in range(n):
            np.savez(old / f"best_both_{c}_{i}of{n}.npz", **{k: v[..., i::n] if k in ("names", "price", "bias", "unread") else v for k, v in x.items()})
        (old / f"best_both_{c}_0of1.npz").unlink()
    parts = adni / "stage323" / "parts"
    parts.mkdir(parents=True)
    flags = [y for f in B.FLAGS if f != "--adni" for y in (f, "none")]
    with X.tables():
        for s, h, c, n, chunk in M.PARTS:
            if c in "RE" and n == 0:
                with mock.patch.object(sys, "argv", ["ways323.py", "part", str(parts / f"{M.name_of(s, h, c, n, chunk)}.npz"), "--set", s, "--how", h, "--code", c, "--numbers", "0",
                                                     "--chunk", chunk, "--measures", str(adni / "measures.json"), "--adni", str(adni), *flags]):
                    M.main()
    return adni


if __name__ == "__main__":
    print("MADE", make(sys.argv[2]))
