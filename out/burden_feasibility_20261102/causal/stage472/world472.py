"""Stage 472's made-up AMIGO, on stage 466's (world466.py "adds": W and the parcels hold different halves of what the volumes need). Adds AW, AP, AP at step 20,000 and the saved readings and bias of stages 460 and 466. No real data.   python world472.py ADNI
The autoencoder's codes hold the same halves with more noise. Right words: THE AUTOENCODER'S JOIN HOLDS IN NEW PEOPLE; ours ahead."""
import sys
from pathlib import Path

import numpy as np

import read466 as R
import score425 as S


def main(adni):
    a, rng, codes = Path(adni), np.random.default_rng(472), {}
    p = S.People(a / "stage425")
    for new, like, noise in (("b42", "n42", 5.), ("b1", "n42", 5.), ("b2", "n42", 5.), ("d42", "r42", 5.), ("h42", "r42", 6.)):
        with np.load(a / f"stage425/codes/{like}.npz") as d:
            old = np.load(a / "stage425/codes/r42.npz")
            at = {r: i for i, r in enumerate(d["rows"])}
            x = d["code"][:, [at[r] for r in old["rows"]]]
            x = x + noise * rng.standard_normal(x.shape).astype(np.float32)
            S.put(a / (f"stage460/codes/{new}.npz" if new[0] == "b" else f"stage472/codes/{new}.npz"), code=x, rows=old["rows"], study=old["study"], who_file=old["who_file"])
        codes[new] = x
    o, keep = a / "reference472", S.load
    R.AMIGO |= {f"b{s}": [f"b{s}"] for s in R.SEEDS}
    S.load = lambda O, b: keep(a / "stage460" if b[0] == "b" else O, b)
    (o / "amigo").mkdir(parents=True, exist_ok=True)
    (o / "amigo/people.npz").symlink_to((a / "stage425/people.npz").resolve())
    from read466 import CODES_HELD
    for k in [*(f"{x}{s}" for x in ("Best", "Two", "Par", "n", "r", "b") for s in R.SEEDS)]:
        R.amigo_read(o, a, k)
    back = S.kernels, S.load
    for k in [*(f"{x}{s}" for x in ("Best", "n", "b") for s in R.SEEDS)]:
        S.kernels, S.load = back
        CODES_HELD[0] = R.amigo_code(a, k)[1]
        R.amigo_bias(o, a, k)
    for k in R.SEEDS:
        for part in ("parts", "bias"):
            for x, to in (("Best", "stage466/amigo"), ("Two", "stage466/amigo"), ("Par", "stage466/amigo"), ("n", "stage460"), ("b", "stage460"), *((("n", "stage466/amigo"), ("r", "stage466/amigo")) if part == "parts" else ())):
                f = o / f"amigo/{part}/{x}{k}.npz"
                if f.exists():
                    (a / to / part).mkdir(parents=True, exist_ok=True)
                    (a / to / part / f.name).write_bytes(f.read_bytes())
    print("WORLD DONE", len(p.study), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
