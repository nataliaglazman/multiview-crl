"""sim402.py with larger answer patches (EXTRA4.md). Described only.  python sim402e.py run OUT --variants big_base ..."""

from torch.nn import functional as F

import answers402 as A
import sim402 as S

ERRORS = dict(pair=True, displaced=3, moves=3.0)
KINDS = dict(base={}, pair=dict(pair=True), people=dict(displaced=3), moves=dict(moves=3.0), errors=ERRORS, crowded=dict(extra=40),
             all=dict(extra=40, **ERRORS, **S.PASSES))
BIG = {f"big_{k}": dict(v, patches=(3, 6)) for k, v in KINDS.items()}
S.VARIANTS = S.VARIANTS | BIG | dict(small_errors=ERRORS)
PLACES, ONE, NARROW = A.places, S.one, A.raw_slab


def wide_slab(volumes, begin, scale, block, device):
    """collect402.py's: two patches of margin, so that patches as large as the slab have three in depth."""
    first = max(0, begin - 2 * scale)
    offset = (begin - first) // scale
    end = offset + block // scale
    x = volumes[:, first : begin + block + 2 * scale].contiguous().to(device).float()[:, None]
    full, p = (F.avg_pool3d(a, scale, scale) for a in ((x != 0).float().mean(0, keepdim=True), x))

    def around(a):
        return F.avg_pool3d(a, 3, 1, padding=1, count_include_pad=False)[:, :, offset:end]

    return (p[:, :, offset:end] - around(p)).flatten(1), around(full).flatten()


def one(whole, anatomy, seed, name, device):
    patches = S.VARIANTS[name].get("patches")
    A.raw_slab = wide_slab if patches else NARROW
    A.places = (lambda views, bases, scales, *rest, **more: PLACES(views, bases, patches, *rest, **more)) if patches else PLACES
    return ONE(whole, anatomy, seed, name, device)


S.one = one

if __name__ == "__main__":
    S.main()
