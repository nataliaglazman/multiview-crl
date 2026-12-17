"""Stage 248's stand-in test helper: run a warm.py training with cb.nearest_neighbours wrapped, so every code-batch
rebuild's neighbour matrix is saved (in call order) to OUT.npz along with the features' shapes.

  python record_rebuilds.py OUT.npz WARM_ARGS...

Run with the trainer copy's folder first on PYTHONPATH, so `warm` is that copy.
"""

import sys

import numpy as np

import data.cluster_batches as cb

calls, shapes = [], []
original = cb.nearest_neighbours


def recording(features, count):
    out = original(features, count)
    calls.append(np.array(out))
    shapes.append(np.asarray(features).shape)
    return out


def main():
    out = sys.argv[1]
    cb.nearest_neighbours = recording
    import warm

    sys.argv = [warm.__file__] + sys.argv[2:]
    try:
        status = warm.main()
    finally:
        np.savez(out, shapes=np.array(shapes), **{f"call{i}": c for i, c in enumerate(calls)})
    return status


if __name__ == "__main__":
    sys.exit(main())
