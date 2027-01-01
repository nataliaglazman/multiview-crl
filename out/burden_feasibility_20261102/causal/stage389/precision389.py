"""Does a change in average bias carry through to error in one study?"""

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rmse(errors, draws):
    mse = np.mean(errors**2, axis=0)
    return np.sqrt(np.r_[mse.mean(), mse[draws].mean(1)])


def report(panel):
    with np.load(HERE / f"bias_{panel}.npz") as data:
        draws = np.random.default_rng(389).integers(200, size=(10000, 200))
        for method in ("contrastive", "autoencoder"):
            single = rmse(data[method + "_single"], draws)
            print(panel, method, "single", round(single[0], 5))
            for arm in ("join", "compress"):
                current = rmse(data[f"{method}_{arm}"], draws)
                delta = current - single
                low, high = np.percentile(delta[1:], [2.5, 97.5])
                print(f"  {arm} {current[0]:.5f}, change {delta[0]:+.5f} [{low:+.5f}, {high:+.5f}]")


if __name__ == "__main__":
    for name in ("main8", "main10"):
        report(name)
