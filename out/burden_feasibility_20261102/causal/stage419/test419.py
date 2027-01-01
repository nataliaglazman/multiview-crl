"""Local checks on made-up predictions and codes only."""
import json
import numpy as np
import score419 as S


def test_reader():
    rng = np.random.default_rng(419)
    x = rng.normal(size=(2, 90, 512))
    rep = ("code", 512, None, x[:, :60], x[:, 60:])
    rows = np.r_[0:50, 60:90]
    sham = S.shuffled(rep, rows)
    assert np.array_equal(x[:, 50:60], sham[3][:, 50:60])
    assert np.array_equal(np.sort(x[:, rows], axis=1), np.sort(np.concatenate(sham[3:], axis=1)[:, rows], axis=1))
    assert not np.array_equal(x[:, :50], sham[3][:, :50])
    y = x[0, rows, :3]
    scores, boot = S.read("trial", rep, rows, y)
    assert scores.shape == (2, 3) and boot.shape == (1000, 3)


def test_summary():
    d = json.loads((S.ROOT / "design.json").read_text())
    x = np.repeat([.01, .02, .03], 64)
    fake = {}
    for k in [*d["models"], "shuffled"]:
        val = x * 0 if k == "shuffled" else x * [1, 2, 4, 6][S.ARMS.index(k.split("_")[0])]
        fake[k] = np.stack([val - .01, val + .01]), np.broadcast_to(val, (1000, 192))
    out = S.summary(fake, d)
    assert out["shuffled"] == 0
    for i, g in enumerate(("faint", "middle", "strong", "all")):
        row = out["groups"][g]
        base = [.01, .02, .03, .02][i]
        np.testing.assert_allclose(list(row["seed42"].values()), np.array([1, 2, 4, 6]) * base)
        for gap, n in zip(row["gaps"].values(), [1, 2, 3, 4, 1]):
            assert gap["positive"] == (192 if i == 3 else 64)
            np.testing.assert_allclose([gap["gap"], gap["lo"], gap["hi"]], base * n)


if __name__ == "__main__":
    test_summary()
    test_reader()
    print("Summary, shuffle and reader checks passed")
