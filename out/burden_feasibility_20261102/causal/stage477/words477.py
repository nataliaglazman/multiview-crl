"""Stage 477 (RULES.md): from readings to words. Imported by the scorer.   python words477.py    tests the words on made-up outcomes (some seconds)

A reading: (3 copies, 1 + draws of people), the first column on the people as they are."""
import numpy as np
from scipy import stats

LINE, HELD, GO_ON, PEOPLE = .10, .40, .30, 431


def cell(arm, usual):
    """One arm, one scan type, against the usual networks of the same seeds. Readings below 0 count as 0. Interval as in stage 364."""
    arm, usual = np.maximum(arm, 0), np.maximum(usual, 0)
    pairs = arm - usual
    each, whole = pairs[:, 0], pairs.mean(0)
    gain, people, luck = float(whole[0]), float(whole[1:].var(ddof=1)), float(each.var(ddof=1)) / len(each)
    v = people + luck
    half = 0.0 if v == 0 else float(stats.t.ppf(.975, v**2 / (people**2 / (PEOPLE - 1) + luck**2 / (len(each) - 1)))) * v**.5
    low, high = gain - half, gain + half
    if gain >= LINE and low > 0 and (each > 0).all():
        word = "BROUGHT BACK" if (arm[:, 0] >= HELD).all() else "PARTLY"
    else:
        word = "NO GAIN THAT COUNTS" if high < LINE else "CAN'T TELL"
    return {"word": word, "gain": gain, "low": low, "high": high, "copies": each.tolist(), "reads": float(arm[:, 0].mean())}


def arm(t1, flair):
    """The two cells' words -> the arm's."""
    words = (t1, flair)
    back = [v for v, w in zip(("T1", "FLAIR"), words) if w == "BROUGHT BACK"]
    if len(back) == 2:
        return "BRINGS THE FACTOR BACK"
    if back:
        return f"FROM ONE SCAN TYPE ONLY ({back[0]})"
    if "PARTLY" in words:
        return "IN PART"
    return "DOES NOT" if words == ("NO GAIN THAT COUNTS",) * 2 else "CAN'T TELL"


def go_on(t1, flair):
    """Arm C: seeds 2 and 3 are trained only if the first copy reads this much from both scans."""
    return min(t1, flair) >= GO_ON


def test():
    rng = np.random.default_rng(477)

    def made(level, seeds=.028, people=.022, draws=200):
        """Three copies at this level, with stage 364's noise: the paired gaps of three seeds spread by .040, the draws of people move their mean by .031 (all copies alike)."""
        x = level + rng.normal(0, seeds, 3) + rng.normal(0, people)
        return x[:, None] + np.hstack([[0.0], rng.normal(0, people, draws)])

    flat = lambda *x: np.repeat(np.array(x, float)[:, None], 11, 1)
    usual_t1, usual_flair = flat(-.10, -.07, -.13), flat(.32, .27, .33)
    assert cell(flat(.45, .47, .44), usual_t1)["word"] == "BROUGHT BACK"
    assert cell(flat(.45, .47, .39), usual_t1)["word"] == "PARTLY"
    assert cell(flat(.02, .01, .03), usual_t1)["word"] == "NO GAIN THAT COUNTS"        # -.10 to .02 is not a gain
    assert cell(flat(.60, .62, .58), usual_flair)["word"] == "BROUGHT BACK"
    assert cell(flat(.33, .29, .31), usual_flair)["word"] == "NO GAIN THAT COUNTS"
    assert cell(flat(.70, .26, .55), usual_flair)["word"] == "CAN'T TELL"
    B, P, N, C = "BROUGHT BACK", "PARTLY", "NO GAIN THAT COUNTS", "CAN'T TELL"
    table = {(B, B): "BRINGS THE FACTOR BACK", (N, B): "FROM ONE SCAN TYPE ONLY (FLAIR)", (B, C): "FROM ONE SCAN TYPE ONLY (T1)", (N, P): "IN PART", (P, C): "IN PART", (N, N): "DOES NOT", (N, C): "CAN'T TELL", (C, C): "CAN'T TELL"}
    assert all(arm(*k) == v for k, v in table.items()) and all(isinstance(arm(a, b), str) for a in (B, P, N, C) for b in (B, P, N, C))
    assert go_on(.31, .8) and not go_on(.29, .8)
    count = lambda level, usual, n=1500: {w: round(x / n, 3) for w, x in zip(*np.unique([cell(made(level), made(usual))["word"] for _ in range(n)], return_counts=True))}
    for name, level, usual in (("no gain, FLAIR", .30, .30), ("no gain, T1", -.10, -.10), (".30 to .40", .40, .30), (".30 to .45", .45, .30), (".30 to .50", .50, .30), ("T1 to .47", .47, -.10)):
        print(f"{name:16s}", count(level, usual))
    print("WORDS TESTED")


if __name__ == "__main__":
    test()
