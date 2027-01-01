"""Stage 479 (RULES.md): from differences to words. Imported by the scorer.   python words479.py    tests the words

A difference d: (mean, low, high, [three copies])."""

LINE, COST, LOW, LOOK = .015, .010, .015, .05


def holds(d):
    """Question 1."""
    mean, low, high, copies = d
    if low > 0 and min(copies) > 0:
        return "HOLDS" if mean >= LINE else "HOLDS, BUT SMALL"
    return "DOES NOT HOLD" if high < LINE else "CAN'T TELL"


def lost(d):
    """Question 2."""
    mean, low, high, _ = d
    if mean > -COST and low > -LOW:
        return "NOTHING LOST"
    return "COSTS READING" if mean <= -COST and high < 0 else "CAN'T TELL"


def out(brightness, position):
    """Question 3; position: (LD after NP, the usual network as it is), means."""
    mean, low, high, copies = brightness
    if mean <= -LOOK and high < 0 and max(copies) < 0 and position[0] <= position[1]:
        return "OUT"
    return "NOT OUT" if mean > -LOOK and low > -LOOK else "CAN'T TELL"


def repair(q1, q2, q3):
    return "THE REPAIR HOLDS IN OTHER STUDIES" if (q1, q2, q3) == ("HOLDS", "NOTHING LOST", "OUT") else "TOLD QUESTION BY QUESTION"


def lead(d):
    """Question 4, stage 469's words."""
    mean, low, high, copies = d
    if low > 0 and min(copies) > 0:
        return "LEAD" if mean >= LINE else "SMALL LEAD"
    if high < 0 and max(copies) < 0:
        return "THE AUTOENCODER IS AHEAD: " + ("LEAD" if -mean >= LINE else "SMALL LEAD")
    return "LEVEL" if low <= 0 <= high and -LINE <= low and high <= LINE else "CAN'T TELL"


def in_each_study(intervals):
    """Question 1's difference in each of the four studies: (mean, low, high)."""
    return len(intervals) == 4 and all(low > 0 for _, low, _ in intervals)


def test():
    d = lambda m, half=.004: (m, m - half, m + half, [m - .001, m, m + .001])
    assert [holds(d(x)) for x in (.055, .010, .002, -.02)] == ["HOLDS", "HOLDS, BUT SMALL", "DOES NOT HOLD", "DOES NOT HOLD"]
    assert holds((.02, -.01, .05, [.02] * 3)) == "CAN'T TELL" and holds((.02, .01, .03, [.05, .02, -.01])) == "CAN'T TELL"
    assert [lost(d(x)) for x in (-.002, .003, -.012, -.03)] == ["NOTHING LOST", "NOTHING LOST", "COSTS READING", "COSTS READING"]
    assert lost((-.008, -.018, .002, [])) == "CAN'T TELL"
    assert [out(d(x), (.0, .26)) for x in (-.5, -.01, .1)] == ["OUT", "NOT OUT", "NOT OUT"]
    assert out(d(-.5), (.3, .26)) == "CAN'T TELL" and out((-.04, -.09, .01, [-.04] * 3), (.0, .26)) == "CAN'T TELL"
    assert repair("HOLDS", "NOTHING LOST", "OUT").startswith("THE REPAIR HOLDS") and repair("HOLDS, BUT SMALL", "NOTHING LOST", "OUT").startswith("TOLD")
    assert [lead(d(x)) for x in (.02, .006, .001, -.006, -.02)] == ["LEAD", "SMALL LEAD", "LEVEL", "THE AUTOENCODER IS AHEAD: SMALL LEAD", "THE AUTOENCODER IS AHEAD: LEAD"]
    assert lead((.001, -.03, .03, [0, 0, 0])) == "CAN'T TELL"
    assert in_each_study([(.05, .03, .07)] * 4) and not in_each_study([(.05, .03, .07)] * 3 + [(.02, -.01, .05)])
    # known differences of stages 460 and 469 get the words that those stages gave
    assert lead((.0238, .0205, .0271, [.0243, .0222, .0249])) == "LEAD" and lead((.0033, .0017, .0051, [.0028, .0036, .0036])) == "SMALL LEAD" and lead((-.0025, -.0070, .0017, [-.0058, -.0018, .0001])) == "LEVEL"
    print("WORDS TESTED")


if __name__ == "__main__":
    test()
