"""Stage 478 (RULES.md): from differences to words. Imported by the scorer.   python words478.py    tests the words

A difference d: (mean, low, high, [three copies])."""

NEAR, READS, LOOK = .03, .015, .05


def agrees(d):
    """Question 1: repaired and cleaned, minus the usual network as it is."""
    mean, low, high, copies = d
    if low > -NEAR:
        return "KEPT"
    return "LOWER" if mean <= -NEAR and high < 0 and max(copies) < 0 else "CAN'T TELL"


def raised(d):
    """Question 2: the same network, cleaned minus as it is."""
    mean, low, high, copies = d
    if mean >= NEAR and low > 0 and min(copies) > 0:
        return "RAISES IT"
    if mean <= -NEAR and high < 0 and max(copies) < 0:
        return "LOWERS IT"
    return "ABOUT THE SAME" if -NEAR < low and high < NEAR else "CAN'T TELL"


def both(agreement, reading, brightness, position):
    """Question 3; position: (this code's mean, the usual network's). Returns the word and what failed or is open."""
    a = agrees(agreement)
    b = reading[0] >= READS and reading[1] > 0 and min(reading[3]) > 0
    c = brightness[0] <= -LOOK and brightness[2] < 0 and max(brightness[3]) < 0 and position[0] <= position[1]
    fails = [n for n, bad in (("agreement", a == "LOWER"), ("reading", reading[0] < READS and reading[2] < 2 * READS), ("look", brightness[0] > -LOOK and brightness[1] > -LOOK)) if bad]
    open_ = [n for n, good in (("agreement", a == "KEPT"), ("reading", b), ("look", c)) if not good and n not in fails]
    return ("NO" if fails else "CAN'T TELL" if open_ else "YES"), fails or open_


def test():
    same = lambda m, half=.01: (m, m - half, m + half, [m - .003, m, m + .003])
    assert [agrees(same(x)) for x in (0, .1, -.015, -.25)] == ["KEPT", "KEPT", "KEPT", "LOWER"]
    assert agrees(same(-.028)) == "CAN'T TELL" and agrees((-.05, -.11, .01, [-.05] * 3)) == "CAN'T TELL" and agrees((-.05, -.06, -.04, [-.1, -.1, .05])) == "CAN'T TELL"
    assert [raised(same(x)) for x in (0, .01, .05, -.05, .028)] == ["ABOUT THE SAME", "ABOUT THE SAME", "RAISES IT", "LOWERS IT", "CAN'T TELL"]
    ok = dict(agreement=same(.035), reading=same(.037), brightness=same(-.5), position=(.0, .26))
    assert both(**ok) == ("YES", [])
    assert both(**ok | {"agreement": same(-.25)}) == ("NO", ["agreement"])
    assert both(**ok | {"reading": same(.004)}) == ("NO", ["reading"])
    assert both(**ok | {"reading": (.014, -.01, .038, [.01, .01, .02])}) == ("CAN'T TELL", ["reading"])
    assert both(**ok | {"brightness": same(.1)}) == ("NO", ["look"])
    assert both(**ok | {"position": (.4, .26)}) == ("CAN'T TELL", ["look"])
    import random
    rng = random.Random(478)
    for _ in range(20000):   # every outcome gets exactly one word, and YES and NO never both apply
        d = [(lambda m, h: (m, m - h, m + h, [m + rng.gauss(0, h / 2) for _ in range(3)]))(rng.uniform(-.4, .4) * rng.choice((.1, 1)), rng.uniform(.002, .06)) for _ in range(3)]
        assert agrees(d[0]) in ("KEPT", "LOWER", "CAN'T TELL") and raised(d[0]) in ("RAISES IT", "LOWERS IT", "ABOUT THE SAME", "CAN'T TELL")
        word, why = both(*d, (rng.random(), rng.random()))
        assert (word == "YES") == (not why)
    print("WORDS TESTED")


if __name__ == "__main__":
    test()
