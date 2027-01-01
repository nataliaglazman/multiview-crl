"""Stage 335's rules as functions (NOTES.md; written 24 Dec 2026 before any scan or run of this stage). No code is read here.

An arm: W the whole brain, R region g01. Its count: how many of its codes hold the spot at 50,000 steps. Its climb: stage 326's climbing()
(the median read rises by .05 or more from step 40,000 to 50,000)."""

LEARNED, NOT, MORE, SOME = "learned", "not learned", "not decided: five more seeds", "learned in some seeds"
WORDS = {
    (LEARNED, LEARNED): "Stronger features keep a faint one out. That is why the whole-brain code loses it.",
    (NOT, LEARNED): "Stronger features keep it out in the region. In the whole brain it is also too small a part of the scan. A region helps in both ways.",
    (LEARNED, NOT): "Stronger features keep it out of the whole-brain code. Region g01 has another reason, not known.",
    (NOT, NOT): "The idea is wrong and is dropped.",
}


def arm(count, n, climbs):
    if n not in (5, 10) or not 0 <= count <= n:
        raise ValueError(f"{count} of {n} codes")
    if count >= (4 if n == 5 else 8):
        return LEARNED
    if count <= (1 if n == 5 else 2) and not climbs:
        return NOT
    return MORE if n == 5 else SOME


def words(whole, region):
    """The two arms' words -> the sentence, or why there is none."""
    return WORDS.get((whole, region), f"no sentence yet (whole brain: {whole}; region g01: {region})")


if __name__ == "__main__":
    assert [arm(k, 5, False) for k in range(6)] == [NOT, NOT, MORE, MORE, LEARNED, LEARNED]
    assert [arm(k, 5, True) for k in range(6)] == [MORE] * 4 + [LEARNED] * 2
    assert [arm(k, 10, False) for k in range(11)] == [NOT] * 3 + [SOME] * 5 + [LEARNED] * 3
    assert arm(0, 10, True) == SOME and len(set(WORDS.values())) == 4
    assert words(arm(0, 5, False), arm(5, 5, False)) == WORDS[NOT, LEARNED] and words(MORE, NOT).startswith("no sentence yet")
    print("stage 335's rules: pass")
