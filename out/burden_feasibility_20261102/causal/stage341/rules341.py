"""Stage 341's rules as functions (NOTES.md). A read is an array code x look of one factor's own part (R2)."""
import numpy as np

HOLD, TWIN, CLIMB = .40, .60, .05
STRENGTHS = ("10", "05", "02")   # from strong to faint


def held(reads):
    return int((np.asarray(reads).min(1) >= HOLD).sum())


def median(reads):
    return float(np.median(np.asarray(reads).min(1)))


def setting(by_step, twins, n=10):
    """Rule 1. by_step: step -> reads of the ten codes; twins: reads of the three twins at 50,000 steps. -> (word, count, length)"""
    assert all(np.shape(r) == (n, 2) for r in by_step.values()) and np.shape(twins)[1] == 2
    end = max(by_step)
    lengths = [s for s in (20000, 50000, 100000) if s in by_step]
    assert end in (50000, 100000) and lengths[:2] == [20000, 50000]
    late = {50000: 40000, 100000: 80000}[end]
    counts = {s: held(by_step[s]) for s in lengths}
    length = max(lengths, key=lambda s: (counts[s], s))
    count = counts[length]
    if np.median(twins, axis=0).min() < TWIN:
        word = "no word"
    elif count >= 8:
        word = "held"
    elif median(by_step[end]) - median(by_step[late]) >= CLIMB - 1e-9:
        word = "still climbing"
    else:
        word = "in part" if count >= 3 else "missed"
    return word, count, length


def outside(words):
    """Rule 2. words: strength ("full", "10", "05", "02") -> word. -> (word, the highest strength at which it is missed)"""
    if words["full"] == "held":
        for s in STRENGTHS:
            if words[s] == "missed":
                return "missed outside our simulator", s
    return "not shown", None


def compare(there, full):
    """Rule 3. The autoencoder's words at the strength of rule 2 and at full strength."""
    if there == "held" and full == "held":
        return "missing it is specific to contrastive training, on these scenes"
    if there == "missed":
        return "both kinds of training miss it" if full == "held" else "the autoencoder does not learn this factor at this width; faintness is not shown to be the cause"
    return "not settled"
