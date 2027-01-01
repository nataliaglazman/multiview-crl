"""Stage 326's rules as functions (causal/stage326/NOTES.md, written before any result). No code is read here.

A "read" is a pair: one factor's own part from one code, R2 from T1 and from FLAIR. A code holds the factor when the lower of
the two is .40 or more. KINDS: the batches, "alike" (31 most similar people) or "random".

Changed on 23 Dec, 12:05 (NOTES.md, "The training length changed"): the test's runs train for 50,000 steps and are read at 20,000 and at
50,000. best_length() picks the length that counts, climbing() says whether a feature is on its way, and the rules take "climbs": kind
of batches -> climbing or not. Without "climbs" they are the rules as first written (the pilot at 40% was read with those)."""

HOLD, LOSS, KINDS = 0.40, 0.60, ("alike", "random")
LOST, NOT_LOST = "lost", "not lost"
BACK, NOT_BACK, MORE_SEEDS, SOME = "given back", "not given back", "not decided yet", "given back in some seeds"
REGIONS, UNITS, UNSETTLED = "it is the regions", "the units do it, not the regions", "not settled"
UNREAD = "not read"
LENGTHS, LATE, CLIMB = (20000, 50000), 40000, 0.05
CLIMBING = "still climbing at 50,000 steps"
NEAR = 0.25
STOP, FOLLOW = "the spot is not given back: the other 14 regions are not trained for it", "the other 14 regions follow"
ANSWERS = {
    (True, True): "Regions fixed in advance give back faint features, small or widespread. The general story stands.",
    (True, False): "Regions give back small features in one place. Faint widespread ones stay lost, and the paper says so.",
    (False, True): "Regions help with widespread features. A small one needs a region placed on it (stage 302).",
    (False, False): "Fixed regions do not give lost features back. Only a region placed on the feature is shown to help.",
}


def held(reads):
    return sum(min(pair) >= HOLD for pair in reads)


def pilot(count, n=5):
    if n != 5:
        return f"not read: {n} of 5 codes"
    return "the strength stays" if count <= 1 else "too strong: the pilot is repeated at the next lower strength"


def best_length(by_length):
    """by_length: steps -> how many codes hold the feature. The length that counts: more codes; a tie goes to the longer."""
    if set(by_length) != set(LENGTHS):
        raise ValueError(f"read at {sorted(by_length)}, not at {LENGTHS}")
    return max(LENGTHS, key=lambda s: (by_length[s], s))


def climbing(late, end):
    """late, end: every code's read (the lower of T1 and FLAIR) at 40,000 and at 50,000 steps, the same codes in the same order."""
    if len(late) != len(end) or not end:
        raise ValueError("the two steps need the same codes")
    middle = lambda x: (sorted(x)[(len(x) - 1) // 2] + sorted(x)[len(x) // 2]) / 2
    return middle(end) - middle(late) >= CLIMB - 1e-9


def pilot_early(count, n=5):
    """The pilot below 40%, at step 20,000: how many of five codes hold sulcal width."""
    if n != 5:
        return f"not read: {n} of 5 codes"
    return "too strong: the runs are stopped, the next lower strength follows" if count >= 2 else "go on to 50,000 steps"


def missed(by_length, climbs, n=5):
    """The pilot at its end, one feature: do the whole-brain codes still miss it?"""
    if n != 5:
        return f"not read: {n} of 5 codes"
    if by_length[best_length(by_length)] >= 2:
        return "learned"
    return CLIMBING if climbs else "missed"


def pilot_end(sulcal, spot):
    """The two words of missed() -> (may the test start?, the pilot's rule in words)."""
    if "not read" in sulcal or "not read" in spot:
        return False, UNREAD
    first = "the strength stays" if sulcal == "missed" else f"sulcal width is {sulcal}: the next lower strength follows (below 10%: the spot alone)"
    second = "the spot is still missed" if spot == "missed" else f"the spot is {spot}: the region runs wait for the user"
    return sulcal == spot == "missed", f"{first}; {second}"


def rule1(counts, n=10, climbs=()):
    """counts: kind -> how many of the n whole-brain codes hold the feature; climbs: kind -> climbing()."""
    if n != 10 or set(counts) != set(KINDS):
        return UNREAD
    if max(counts.values()) > 2:
        return NOT_LOST
    return CLIMBING if any(climbs[k] for k in climbs) else LOST


def better(counts, medians=None):
    """The kind that holds the feature in more seeds; a tie goes to look-alike batches."""
    return max(KINDS, key=lambda k: (counts.get(k, -1), k == "alike"))


def rule2(counts, n=5, climbs=()):
    """counts: kind -> how many of n regional codes hold it (kinds that were not trained are left out); climbs: kind -> climbing()."""
    if not counts:
        return UNREAD
    most, rising = max(counts.values()), any(climbs[k] for k in climbs if k in counts)
    if n == 5:
        if most >= 4:
            return BACK
        return (CLIMBING if rising else NOT_BACK) if most <= 1 and len(counts) == 2 else MORE_SEEDS
    if n == 10:
        return BACK if most >= 8 else ((CLIMBING if rising else NOT_BACK) if most <= 2 else SOME)
    return UNREAD


def rule3(counts, n=5, climbs=()):
    """counts: kind -> how many of 5 wide whole-brain codes hold it, each code's better reading; climbs: kind -> climbing()."""
    if n != 5 or set(counts) != set(KINDS):
        return UNREAD
    most = max(counts.values())
    if most <= 1:
        return CLIMBING if any(climbs[k] for k in climbs) else REGIONS
    return UNITS if most >= 4 else UNSETTLED


def feature(whole, regional, wide, untrained, estimate=None, climbs=None):
    """One feature's verdicts. untrained: the highest lower-view read of any untrained regional or wide code; estimate: rule 4's
    word, or None; climbs: "whole", "regions", "wide" -> kind -> climbing(). Returns the words, and in "counts as given back" what
    the answer table uses (None: it fills no row)."""
    up = {arm: (climbs or {}).get(arm, {}) for arm in ("whole", "regions", "wide")}
    out = {"rule 1": rule1(whole, climbs=up["whole"]), "rule 2": UNREAD, "rule 3": UNREAD, "rule 4": UNREAD, "counts as given back": None}
    if out["rule 1"] != LOST:
        return out
    if untrained >= HOLD:
        out["rule 2"] = f"{UNREAD}: an untrained code reads {untrained:.2f}"
        return out
    out["rule 2"] = rule2(regional, climbs=up["regions"])
    if out["rule 2"] == NOT_BACK:
        out["counts as given back"] = False
    if out["rule 2"] == BACK:
        out["rule 3"], out["rule 4"] = rule3(wide, climbs=up["wide"]), estimate or UNREAD
        if out["rule 3"] == REGIONS:
            out["counts as given back"] = True
        elif out["rule 3"] == UNITS:
            out["counts as given back"] = False
    return out


def answer(spot, sulcal, kinds=None):
    """The row of the notes' table, from the two features' verdicts; kinds: feature -> the kind of batches that gave it back."""
    pair = spot["counts as given back"], sulcal["counts as given back"]
    if None in pair:
        why = [f"{n}: {v['rule 1']}, {v['rule 2']}, {v['rule 3']}" for n, v in (("the spot", spot), ("sulcal width", sulcal)) if v["counts as given back"] is None]
        return "no row of the table is filled (" + "; ".join(why) + ")"
    text = ANSWERS[pair]
    if all(pair) and kinds and kinds["spot"] != kinds["sulcal"]:
        text += " This needs each region trained with both kinds of batches."
    return text


def ruled_out(by_length, climbs):
    """The first part (NOTES.md, 23 Dec 20:28), one kind of batches: steps -> the five pairs' reads of the spot (g01 and g09 side by side, the
    lower view). Ruled out: at both lengths at most one pair reads .25 or more, and it is not climbing."""
    if set(by_length) != set(LENGTHS) or any(len(reads) != 5 for reads in by_length.values()):
        raise ValueError("five pairs at both lengths")
    return not climbs and all(sum(x >= NEAR for x in reads) <= 1 for reads in by_length.values())


def first_part(out, untrained):
    """out: kind of batches -> ruled_out() (a kind that did not train is left out); untrained: the highest read of an untrained pair."""
    if untrained >= HOLD or set(out) != set(KINDS):
        return UNREAD + (": an untrained pair holds the spot" if untrained >= HOLD else ": a kind of batches did not train")
    return STOP if all(out.values()) else FOLLOW


def trained(loss_pairs, brain_counts):
    """The gate "training worked", per kind of batches. loss_pairs: kind -> [(run, loss at step 50, at step 20,000)];
    brain_counts: kind -> regional codes of five that hold brain size's own part."""
    out = {}
    for kind in KINDS:
        slow = [run for run, first, last in loss_pairs[kind] if first is None or last is None or last > LOSS * first]
        out[kind] = {"passes": not slow and brain_counts[kind] >= 4, "runs": len(loss_pairs[kind]), "slow": slow, "brain": brain_counts[kind],
                     "highest": max((last / first for _, first, last in loss_pairs[kind] if first and last), default=None)}
    return out
