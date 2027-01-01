"""Stage 326, described only (NOTES.md, "A preview of rules 2 and 4", written before any of its numbers): what would the full test show for the
spot, going by the two region codes that exist? No rule is read here; the real 16-region codes need the other 14 regions.

pair      g01 and g09 of this stage (look-alike batches, 50,000 steps)
sixteen   the pair, and stage 300's codes for the other 14 regions as stand-ins: the same people, network, units and look-alike batches, but the
          main scans (sulcal width at full strength, no spot) and 20,000 steps

From the repository root:

    python causal/stage326/preview326.py reads                         own parts of both sets, and of ten whole-brain networks side by side
    python causal/stage326/preview326.py effect pair|sixteen WORKERS   rule 4's estimate with that set beside the whole-brain code

Writes to course/preview/."""

import json
import statistics
import sys

import numpy as np

import scorelong326 as L

Q, R, D, HERE = L.Q, L.R, L.D, L.HERE
TAG, OUT, END = "s326a40", L.HERE / "course" / "preview", L.STEPS


def load():
    """names, own parts, values, the reader of this stage's codes, seed -> stage 300's regional codes (views x people x 128)."""
    names, own, value = Q.people(D / f"bank_causal_nofield_fixedpos_{TAG}")
    main = {}
    for i, s in enumerate(L.FIVE):
        with np.load(D / f"causal/stage300/codes/er_s{166 + i}.npz") as b:
            main[s], zc = b["code_test"].astype(np.float64), b["zc_test"].astype(np.float64)
        here = np.load(D / f"bank_causal_nofield_fixedpos_{TAG}" / "test_zc.npy").astype(np.float64)
        assert np.array_equal(zc[:, :3], here[:, :3]), "other people"
    return names, own, value, L.Codes(HERE / "bundles", own, names), main


def parts(codes, main, s, v, which):
    """The regional codes of one seed and view, in the order g00 ... g15 (or g01, g09)."""
    mine = {g: codes(L.run_name(f"{TAG}_{g}", "alike", 8, s), END)[v] for g in L.PAIR}
    return [mine[g] if g in mine else main[s][v][:, 8 * k : 8 * k + 8] for k, g in enumerate(Q.REGIONS) if g in mine or which == "sixteen"]


def reads():
    import read326 as K

    names, own, _, codes, main = load()
    lines, got = [f"Stage 326, a preview on {TAG}, codes at {END:,} steps (own-part R2, lower of T1 and FLAIR; held: {R.HOLD:g} or more). No rule is read."], {}
    low = lambda blocks: np.minimum(*(K.read_gpu(np.hstack(b), own, [x.shape[1] for x in b]) for b in blocks))
    for which in ("pair", "sixteen"):
        got[which] = [low([parts(codes, main, s, v, which) for v in (0, 1)]) for s in L.FIVE]
        both = [low([[codes(L.run_name(TAG, "alike", 11, s), END)[v]] + parts(codes, main, s, v, which) for v in (0, 1)]) for s in L.FIVE]
        got[f"whole brain and {which}"] = both
    for kind in R.KINDS:
        got[f"ten whole-brain networks, {kind}"] = [low([[codes(L.run_name(TAG, kind, 11, s), END)[v] for s in Q.SEEDS["whole"]] for v in (0, 1)])]
    lines.append(f"  {'':34s}" + " ".join(f"{n[:9]:>9s}" for n in names) + "   (median of the codes, how many hold it)")
    for label, rows in got.items():
        lines.append(f"  {label:34s}" + " ".join(f"{statistics.median(r[i] for r in rows):5.2f} ({sum(r[i] >= R.HOLD for r in rows)})" for i in range(len(names)))
                     + f"   all eight held in {sum((r >= R.HOLD).all() for r in rows)} of {len(rows)}; the spot: " + L.spell(r[names.index('spot')] for r in rows))
    (OUT / "reads.txt").write_text("\n".join(lines) + "\n")
    (OUT / "reads.json").write_text(json.dumps({k: [r.tolist() for r in v] for k, v in got.items()}) + "\n")
    print("\n".join(lines))


def effect(which, workers):
    import effect326 as F
    import test302 as T302

    names, _, value, codes, main = load()
    cells = {(s, view): (codes(L.run_name(TAG, "alike", 11, s), END)[v], parts(codes, main, s, v, which)) for s in L.FIVE for v, view in enumerate(("T1", "FLAIR"))}
    got = F.run(value, names.index("spot"), cells, OUT / which, workers)
    lines = [f"Stage 326, a preview of the estimate for the spot: the whole-brain code (11 units, look-alike batches, {END:,} steps) with '{which}' beside it. Not rule 4's verdict.",
             f"  rule 4's wording for these numbers: {T302.r3_word(got)}"]
    for v, c in got["views"].items():
        b, d, x = c["bias"]["on"], c["joined"]["D"], c["shuffled"]["D"]
        lines.append(f"  {v}: bias with the whole-brain code {b['alone']:+.3f}, with the regions beside it {b['joined']:+.3f}, with their people shuffled {b['shuffled']:+.3f}, with the true feature {b['given']:+.3f}; "
                     f"removed of this feature's own bias {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}], shuffled {x[0]:+.3f} [{x[1]:+.3f}, {x[2]:+.3f}], the true feature {c['given']['D'][0]:+.3f}")
    true = got["true factors, all eight confound"]
    lines.append(f"  bias with all eight true factors {true['eight']:+.3f}, without the spot {true['seven']:+.3f}; stage 298's check passes: {got['gate']['passes']}")
    (OUT / f"effect_{which}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    reads() if sys.argv[1] == "reads" else effect(sys.argv[2], int(sys.argv[3]))
