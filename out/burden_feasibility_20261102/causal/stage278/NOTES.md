# Stage 278: which own part does an incomplete code lose, and does it follow the part's image effect?

Rules written 20 Dec 2026 at 18:15, before any of this stage's results (desktop session 59d6bc17). No training.
The user: "let's do both. i want to find a more general rule for when these features disappear and show that it can
happen to any localised feature". "Both" is this tally and stage 279's new banks.

## Why

- The paper says a matched-width code loses one own-part direction. Nearly every example named so far is lesion
  burden. One generator with one weakest factor cannot tell a generic failure ("the weakest shared feature, whatever
  it is") from a specific one ("this bank's lesion").
- This stage counts what was lost in the codes that already exist, and measures one candidate for "weakest": how much
  of the image each own part moves. Stage 279 then changes which feature is weakest and trains.

## Terms

- **Own part:** the variation of a factor that its causes do not explain (its own noise in the bank's causal model).
- **Complete:** stage 96's rule. Kernel ridge reads the seven own parts from the code on the 1,000 test subjects
  (5 folds; penalty and width chosen inside each fold). The least-recovered direction of the seven and the worst
  direction of the ventricle–burden plane must each reach .40, in both views.
- **Lost direction:** the least-recovered direction of the seven own parts in one view. Its **share** on an own part
  is that part's squared weight in the direction (the shares sum to 1). A code's share is the mean of its two views.
- **Deficit:** how far a code's kernel R² for one own part falls below the mean of the complete codes of its
  reference group.
- **Image effect** of an own part: the summed squared change of a subject's scan when that part alone moves by one
  of its own standard deviations, every random draw unchanged.

## Known before these rules

- Stage 250's `describe.txt`, read today: the per-part kernel R² of the recipe's ten 8-unit codes on 2,000 subjects
  and the ten on 20,000 (seeds 6–15). On 20,000 subjects burden is the weakest part in five failures and sulcal in
  one. On 2,000 burden is the weakest in all four, with ventricle, left–right or sulcal also down.
- Archive items 46 and 58 (seed 42 loses the ventricle–burden plane; seed 4 a mix of sulcal, left–right, thickness
  and temporal), finding 4 (seed 4's gap settles on left–right), stage 87 (sections bank at 9 units: burden weakest
  in three, sulcal in two).
- So part A is mostly a description: the shares and deficits are new, the weakest parts of 20 codes are not.
- Nothing of part B is known. No image effect has been measured.

## Part A: the tally

- **Codes.** Stage 116's fourteen groups (114 codes; `causal/stage116/*.json` gives each code's bundle and its stored
  kernel values) and stage 250's ten 8-unit codes on 20,000 subjects (`causal/stage250/a.json`, keys `n20k_s*`).
- **Readout.** Stage 96's kernel readout exactly (`nonlinear_complete.GRID`, `own_directions.FOLDS`), with the
  predictions kept, so each code gives per view: R² per own part, the spectrum, and the lost direction's shares.
- **Gate G1.** Every code's last value and ventricle–burden value repeat the stored ones within 1e-6, and so does its
  complete / incomplete verdict. Otherwise stop.
- **Primary set:** incomplete codes trained with code batches at the matched width on the main bank: groups
  `main8recipe`, `main8aninfonce`, `main8euc` and `n20k` (16 incomplete codes by the stored verdicts).
- **Words per incomplete code.** "Loses mainly X" when X's share is at least .50. Otherwise "a mix", naming every
  part with a share of at least .25.
- **Reference groups for the deficits.** The complete codes of `main8recipe` for every 8-unit main-bank group; of
  `main10` for `mainuni10`; of `quarter10` and `quarter11` for the three sections-bank groups. The drawn bank has no
  complete code, so its codes get shares only.
- **Rule T1 (primary set).** Count the incomplete codes that do not lose mainly burden (another part at .50 or more,
  or a mix).
  - 4 or more of the 16: **not one factor.**
  - 1 or none: **one factor (burden).**
  - 2 or 3: unresolved.
- **Described:** the same count in every other group; each own part's mean share and mean deficit per group; how
  many directions each code has below .40; the pairs of parts that go down together.
- **Expectation, written before the run:** not one factor, narrowly (4–6 of 16): the 20,000-subject failures lose
  mainly burden, the 2,000-subject ones are mixes. In the plain-InfoNCE groups several parts are down at once.

## Part B: the image effect of each own part

- **Renderer.** The main bank's own (`bank.py --causal --field off --lesion-position fixed --t1-values 0.4`), built as
  `bank.chunk` builds it. The first 120 test subjects.
- **Move.** One own part at a time moves by plus and by minus half its own standard deviation: 0.5 for the roots
  (brain, left–right), 0.2 for the five children (their own noise is 0.4 × a standard normal). The move is added to
  that factor's latent just before the renderer draws the anatomy, so the factor's children do not move and no random
  draw changes.
- **Measures, per own part and view (T1 at lesion value 0.4, FLAIR), over the scan as the bank stores it:**
  - E, the image effect: the mean over subjects of the summed squared difference between the plus and minus scans.
  - N, the extent: the participation ratio of the squared difference, (Σd²)² / Σd⁴, in voxels; median over subjects.
  - A part's E and N are the smaller of its two views' values.
- **Gate G2.** With a move of zero the two scans are identical (E exactly 0), so the difference holds no redrawn
  noise. A subject whose latents change under a move (the generator redrew it because its lesion no longer fits) is
  dropped for that part; at least 100 subjects must remain for every part.
- **Rule T2a.** Burden has the smallest E of the seven: **burden is the weakest by image effect.** Otherwise the
  image-effect account fails at its first step, and stage 279 needs another measure of strength.
- **Rule T2b.** Over the seven own parts, the rank correlation between E and the parts' mean deficit in the primary
  set's incomplete codes (larger deficit, smaller E).
  - −.70 or below: **loss follows image effect.**
  - above −.30: **it does not.**
  - between: unresolved. Seven points give this little power: −.70 has a one-sided p of about .04.
- **Described:** N for each part, and whether the parts with small N (local features) are the ones lost; E against
  the complete codes' mean R² per part; the ratio of burden's E to the next smallest.
- **Expectation:** T2a holds, burden's E several times below the next part's. T2b: loss follows image effect or
  unresolved. Burden, the ventricle and the temporal region have the smallest N.

## Plain explanations to keep in view

- Burden is always the least-read part, in complete codes too (about .65 against .8–.99 for the others). So "the
  weakest part" by R² alone names burden in every code. The deficit and the lost direction's shares are the measures
  that do not have this bias.
- A mix can be one direction lost that happens to lie between two parts, not two parts lost.
- Seven parts in one generator stay seven points. Part B can only say whether the image effect is a usable measure
  for stage 279, not prove a rule.

## Readings (20 Dec, 18:33; the tally ran 18:16–18:24, the image effect 18:28–18:30; the rules above were not changed)

### Part A: what the incomplete codes lost

- **Gate G1 passes.** All 124 codes repeat their stored last and pair values (largest gap 1.8e-12) and verdicts.
- **Rule T1: not one factor**, as expected and as narrowly: 6 of the 16 primary incomplete codes do not lose mainly
  burden's own part.
  - Read plainly, burden is still in almost every one. It takes the largest share of the lost direction in 14 of 16
    and at least .42 in 15 of 16. Four of the six are mixes with burden at .47–.49.
  - Two codes lose mainly something else, both sulcal's own part: `n20k_s11` (sulcal .50, burden .42) and
    `main8euc_s10` (sulcal .44, thickness .19, temporal .17, burden .13), the one code that fails without burden.
  - Mean share over the 16: burden .63, sulcal .15, ventricle .13, every other part .03 or less.
  - Mean deficit: burden .30, sulcal .13, ventricle .09, thickness .04, temporal .04, left–right .03, brain .00.
- **Three parts are ever lost, not one and not seven** (described; all 70 incomplete codes, every bank and recipe).
  - The largest share is burden's in 41 codes, sulcal's in 19 and the ventricle's in 10. It is never brain's,
    thickness's, temporal's or left–right's.
  - The largest share each part takes in any code: burden .98, sulcal .75, ventricle .52; thickness .30,
    left–right .20, temporal .18, brain .02.
- **Which of the three depends on the setting** (described).
  - Plain InfoNCE without code batches, 8 units (20 codes, all incomplete): the ventricle's mean share is .31–.40
    beside burden's .44–.48; 12 mixes, 7 mainly burden, 1 mainly ventricle.
  - Drawn bank, where the lesion's place is drawn per subject (19 codes, all incomplete): mainly sulcal in 12,
    mainly burden in 2, a mix in 5.
  - 20,000 training subjects: the cleanest loss. Burden's share is .74–.98 in five of six, and no other part has a
    deficit except sulcal (.11).

### Part B: image effect

- **Gate G2 passes.** A move of zero changes no voxel. 117–120 of 120 subjects kept per part (three redrawn under
  brain's and the ventricle's moves, one under left–right's).
  - A first try on four subjects dropped one subject for every part: the dataset remembers a redraw, so one part's
    redraw carried over to the next. `effect.py` now restores the remembered draw before every move. This was fixed
    before the 120-subject run.
- **E per own part (T1 / FLAIR; the part's value is the smaller):** burden 0.89 / 2.21, sulcal 26.5 / 102.0,
  ventricle 102.0 / 29.2, temporal 110.3 / 90.9, thickness 598 / 514, left–right 1,384 / 1,649, brain 3,331 / 3,941.
- **Rule T2a: burden is the weakest by image effect**, 30 times below the next part (expected "several times").
- **Rule T2b: loss follows image effect.** Rank correlation between E and the mean deficit −.96 (seven points).
  The order by E is burden, sulcal, ventricle, temporal, thickness, left–right, brain; the order by deficit is the
  same but for a tie between temporal and thickness.
- **Described.**
  - The three parts that ever take the largest share of a lost direction are the three with the smallest E.
  - Complete codes read the small-effect parts worse too: E against their mean R² per part, rank correlation +.89.
  - Extent N in voxels (smaller view): burden 208, ventricle 720, temporal 751, thickness 3,490, sulcal 3,734,
    left–right 7,287, brain 14,232. Its rank correlation with the deficit is −.75, weaker than E's. The two parts
    that separate the measures: sulcal is spread over 3,700 voxels and is the second most lost; temporal covers 750
    voxels and is held. So the expectation that the temporal region would be among the least extended was right, and
    it does not matter.

### What the stage says

- The loss is not specific to burden: the sulcal part and the ventricle's part are lost too, and which one depends
  on the bank and the recipe.
- A candidate rule, for stage 279 to test: **at the matched width the part left out is the one whose own noise
  changes the scan least (smallest E). How local the feature is does not decide it.** Local features are lost because
  a small region usually means a small change.
- What this stage cannot say. It is seven points in one generator, and E was not varied: burden differs from the
  other parts in more than E (one small sphere inside white matter, darker than it in T1 and brighter in FLAIR). Stage 279 varies E on other
  parts with the latents and the graph unchanged.

## Files

`tally.py` (part A), `effect.py` (part B; stage 279 reuses it to size its banks), `test_tally.py`, `test_effect.py`,
`tally.json`, `tally.txt`, `effect.json`, `effect.txt`, `logs/`.
