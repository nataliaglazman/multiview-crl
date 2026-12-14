# Stage 178: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 178: without labels, which content does each GEO16 block hold alone, and which does it share with only one other block? (no training; rules written 10 Dec 20:35, before any of its code and before any of its results; the user asked "does this help us read different features from different parcels, agnostically?", then "let's do both" to this map and stage 179)

- **Why.**
  - Stage 172's D80 seed 166 holds every entry (57 of 57) at 40,000 and 80,000 steps, scored with labels. A user
    without labels gets 16 blocks of 8 units and no names.
  - Each block is a mixture, and global factors repeat across blocks. So "which block holds what" has to come from
    how the blocks relate to each other.
  - Stage 161 measured, without labels, how many dimensions one crop's image reads of another's across scans. This
    stage applies that measure to the trained blocks and asks two questions:
    - which content a block holds that no other block holds (its **own** content);
    - which content only one other block shares with it (an **exclusive pair**).
- **Truth, fixed now from stage 151's step A** (`geometric/step_a.json`, signatures at unique R² ≥ .10; used only to
  score). On the main bank, ventricle shows only in g09, and burden only in g09 and g10. Every other factor shows in
  7 or more parcels: brain and lr in 16, thickness and sulcal in 15, temporal in 8. So a correct label-free map has:
  - own content in g09 alone (ventricle's own part);
  - exactly one exclusive pair, g09–g10 (burden's own part).

  Every other block's content is held by other blocks too.
- **Inputs:** stage 172's exports on the 1,000 test subjects, which stage 172 makes in any case.
  - Main: D80 at 80,000 (`d80_sSEED_trained.npz`), seeds 166–170.
  - Described: D80 at 40,000 and B80 at 80,000. B80 does not hold g09–burden, so it is the control where the
    exclusive pair should weaken.
  - Each block's 8 units are whitened per view.
- **Measure (no labels):** stage 149's `read_subspace`, unchanged (kernel ridge, 5-fold cross-fitted), gives the
  held-out R² of every direction of a target block s read from a set P of blocks.
  - P is always taken from the **other scan** (T1 reads FLAIR and FLAIR reads T1, averaged over the two orders), so
    each view's own noise and style never count as shared.
  - **d(P → s)** is the number of s's directions read at R² ≥ .10 (as stage 161).
  - **Content:** c(s) = d({s} → s), the block read by its own other-scan copy.
  - **Own:** own(s) = c(s) − d(others → s), floored at 0, where "others" are the other 15 blocks.
  - **Exclusive:** for r ≠ s, x(r → s) = d(others → s) − d(others without r → s), floored at 0. The pair's count is
    min(x(r → s), x(s → r)).
  - **Null:** s's subjects permuted (seed 178). Any block or pair whose null count is above 0 is flagged, and a run
    with any flag is reported, not counted.
- **Check before any real result (a toy, on the PC).** There are 16 blocks of 8 units, two views with independent
  noise, and 1,000 subjects:
  - a factor in every block, and a second in 8 blocks;
  - a third factor in blocks 9 and 10 only, and a fourth in block 9 only;
  - non-linear mixing into each block, at five seeds.

  The measure must give own = {block 9} and exclusive = {9–10} in at least 4 of the 5 toy seeds. If it does not,
  nothing is scored until the measure is amended, with that amendment written here first.
- **Rule O178 (own content).** A run maps own content when g09 has own(g09) ≥ 1 and no other block has own ≥ 1.
  - 4 or 5 of 5 runs: **the label-free map finds the content only one parcel shows**;
  - 1 or fewer: **it does not**;
  - otherwise unresolved.
- **Rule X178 (exclusive pairs).** A run maps exclusive sharing when g09–g10 has a pair count ≥ 1 and no other pair
  does. The thresholds are O178's: **the label-free map finds the content only two parcels share**, **it does not**,
  or unresolved.
- **Rule N178 (naming; labels only here).** The thresholds are again O178's: **the label-free pieces are ventricle
  and burden**, **they are not**, or unresolved. Per run:
  - g09's own part is its out-of-fold residual after the cross-scan read from the other 15 blocks. It must read
    ventricle's unique part at kernel R² ≥ .30 (stage 145's C1 readout), and better than any other factor's.
  - The g09–g10 exclusive part is the out-of-fold prediction from all 15 others minus that without the partner. It
    must read burden's unique part at ≥ .30 and best, in both orders.
- **Described:**
  - every block's c, own and the pair counts at R² ≥ .30;
  - stage 161's plain shared count, min(d(r → s), d(s → r)), for every pair;
  - D80 at 40,000; B80 at 80,000;
  - the null counts;
  - which factors each block's own and exclusive parts read;
  - the label-free groups a reader would draw from the pair counts alone.
- **Expectation** (before any result; confidence moderate for O178, low for X178 and N178):
  - O178 finds g09. X178 is the harder rule: g10 shows burden weakly (u .36), and a kernel read from 14 blocks
    (112 units) may underfit. Underfitting would leave spurious own or exclusive counts elsewhere.
  - In B80, the g09–g10 pair is absent.
- **Run.** On the PC, once stage 172's exports exist (its D80 runs end on 11 Dec about 04:00). It is a few hours of
  CPU, run one heavy job at a time, with no training and no remote step. Files go under `causal/stage178/`.
- **Built 11 Dec 07:53 (`block_map.py`, 75bd14934598), before the toy check and before any real map.** How the code reads the
  rules where they left room:
  - **N178's "in both orders"** means both scan orders (T1 read from FLAIR, and FLAIR read from T1), and both blocks
    of the pair. Both the g09-given-g10 and the g10-given-g09 exclusive parts must read burden at ≥ .30 and best in
    each order. g09's own part must read ventricle at ≥ .30 and best in each order.
  - **The pair null** is not computed separately. A pair's x is 0 whenever its target's null d(others → s) is 0, so a
    pair is flagged through its blocks' nulls.
  - **Stage 161's plain shared counts** (described) are computed for the main D80 runs only, to save CPU.
  - A run with any flagged block is reported and counts as not meeting O178, X178 or N178.
  - Code test: the naming and rules steps ran on stage 172's 200-step smoke export and on made-up map data. They are
    not results.
- **Run order (`run.sh`):**
  1. wait until stage 172's scoring has ended;
  2. the toy check (5 seeds);
  3. only if it passes, the five main D80 maps, then the rules;
  4. then the described maps (D80 at 40,000 and B80 at 80,000).
- **11 Dec 09:11:** `run.sh` was stopped while still in its first wait, before the toy started, and restarted so it also waits for stage 171's `wait.sh`. Stage 171's scoring does not look for `block_map.py`, so the two would otherwise have overlapped on the PC's CPUs.

**11 Dec 19:50 — runner restarted, nothing scored yet.** From 09:11 to 19:50 the runner was stuck in its own wait. The shell that launched it was still alive, and that shell's command line contained the heavy() pattern, so pgrep -f always found a match. Nothing ran in that time. I killed the runner and relaunched it detached (setsid; PID in run.pid). run.sh and its rules are unchanged. It starts the toy check at its next poll.

**11 Dec 20:55 — toy check FAILS (0 of 5 seeds; rule needs 4). Nothing mapped.** Run 20:00–20:54. The truth is own {b09}, exclusive pair {b09–b10}. Per seed, at R² ≥ .10:

| Seed | Own | Pairs |
|---|---|---|
| 178 | b03, b09 | b09–b10 |
| 179 | b09, b10 | b09–b10, b12–b14 |
| 180 | b09, b10 | b09–b10 |
| 181 | b09 | b09–b10, b12–b14 |
| 182 | b09, b10 | b08–b15, b09–b10 |

No null flags. The measure always finds the true pieces: b09's own content in every seed, and the b09–b10 pair in every seed. Its errors are extras:
- b10 gets "own" content in 3 seeds, although everything b10 holds is shared with b09 or common. The likely cause is that the non-linear (tanh) mixing leaves directions the cross-scan read from the other blocks doesn't recover, and these count as extra directions.
- A spurious pair appears in 2 seeds.

Described only, not a rescue: at the .30 line the toy passes in 3 of 5 seeds (178, 180, 182), which still fails. As the rules say, the main D80 maps are not run. Next step is the user's call: amend the measure (written here first, then the toy again) or close stage 178.

**11 Dec 21:14 — diagnosis of the toy failure (exploratory, on toy seed 179 only; not a stage result).**
- **The counted directions are not factors.** Over the 5 seeds, blocks with 2 true factors count 2–5 "content directions" at .10 (mean 3.1); b10, with 3 factors, counts 3–5. The tanh code of a few factors occupies more linear directions than it has factors. Whitening gives each of those directions full weight, so a small leftover that the twin reads and the other blocks read slightly worse becomes a whole "own" direction.
- **An amount measure on the same seed**, with the same kernel-ridge read on the standardized (not whitened) target and R² = 1 − tr(residual)/tr(target):
  - own share = 1 − R²(others)/R²(twin): b09 +.387, b10 +.086, the other 14 blocks median −.053 (the other blocks read these blocks better than their own twin does, because they average out noise);
  - pair score = the share of the twin read lost when the partner is dropped, the min of both orders: b09–b10 +.039; the next largest of the 119 other pairs is +.006 (median .000).

  On this seed both errors of the count disappear. Seed 179 was seen when choosing the measure, so any amended rule must be checked on fresh toy seeds, with its thresholds written here first. Scripts: scratchpad s178diag/amounts.py and pairs.py (not in the repo).

### Amendment A1: the map in amounts, not counts (11 Dec 21:18; the user said "yes" to writing it and running the fresh toys tonight; written before any code or run of it)

- **What changes:** only the measure. The question, the truth (own content in g09 alone; the one exclusive pair g09–g10), the inputs and N178's naming are unchanged. `block_map.py` stays as the record of the failed count. The amended code is `block_amounts.py`, with its runner `run_amounts.sh`.
- **Amount read:** R²(P → s) = 1 − Σ residual² / Σ target², which is the mean R² over s's 8 units.
  - The target is s's units standardized per unit, not whitened, so a small leftover direction counts as little as it weighs.
  - The prediction is the same out-of-fold kernel ridge as before (stage 149's fit, unchanged; `block_map.oof_predict`).
  - P always comes from the other scan, and the read is averaged over the two scan orders.
  - **twin(s)** = R²({s} → s); **others(s)** = R²(the other 15 → s).
- **Own:** own share o(s) = 1 − others(s) / twin(s). A block has own content when o(s) ≥ .20. When twin(s) < .10 there is nothing to divide, and the block counts as not own.
- **Exclusive pair:** x(r → s) = [others(s) − R²(others without r → s)] / twin(s), the share of s's content lost when r is left out. A pair's score is min(x(r → s), x(s → r)), and the pair is exclusive when its score is ≥ .02.
- **Null:** s's subjects are permuted (seed 178) for twin and others. A block is flagged when either null R² is ≥ .02, and a run with any flag is reported, not counted.
- **Thresholds:** .20 and .02 were set after seeing toy seed 179, between its true and false values (own: b09 .39, b10 .09, the rest about −.05; pair: b09–b10 .039, the rest ≤ .006). That is why the checks below use fresh seeds.
- **Toy check A** (decides): fresh seeds 190–194, n = 1,000, the same generator (`block_map.toy_blocks`). It passes when own = {b09}, pairs = {b09–b10} and there are no flags, in at least 4 of 5 seeds. If it fails, nothing is mapped and stage 178 closes; any further amendment needs the user.
- **Toy check B** (ADNI's size): the same seeds and criterion at n = 431, the subjects stage 179's encoders did not train on (val 275 + test 156). It does not gate the synthetic maps, which use 1,000 test subjects. It decides only whether the measure may be used on ADNI's held-out subjects, in a later stage with its own rules.
- **If check A passes:** map stage 172's D80 at 80,000 steps (seeds 166–170) and read O178, X178 and N178 as written, with these criteria. O178: g09 is own and no other block is. X178: g09–g10 is the only exclusive pair. N178 is unchanged, except that its parts use the same standardized targets as the measure. Then the described maps: D80 at 40,000 and B80 at 80,000.
- **Described:** every block's twin, others and own share; the largest pair scores; the null values.
- **Expectation** (before any run): check A passes (moderate confidence). Check B is less certain (low to moderate). With 431 subjects, the read from 15 blocks (120 units) weakens more than the twin read (8 units), which pushes every block's own share up.
- **Built 11 Dec 21:32 (`block_amounts.py` 43e097fc9ddf, `run_amounts.sh` 32ee48a5e7b0), before any toy seed of A1 or any real map.**
  - N178's parts call `block_map.name_parts` unchanged, with its whitening swapped for standardizing during the call.
  - Code test, 21:19–21:32: the whole chain ran, toy then map then naming then rules. The toy was n = 300 on seed 999, not a rule seed. The map, naming and rules ran on stage 172's 200-step smoke export. These are not results.
  - `run_amounts.sh` waits for other heavy PC scoring with bracketed pgrep patterns, so it cannot match its own launcher. It writes its PID to `run_amounts.pid`.

**11 Dec 22:26 — toy check A (A1, n = 1,000, fresh seeds 190–194): PASSES, 4 of 5.** Run 21:32–22:26. No flags.

| Seed | Own share b09 | b10 | Largest other | Pair b09–b10 | Largest other pair | Found |
|---|---|---|---|---|---|---|
| 190 | +.288 | −.031 | −.022 | +.079 | +.007 | own {b09}, pair {b09–b10} |
| 191 | +.492 | +.006 | −.029 | +.094 | +.006 | own {b09}, pair {b09–b10} |
| 192 | **+.113** | +.009 | −.024 | +.094 | +.006 | own {} (b09 under .20), pair {b09–b10} |
| 193 | +.416 | +.033 | −.019 | +.168 | +.008 | own {b09}, pair {b09–b10} |
| 194 | +.393 | +.008 | −.019 | +.164 | +.007 | own {b09}, pair {b09–b10} |

- **Pairs:** the measure finds the b09–b10 pair in all 5 seeds, at .079–.168, while no other pair reaches .01.
- **Own content:** it finds b09 in 4 of 5 seeds. In seed 192, b09's own share (.113) is still about .10 above every other block, but under the .20 line.
- **Described, not part of the rule:** the one miss is absolute (a small unique factor), not a false hit. Every false own share or pair is at or below +.033 against the true pieces' ≥ .079.
- **As the rules say,** the runner goes on after toy B (n = 431, running since 22:26) to the five main D80 maps.

**11 Dec 22:42 — toy check B (A1, n = 431, ADNI's held-out size, seeds 190–194): PASSES, 5 of 5.** Run 22:26–22:41. No flags.

| Seed | Own share b09 | b10 | Largest other | Pair b09–b10 | Largest other pair |
|---|---|---|---|---|---|
| 190 | +.429 | +.002 | −.028 | +.134 | +.012 |
| 191 | +.281 | +.036 | −.034 | +.117 | +.007 |
| 192 | +.330 | +.144 | −.013 | +.166 | +.011 |
| 193 | +.408 | +.100 | −.020 | +.077 | +.006 |
| 194 | +.274 | +.090 | −.014 | +.163 | +.008 |

The generator draws its weights after its n subjects, so these toys differ from check A's beyond their size.
- **Described, as expected:** at this size b10's own share rises (up to .144, mean .074; at n = 1,000 it was ≤ .033). Its content is reachable only through one other block, and the read from 15 blocks weakens with fewer subjects.
- **What this means for an ADNI stage:** a block that shares its content with a single partner is the likeliest false "own". That stage should keep the .20 line and report every block's share with its spread over seeds, rather than lower the line.
- **As the rules say,** check B lets an ADNI stage use the measure on the held-out subjects, under its own rules.

**11 Dec 23:45 — main D80 maps (A1; stage 172's D80 at 80,000 steps, seeds 166–170, 1,000 test subjects): O178 met, 5 of 5; X178 unresolved, 2 of 5; N178 met, 5 of 5.** Run 22:41–23:45. No flags (largest null R² .001).

| Seed | Own share g09 | Largest other own | Pair g09–g10 | Largest other pair | g09's own part: ventricle R² | g09–g10 parts: burden R² |
|---|---|---|---|---|---|---|
| 166 | +.261 | +.013 (g10) | **+.039** | +.007 (g05–g09) | .35 / .34 | .54 / .55; .57 / .52 |
| 167 | +.254 | +.006 (g10) | +.017 | +.008 (g05–g09) | .37 / .36 | .53 / .54; .54 / .51 |
| 168 | +.245 | +.004 (g10, g15) | +.006 | +.008 (g07–g09) | .40 / .40 | .50 / .49; .55 / .53 |
| 169 | +.261 | +.004 (g10) | +.005 | +.004 (g05–g09, g04–g13) | .43 / .39 | .47 / .50; .57 / .51 |
| 170 | +.273 | +.011 (g10) | **+.026** | +.006 (g05–g09) | .40 / .38 | .52 / .50; .55 / .52 |

The naming R² values are kernel reads of each factor's unique part, in the two scan orders. For the pair they are g09-given-g10, then g10-given-g09. In every case the named factor is the best-read one.
- **O178, met (5 of 5): the label-free map finds the content only one parcel shows.** g09's own share is .245–.273 in every run, and no other block reaches .014.
- **X178, unresolved (2 of 5).** The g09–g10 pair crosses .02 only in seeds 166 and 170. In seeds 168 and 169 it is no larger than pairs with no true sharing (g07–g09 .008, g05–g09 .004). In the toy the pair scored .077–.168; here it scores .005–.039.
- **N178, met (5 of 5): the label-free pieces are ventricle and burden.** As written, N178 reads the parts at g09 and at g09–g10 whether or not the map found them. In seeds 167–169 the burden piece is there and is named, but the map cannot pick it out without labels.
- **Described, not part of the rules:**
  - The burden piece is a small part of both blocks' content (at most 4% of g09's twin read), yet it reads burden at R² about .5.
  - The line is a share of each block's content, so a small, clean piece can fall under it.
  - Twin reads are .88–.99.
- **What this means for ADNI:** the own-content map should transfer. A piece shared by exactly two regions and this small is at or under what the map resolves at 1,000 subjects. ADNI's held-out set has 431.
- **As the rules say,** the runner goes on to the described maps: D80 at 40,000 and B80 at 80,000, until about 01:50. It then rewrites `rules_amounts.txt` with them.

**12 Dec 01:35 — described maps (A1; not part of the rules): D80 at 40,000 steps and B80 at 80,000, seeds 166–170.** Run 23:45–01:34. No flags (largest null R² .002). The final `rules_amounts.txt` repeats the rules unchanged.

| Model | Own share g09 | Largest other own | Pair g09–g10 | Largest other pair | Twin reads |
|---|---|---|---|---|---|
| D80, 80,000 (the rules' runs) | .245–.273 | .013 | .005–.039 | .008 | .88–.99 |
| D80, 40,000 | .189–.227 | .004 | .006–.021 | .003 | .93–.99 |
| B80, 80,000 | .293–.497 | .008 | ≤ .002 | .001 | .56–1.00 |

- **B80 has no g09–g10 pair (≤ .002 in every run), as the expectation said before any result.** D80's pair is small but above B80's in all five runs (.005–.039). Within a D80 run, g09 shares about as much with g05 or g07 (up to .008). That is why the map singles out g09–g10 in only two of the five.
- **Every model shows g09's own content,** larger in B80 (.29–.50) than in D80 (.25–.27). At 40,000 steps D80's own share is a little lower (.19–.23); seed 170 falls just under the .20 line (.189).
- **At 40,000 steps the D80 pair is weaker** (.006–.021). It crosses .02 only in seed 166.
- Stage 178 is finished: O178 yes, X178 unresolved, N178 yes.
