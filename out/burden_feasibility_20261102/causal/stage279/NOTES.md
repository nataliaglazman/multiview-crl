# Stage 279: when another feature is made the weakest, does the matched-width loss move to it?

Rules written 20 Dec 2026 at 18:58 (desktop session 59d6bc17), before any new bank was built and before any training.
The user: "let's do both. i want to find a more general rule for when these features disappear and show that it can
happen to any localised feature". Stage 278 is the first half (no training). Training needs the user's OK first.

## Why

- At the matched width (8 units for the main bank's 7 factors) the frozen recipe is complete in about 6 of 10 seeds.
  Stage 278 read what the incomplete codes lose:
  - burden's own part most often (largest share of the lost direction in 14 of 16), sulcal's and the ventricle's
    sometimes, the other four never;
  - those three are the parts whose own noise changes the scan least. Over the seven parts, the rank correlation
    between that image effect and the mean loss is −.96.
- That is seven points in one generator, and the image effect was never varied. Burden also differs from the other
  parts in kind: one small sphere at a fixed site, drawn with a soft edge.
- So the candidate rule is untested: **at the matched width, the part left out is the one with the smallest image
  effect, whatever feature it is.** This stage changes which feature that is and keeps everything else.

## Terms

- **Own part:** a factor's own noise in the generator's graph, the part its parents do not predict.
- **Image effect E** (stage 278's `effect.py`): move one own part by plus and by minus half of its own standard
  deviation, with its children and every random draw unchanged. E is the summed squared difference of the two scans,
  averaged over subjects. Given as T1 / FLAIR; a part's value is the smaller.
- **Complete:** stage 96's kernel rule, unchanged (the own parts' weakest direction and the ventricle–burden pair's
  weakest direction each read at .40 or more in both views).
- **Lost direction and shares:** as stage 278. The weakest direction among the seven own parts, and the share of it
  that lies on each part (shares sum to 1; mean of the two views).
- **Designated part:** the part a bank makes the weakest.

## What was measured before these rules (sizing only; `size/`)

- The renderer draws the lesion with a soft edge. Every other feature is a hard tissue edge, so shrinking one does
  not shrink the change smoothly: fewer voxels flip, each by the full contrast.
  - Ventricle at 0.073 of its amplitude: E 1.88 / 0.32, but half the subjects' scans do not change at all under the
    move. At 0.175: E 6.80 / 2.13 and about 490 voxels change.
  - Temporal at 0.014: E 1.12 / 0.87 from 7–24 voxels. At 0.10: 8.5 / 6.4 from 50–110 voxels.
  - Thickness at 0.042 and left–right at 0.025 still have E 16–34. Bringing them to burden's level means under ten
    voxel flips on an edge that itself moves between subjects. They are not used.
  - Sulcal width shrinks smoothly: at 0.05, E 0.91 / 3.18 over about 700 voxels.
- Burden can be raised only so far. A lesion of radius 0.2 no longer fits the white matter. Radius 0.15 with the
  lesion black in T1 (T1 value 0.0 in place of 0.4) gives E 10.86 / 9.31, about ten times the main bank's
  0.89 / 2.21.
- A supervised linear readout of the raw scans (`readable.py`; ridge on all voxels, 2,000 training subjects, scored
  on the 1,000 test subjects) reads the main bank's own parts at: brain .97 / .96, ventricle .86 / .81,
  burden .62 / .69, thickness .69 / .67, temporal .82 / .87, left–right .90 / .91, sulcal .78 / .85.

## The banks (withdrawn by amendment A1, 20 Dec 19:13: see the end of this file)

All four are the main bank's recipe (`bank.py --causal --field off --lesion-position fixed`, 2,000 / 400 / 1,000
subjects) with the same latents, graph and random draws, built by `build279.py`. A subject's latents differ from the
main bank's only if the generator redraws it because the larger lesion does not fit.

| bank | change | designated part | expected E of that part |
| --- | --- | --- | --- |
| C | lesion radius 0.15, T1 lesion value 0.0 | burden (still the weakest, ten times stronger) | 10.9 / 9.3 |
| V | as C, and the ventricle's amplitude × 0.175 | ventricle (local, fixed site) | 6.8 / 2.1 |
| T | as C, and the temporal amplitude × 0.04 | temporal (regional) | about 3.4 / 2.5 |
| S | as C, and the sulcal amplitude × 0.05 | sulcal (spread over the cortex) | 0.9 / 3.2 |

- Folders: `bank_causal_nofield_fixedpos_s279{c,v,t,s}`. Each gets its own residual channel (`residual_bank.py BANK
  t1_00 flair`), as every bank does.
- S is the cleanest: sulcal's E equals the main bank's burden in both views (0.89 / 2.21), and it shrinks smoothly.
- V and T cannot go as low without becoming a few voxel flips, so their gap to burden is smaller (4.4 and about 3.7
  times in the lower view).
- S is not a local feature. It is here because the rule says locality is not what decides.

## Gates on each bank, before any training (B1 and B2 replaced by A1; B0 and B3 stand)

- **B0.** With no change, `build279.py` reproduces the main bank's stored scans and latents for the first subjects of
  each split, exactly (a test).
- **B1.** At most 5% of the subjects in each split were redrawn.
- **B2.** By `effect.py` with the bank's own settings, 120 test subjects, all seven parts: the designated part has the
  smallest E in both views, and at least 3 times below every other part in the lower view. In V, T and S burden's E
  is at least 8.
  - **Correction, 20 Dec 19:06, before any bank's gate was measured (the first bank was still being built):** in C
    the 3-times clause does not apply; burden only has to be the smallest in both views. As first written the clause
    failed C by arithmetic that the sizing above already showed: burden's expected 9.3 against sulcal's 26.5 is 2.8
    times. The clause is about V, T and S, where it says the shrunk part is clearly the weakest.
- **B3 (positive control).** `readable.py` reads the designated part's own part from the bank's scans at .52 or more
  in the lower view (the main bank's burden, .62, less .10). Without this a part that is never learned could simply
  not be in the scans.
- **If V or T fails B3,** its amplitude is raised by half (× 1.5) and the gates are run again; if it then fails B2,
  the bank is dropped and the notes say so. At most two such changes per bank. C and S are not changed.

## Training (not started; needs the user's OK; the banks, the T1 key and the run count are A1's)

- The frozen recipe with stage 76 B's flags, as stage 250 ran it; only the bank and its T1 key differ
  (`--t1key t1_00`). The tracked `warm.py`, 20,000 steps, evaluation every 2,000.
- Seeds 6–15 at 8 units in all four banks. Seeds 6–15 at 10 units in V, T and S. 70 runs.
- All on one GPU type (A100), ten trainers side by side per GPU, as stage 259 ran on CREATE.
- Scoring on the PC: a bundle per run on its bank's 1,000 test subjects, then stage 96's kernel readout through
  stage 278's `tally.py` (complete or not, the lost direction's shares, R² per own part).
- **Gate G1.** Every run's log ends with DONE at 20,000 steps, and every run trained on an A100.

## Rules (withdrawn by A1; its rules replace them)

- **R1, where the loss goes (V, T and S; the 8-unit codes that are incomplete).**
  - The designated part's mean share is .50 or more and burden's is .25 or less: **the loss moved to that part.**
  - Burden's mean share is .50 or more: **the loss stayed with burden.**
  - Anything else: **mixed.**
  - Fewer than two incomplete codes of ten: **the part is held at the matched width**, and the rule fails for it.
- **R2, is it the main bank's failure (pooled over the banks where R1 reads "moved").** Complete counts at 8 and at
  10 units, compared by Fisher's exact test, one-sided.
  - p below .05 with more complete at 10 units: **the wider code is complete more often, as on the main bank.**
  - Otherwise: **no width effect shown.** If the 10-unit codes are complete in 2 of 10 or fewer in a bank, that bank
    reads **lost at either width**: the part was too weak for this recipe, which is not the matched-width failure.
- **R3, the control (C, 8 units).**
  - Complete in 9 or 10 of 10: **raising burden's image effect removes the failure.**
  - Complete in 6 or fewer: **it does not.**
  - 7 or 8: unresolved.
- **R4, the general reading.**
  - R1 reads "moved" in V, T and S: **the part with the smallest image effect is the part lost, local or not.**
  - "Moved" in V and T, not in S: **it happens to local features.**
  - "Stayed with burden" in two or more: **the failure is about burden, not about image effect.**
  - Anything else is reported bank by bank, with no general reading.
- **Described:** per bank and width, the complete count with its interval; each part's mean R² and its deficit
  against the bank's complete 10-unit codes; the shares in every incomplete code; the linear reading; E against
  the completion rate over the main bank, the quarter bank and C (burden's own dose).

## What chance alone does (ten seeds)

- If a bank fails as the main bank does (4 of 10 incomplete), fewer than two incomplete codes turn up with
  probability .05, and three or more with .83. So R1 can usually be read, on two to six codes.
- Shares are a strong measure even on few codes. Over stage 278's 70 incomplete codes, temporal's share never
  passed .18. The ventricle's did reach .52 (plain InfoNCE), so V is read against burden's share in the same codes.
- R3: if C fails as the main bank does, 9 or 10 complete of 10 has probability .05 (rate .6) to .10 (rate .67).
- R2: one bank alone cannot show a width effect (6 of 10 against 10 of 10 has p = .04; 7 against 10, p = .11).
  Pooled over three banks, 20 of 30 against 30 of 30 has p = .0004.

## Expectation (withdrawn by A1)

- R1: the loss moves in S and V; T is the least sure (its edge is hard and few voxels carry it).
- R2: wider is complete more often in S; V and T may read "lost at either width".
- R3: unresolved or "removes the failure".
- R4: the smallest image effect, local or not.

## Plain explanations to keep in view

- The recipe was tuned on burden. Its residual channel and its pooling favour a small bright or dark spot. A shrunk
  edge is another kind of signal, so a part can be lost in V or T because the recipe does not see it, not because of
  width. The 10-unit arm and B3 are there for this.
- E is matched in one view only. The ventricle's T1 effect stays three times its FLAIR effect.
- Two things change in every bank: burden is raised and another part is lowered. C separates them.
- The larger lesion redraws some subjects, so a bank's subjects are not exactly the main bank's. Each bank is read
  on its own latents.
- Seeds are not paired with the main bank's runs: other scans, another cluster.

## Amendment A1 (20 Dec 19:13): burden cannot be raised, so each bank lowers one other part instead

Written after the first bank's build was stopped and before any gate of the new design was measured. No training.

- **What happened.** Bank S was being built with the lesion radius 0.15. The generator redrew 720 of its 2,000
  training subjects (36%), because the larger lesion does not fit a small brain's white matter. Gate B1 allows 5%.
  - The redrawn subjects are the small brains (main-bank brain value −.86 on average), so the bank's brain factor had
    mean +.48 and SD .85 in place of 0 and 1. That is another population, not the main bank with a bigger lesion.
  - The build was stopped at 19:12 and its partial folder removed (`size/redrawn_radius015.json`,
    `gates/withdrawn_radius015/`).
  - Radius 0.2 does not fit at all. Without changing the lesion's size, only its T1 value can change, which raises
    the T1 effect about three times and leaves FLAIR as it is. So burden cannot be made clearly stronger.
- **The new design.** Burden stays as it is. Each bank is the main bank with one other part's amplitude lowered, to
  burden's image effect or below it. Nothing else changes: the same subjects and latents (no subject should be
  redrawn), the same T1 key (`t1_04`), the recipe's flags exactly as stage 76 B's.

| bank | change | expected E of that part (T1 / FLAIR) | against burden's 0.89 / 2.21 | the edge |
| --- | --- | --- | --- | --- |
| S1 | sulcal amplitude × 0.05 | 0.91 / 3.18 | equal | smooth, about 700 voxels |
| S2 | sulcal amplitude × 0.0165 | about 0.30 / 1.05 | below (a third in T1) | smooth |
| T | temporal amplitude × 0.014 | 1.12 / 0.87 | equal | hard, 7–24 voxels flip |
| V | ventricle amplitude × 0.073 | 1.88 / 0.32 | below in the lower view (FLAIR) | hard; half the subjects' scans do not change under the move |

- Folders: `bank_causal_nofield_fixedpos_s279{s1,s2,t,v}`, residual channel by `residual_bank.py BANK t1_04 flair`.
- The control bank C is dropped: burden cannot be raised. What it asked (does burden stop being lost once it is not
  the weakest) is now read inside S2 and V, where another part is weaker than burden.
- S1 and S2 are two doses of one smooth feature, so they also say whether the loss follows the size of the effect.
- V and T are the local features. Their edges are hard, so at this size they are a few voxel flips; B3 says whether
  they are still in the scans.

### Gates (A1), before any training

- **B0** and **B3** stand as written above (B3: the designated part's own part read at .52 or more in the lower view).
- **B1 (A1).** No subject's latents differ from the main bank's, in any split.
- **B2 (A1).** By `effect.py` with the bank's settings, 120 test subjects, all seven parts. With ρ the designated
  part's E over burden's E in the same bank (each the smaller of its two views):
  - S1 and T are **equal** banks: ρ between 0.5 and 2.
  - S2 and V are **below** banks: ρ at most 0.5.
  - Burden's E is within 5% of the main bank's 0.89, and every other part's E is at least 10.
- **If V or T fails B3,** its amplitude is raised by half (× 1.5) and the gates are run again, at most twice. Its class
  (below or equal) is then what B2 measures. A bank with ρ above 2, or that still fails B3, is dropped and the notes
  say so. S1 and S2 are not changed.

### Training (A1; needs the user's OK)

- As written above, with `--t1key t1_04`. Every bank that passes its gates: seeds 6–15 at 8 units and seeds 6–15 at
  10 units. Four banks are 80 runs, eight A100 jobs of ten trainers.

### Rules (A1)

- **R1, where the loss goes (each bank; its 8-unit codes that are incomplete; the designated part's mean share s and
  burden's mean share b).**
  - s is .50 or more: **the loss moved to that part.**
  - s is .25 to .50: **the loss is shared.**
  - s is below .25: **the loss stayed with burden** if b is .50 or more, otherwise **mixed.**
  - Fewer than two incomplete codes of ten: **the part is held at the matched width.**
  - **What the candidate rule predicts:** "moved" in the below banks (S2, V); "shared" or "moved" in the equal banks
    (S1, T). A bank **follows the rule** when its reading is one its class predicts.
- **R2, is it the main bank's failure (pooled over the banks that follow the rule).** Complete counts at 8 and at 10
  units, Fisher's exact test, one-sided.
  - p below .05 with more complete at 10 units: **the wider code is complete more often, as on the main bank.**
  - Otherwise: **no width effect shown.** A bank whose 10-unit codes are complete in 2 of 10 or fewer reads **lost at
    either width**: the part was too weak for this recipe, which is not the matched-width failure.
- **R3, dose (sulcal).** Sulcal's mean share of the lost direction is .15 on the main bank (stage 278's primary set).
  If it rises from there to S1 and again to S2: **the share follows the image effect.** Otherwise it is described.
- **R4, the general reading (over the banks that passed their gates).**
  - Every bank follows the rule, with at least one sulcal bank and one of V and T among them: **the part lost is the
    one with the smallest image effect, whatever the feature.**
  - The sulcal banks follow it and neither V nor T does: **it holds for the smooth feature only**; the hard-edged
    parts are reported one by one.
  - "Stayed with burden" in two or more banks: **the failure is about burden, not about image effect.**
  - Anything else is reported bank by bank, with no general reading.
- **Described:** as listed above, without the control and without "E against the completion rate over the main
  bank, the quarter bank and C". That line was a mistake of mine: the quarter bank is the sections bank (the lesion
  sits in one of four sections, a factor of its own), not a bank with a smaller lesion, so it is no dose of burden.

### What chance alone does (A1)

- As written above for R1 and R2. The main bank's own numbers to read the shares against (stage 278, the 16 primary
  incomplete codes): sulcal's share is .44 or more in 2 of 16 and its mean is .15; the ventricle's mean is .13 and its
  largest .44; temporal's is never above .18 in any of the 70 incomplete codes.
- So "shared" for sulcal in S1 (.25–.50) is the weakest of the readings: two of the main bank's 16 codes already look
  like it. It counts only as the mean over the bank's incomplete codes, and R3 reads the two doses together.

### Expectation (A1)

- R1: S2 moved; S1 shared; V and T the least sure (hard edges; either may fail B3 or read "lost at either width").
- R2: wider is complete more often in the sulcal banks.
- R3: the share follows the image effect.
- R4: the smallest image effect, whatever the feature, or "the smooth feature only".

## Gate readings (20 Dec; the banks were built one after another on the PC from 19:14)

- **B0 passes** (19:04): with no change, `build279.py` gives the main bank's stored scans, latents and lesion
  measures exactly, for the first three subjects of each split (`tests.log`, five tests).
- **S1 (sulcal × 0.05) passes all three gates** (19:32).
  - B1: no subject redrawn.
  - B2: sulcal's E 0.83 / 2.99 against burden's 0.90 / 2.24, ρ = 0.92: equal. Every other part 29 or more.
  - B3: sulcal's own part read from the scans at .56 / .77 (bar .52); burden's .63 / .71.
- **S2 (sulcal × 0.0165) fails B3 and is dropped** (19:43), as the rules say (S1 and S2 are not changed).
  - B1 and B2 pass: E 0.24 / 0.84, ρ = 0.26, below.
  - B3: sulcal's own part read at .25 / .61. In T1 it is barely in the scans for a supervised linear reader on 2,000
    subjects, so a code that lost it would say nothing about width.
  - With it goes rule R3 (the dose): there is one sulcal bank.
  - So sulcal cannot be put clearly below burden and still be readable. At equal image effect it reads about as
    burden does (.56 against .63).
- **T (temporal × 0.014) fails B3** (19:54): temporal's own part read at .18 / .22. B2 passes (E 1.28 / 0.89,
  ρ = 0.99, equal). Its amplitude is raised by half, as the rules say.
  - **Correction, 20:21:** B1 fails here too (7 subjects redrawn: 6 training, 1 test). At 19:54 I had read only the
    B2 and B3 lines and wrote "B1 and B2 pass"; that sentence is withdrawn. The verdict (dropped) is unchanged.
- **Seen in T's positive control, written 19:55 before V's gates were read.** Shrinking a part hides it from its
  children's own parts too: in T, sulcal's own part (temporal is its parent) reads .58 / .66 from the scans, down
  from .78 / .85 on the main bank, although sulcal itself was not touched. A child's own part is the child minus
  what its parent predicts, so it needs the parent in the scan.
  - This matters for V: burden is the ventricle's child. If V passes its gates, a loss shared between the ventricle
    and burden there cannot be told apart from this link. S1 does not have the problem: sulcal has no children.

- **V (ventricle × 0.073) fails B1 and B3 and is dropped** (20:06).
  - B1: 37 of 3,400 subjects were redrawn (train 18, validation 6, test 13). The ventricle's size decides where the
    lesion fits, so any change of its amplitude redraws some subjects. Raising the amplitude cannot bring this to
    zero, so the bank is not built again. (The first rules' 5% would have let it pass; A1's B1 is "none".)
  - B2 passes: E 2.06 / 0.35, ρ = 0.39, below.
  - B3: the ventricle's own part read at .45 / .35.
  - And the link written down at 19:55 shows: burden's own part reads .52 / .48 from V's scans, down from
    .63 / .69, with burden untouched.
- The folders of S2, T (× 0.014) and V were removed after their gates (6.8 GB each, never trained); their build
  records, image effects and positive controls are in `gates/`. `build279.py` rebuilds any of them exactly.

- **T raised to temporal × 0.021 fails B1 and B3 and is dropped** (20:20).
  - B3: temporal's own part read at .19 / .22, as before the raise (.18 / .22). B2 passes (E 1.87 / 1.30, ρ = 1.45).
  - B1: 6 subjects redrawn (5 training, 1 test).
  - The second raise allowed by the rules (× 0.0315) was not built: by the sizing its ρ would be about 2.2, over
    B2's limit of 2, and the first raise moved the read by .01.
- **So one bank of the four passes its gates: S1.** `gates.json` and `gates.txt` hold all five gate readings
  (S1, S2, T at both amplitudes, V).
- **What the gates themselves say (not a result of the stage's question).** With this generator another part can be
  brought down to burden's image effect and stay in the scans only if its edge is soft or it shrinks smoothly, which
  is sulcal alone. A hard-edged part at burden's image effect is a few voxel flips that a supervised reader cannot
  find (temporal .19, ventricle .35, against burden's .62 at the same E). So E alone is not how readable a part is:
  the lesion is a far better-posed small feature than a shrunk edge. A second local feature needs new generator
  code, for example a second soft spot driven by a latent with no children.

## Amendment A2 (20 Dec 20:09, before any training): the main bank on the same cluster, as arm M

- **Why.** With S2 dropped there is no second dose, so rule R3 as written cannot be read. And the main bank's
  8-unit reference (stage 76 B) was trained on Run:ai; a seed can hold on one machine and fail on another, so S1's
  codes from CREATE should be read beside main-bank codes from CREATE.
- **Arm M:** the main bank itself, 8 units, seeds 6–15, the same job script and flags. It differs from S1 only in
  sulcal's amplitude: the same subjects, latents, seeds and cluster. Ten runs, one more A100 job.
- **R3 (A2) replaces R3.** Sulcal's mean share of the lost direction, over each arm's incomplete 8-unit codes (at
  least two in each):
  - S1's is higher than M's by .15 or more: **the share rose with the lowered effect.**
  - Otherwise: **the share did not rise.**
  - Chance: across the main bank's 16 primary incomplete codes sulcal's share has SD .15, so with four codes an arm
    a difference of .15 turns up with probability about .09 when nothing changed.
- **Described:** M's complete count beside stage 76 B's 6 of 10, and which seeds agree.
- R1, R2 and R4 are unchanged; M has no designated part and is in none of them.
- The user decides whether M runs (`NO_MAIN=1` leaves it out).

## Where it stands (20 Dec 20:22)

- Built and checked on the PC: the bank S1 with its residual channel; 14 tests (`tests.log`, `tests_score.log`); the
  frozen recipe for 10 and 20 steps on S1, then a bundle and the kernel readout of that run (the whole path a real
  run takes); a dry run of the copy and of the submission (read-only checks on CREATE: the trainer, wrapper and
  reference flags there are the recipe's).
- Not done, and waiting for the user's OK: copying S1 (6.8 GB) and the main bank's two missing training residual
  arrays (2 GB) to CREATE; one short test job; then three A100 jobs of ten trainers (S1 at 8 units, S1 at 10 units,
  the main bank at 8 units), about 4.5 hours each once they start.
- `wait.sh` has had nothing to copy yet; the short test job is its first real use.
- What S1 cannot say: sulcal is spread over the cortex, so S1 tests "the smallest image effect, not burden itself",
  not "any local feature".

## Submitted (20 Dec, written 21:02)

- **The user's OK:** "Submit them" (20:33), to the question: copy bank S1 and the main bank's two missing residual
  files to CREATE scratch, submit one short test job, then the three A100 training jobs.
- **Copied 20:34–20:38** (`copy.log`): bank S1, 25 files, identical on both sides by sha256; the main bank's
  `train_t1_04_res.npy` and `train_flair_res.npy`, then ten of its files identical on both sides.
- **Test job 39426545** (`s279-smoke`, submitted 20:39; 40 minutes, 4 cores): bank S1, 8 units, seed 6, 200 steps.
- **Training jobs, submitted 21:01** (`submit_train.log`): 39427197 (S1, 8 units), 39427198 (S1, 10 units),
  39427199 (main bank, 8 units; arm M). Seeds 6–15 each; 12-hour limit, 28 cores, one A100.
- **A change of order, and why.** The plan was to submit the training jobs after the test job had passed. At 20:57
  the queue gave the test job an expected start of 23 Dec 22:20. The partition's priority is almost all waiting
  time (`sprio`: partition 10,000 for everyone, age up to 1,000 over three days, fair share under 10), so a job's
  place is decided by when it was submitted. I therefore queued the training jobs at once, behind the test job. If
  the test job fails, the three are cancelled before they start; if one starts first, it is its own test (it
  checks the GPU and the bank's READY file before any trainer starts). `submit.sh train` now lets the queued test
  job stand (one line, dated in the script).
- **Watching:** `wait.sh` (pid in `wait.pid`, log `wait_smoke.log`) polls every 5 minutes, and when no stage 279
  job is left it copies the runs back and scores them. Nothing is scored before gate G1 is read.

## The test job passed (21 Dec, written 02:19; not a result)

- Job 39426545 ran on arc-hpc-comp204 from 02:14:52 to 02:16:59 and ended COMPLETED: an A100 with 80 GB, torch
  2.3.1+cu121, bank S1 found with its READY file, seed 6 trained 200 steps at 8 units and ended with DONE
  (0.37 s per step with one trainer on the card).
- It started 5.6 hours after it was queued, not on 23 Dec as the scheduler had said: a 40-minute job with 4 cores
  fits into gaps the 12-hour jobs cannot use.
- The run (4 MB) was copied into the scratchpad, not into the study folder, and read there: `model.pt` has the same
  sha256 on both machines; `causal_bundle.py` writes 1,000 rows, an 8-unit code and seven factors; stage 278's
  readout runs on it. A 200-step code is incomplete (only the brain's own part is read, .85 / .87), as it should be.
  So the path from a checkpoint trained on CREATE to the stage's reading works on the PC.
- The three training jobs therefore stand. At 02:17 their expected starts were 23 Dec 05:30 (S1, 8 units), 06:00
  (S1, 10 units) and 09:40 (the main bank, 8 units).
- `wait.sh` leaves the test run where it is: the scorer reads only the named arms and seeds, so the run whose name
  ends in `_smoke` is copied back with the others and never scored.

## Readings (21 Dec; scored 11:03, written 11:10)

`read.txt`, `scores.json`. Shares and R² are the mean of the two views unless given as T1 / FLAIR.

**Gate G1 passes.** All 30 logs end with DONE at step 20,000. The three jobs ran on A100 cards with 80 GB
(arc-hpc-vm062 and vm064), 3 h 18 min each.

| arm | complete | sulcal's own part read | burden's own part read | the incomplete codes' lost direction |
| --- | --- | --- | --- | --- |
| M (main bank, 8 units) | 6 of 10 | .74 | .55 | burden .55, ventricle .19, sulcal .16 (four codes) |
| S1, 8 units | 0 of 10 | −.09 | .69 | sulcal .99 in every code |
| S1, 10 units | 0 of 10 | −.10 | .70 | sulcal .99 in every code |

### By the rules

- **R1 (S1, an equal bank): the loss moved to that part.** Sulcal's mean share is .99 and burden's .00 over ten
  incomplete codes. An equal bank predicts "shared" or "moved", so S1 **follows the rule**.
- **R2: no width effect shown** (0 of 10 complete at 8 units against 0 of 10 at 10; p = 1). S1 reads **lost at
  either width**: by the rule's own words, the part was too weak for this recipe, which is not the matched-width
  failure.
- **R3 (A2): the share rose with the lowered effect** (sulcal's share .16 in M, .99 in S1).
- **R4: it holds for the smooth feature only.** S1 follows the rule; neither V nor T passed its gates, so no local
  bank was trained.
- Against the expectation: R1 was expected "shared" and is "moved" in full; R2 was expected "wider is complete more
  often" and is "lost at either width"; R3 and R4 as expected.

### What the readings say together

- **The loss is not tied to burden.** With only sulcal's amplitude changed, the part missing from the 8-unit code
  goes from burden (4 of 10 seeds) to sulcal (10 of 10), and burden is read in every code.
- **It is not the same failure.** On the main bank a wider code is complete (stage 278's `main10` group: 15 of 15 at
  10 units). In S1 two more units do not bring sulcal back: its own part reads −.12 to −.07 in every 10-unit code.
  Sulcal at this amplitude is not crowded out. The recipe does not learn it in 20,000 steps, at either width.
- **Image effect alone does not say what the recipe learns.** S1 was built so that sulcal's and burden's own parts
  change the scan equally (E 0.83 / 2.99 against 0.90 / 2.24), and a supervised linear reader finds them about
  equally (.56 / .77 against .61 / .68). The recipe reads burden in 20 of 20 codes and sulcal in 0 of 20.
  - Stage 278's rank correlation (−.96) was over seven parts of one bank, where burden was the lowest on every count.
    Here two parts are equal on both counts and their fates are opposite.
  - The plain explanation named beforehand fits: the recipe's residual channel and tail pooling were tuned on a small
    spot, and sulcal's change is spread over the cortex. Not tested here.
- So a feature can go missing in two ways. (1) It is learnable but dropped at the matched width in some seeds, and a
  wider code keeps it: burden on the main bank. (2) It is below what the recipe learns at any width: sulcal in S1.
  Where the line between them lies depends on the kind of feature, not only on the size of its image effect.

### Described

- **Arm M is an exact copy of stage 76 B, not a second sample.**
  - All ten `model.pt` files are byte-identical to stage 76 B's (trained on Run:ai on 26 Nov; sha256 compared).
    Seed 7's logged losses are the same at all 451 logged steps. The scores agree to twelve decimals.
  - So the frozen recipe is deterministic to the bit across the two clusters' A100 cards.
  - M's 6 of 10 is therefore stage 76 B's 6 of 10 (seeds 6, 10, 11, 12, 13, 15 complete; 7, 8, 9, 14 not). It adds
    nothing about the rate. A2's reason for M (a seed might hold on one machine and fail on the other) does not arise.
  - S1 and the main bank are compared seed by seed, with only sulcal's amplitude differing.
  - One A100 job (3 h 18 min) went on what turned out to be a determinism check. A same-seed reference arm need not
    be trained again; an independent sample needs new seeds.
- **Post-hoc, not a rule (a lead): burden is kept once sulcal is out.**
  - Burden's own part reads .59–.73 in S1's 8-unit codes (mean .69) against .36–.69 for the same seeds on the main
    bank (mean .55). It rose in 9 of 10 seeds (Wilcoxon signed-rank, one-sided, p = .007).
  - The four seeds that lose burden on the main bank (7, 8, 9, 14) go from .36, .52, .38, .40 to .71, .70, .69, .71.
  - Apart from the one direction that is 99% sulcal, every direction of every S1 code reads .44 or more and the
    ventricle–burden pair .46 or more (bar .40), at both widths.
  - Seed 10 is the exception: burden .66 → .59, its weakest other direction .44.
  - Two plain readings, not separated here. The code has room for burden once it holds no sulcal part (six learned
    parts in eight units, as if trained wider). Or the scans vary less in the sulci, so the lesion is easier to find.

### What this does not show

- That the matched-width failure can move to another feature. For that a part must be lost at 8 units and held at
  10. S1's dose is below what the recipe learns. No dose between × 0.05 and × 1 was trained.
- Anything about a local feature. Stage 283 trains two banks with a second soft spot.
- Whether longer training would learn sulcal in S1: one bank, one dose, ten seeds, 20,000 steps.

## Files

- `build279.py` (the banks), `readable.py` (gate B3), `gates.sh` (build one bank and measure its gates), `gates.py`
  (read the gates), `gates.json`, `gates.txt`, `gates/` (per bank: build record, logs, image effects, positive
  control; the withdrawn first build), `size/` (the sizing sweeps, the main bank's positive control, the redraw
  count at radius 0.15).
- `read.txt`, `read.log`, `scores.json` (the readings above; every run's rows), `logs/` (bundle logs).
- `create/job.sbatch` (one A100, ten trainers), `create/copy_banks.sh`, `submit.sh` (`smoke` or `train`; `DRY=1`),
  `wait.sh`, `score279.py` (bundles, readout through stage 278's `tally.py`, rules R1–R4).
- `test_build279.py`, `test_score279.py`, `tests.log`, `tests_score.log`.
