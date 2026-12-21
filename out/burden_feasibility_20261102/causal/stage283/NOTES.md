# Stage 283: a second local feature for stage 279's question

Desktop session 59d6bc17, 20 Dec 2026. Claimed 20:41. Rules written 21:06, before any bank of this stage was built,
gated or trained. Asked by the user: "let's do both. i want to find a more general rule for when these features
disappear and show that it can happen to any localised feature". Training needs the user's OK; nothing here is
submitted.

## Question

When a second local feature is the weakest part of the scans, is it the part the matched-width code leaves out, in
burden's place? And when it is stronger than burden, is it kept?

## Words

- **Own part:** a factor's own noise, the part of it that its parents do not predict.
- **Complete:** stage 96's kernel rule. The code reads every direction among the own parts at .40 or more in both
  views (the own-parts spectrum's last value), and the ventricle–burden pair's worst direction too.
- **Lost direction, share:** for an incomplete code, the direction among the own parts that it reads worst, and the
  squared weight of each own part on that direction (stage 278's `tally.py`). Shares add to 1.
- **Image effect E:** stage 278's measure. One own part moves by half its own SD up and down just before the anatomy
  is drawn; E is the mean summed squared difference of the two scans. Given as T1 / FLAIR; a part's value is the
  smaller view's.
- **Matched width:** one unit more than the number of shared factors (8 units for the main bank's 7 factors).

## Why this stage

- Stage 278: the parts incomplete codes lose are the three whose own noise changes the scan least (burden, then
  sulcal, then the ventricle). Candidate rule: at the matched width, the part left out is the one with the smallest
  image effect.
- Stage 279 tests the rule by lowering another part to burden's image effect. Its gates left one bank, S1, and its
  lowered part (sulcal) is spread over the cortex. Hard-edged features lowered that far are no longer in the scans.
- So "it can happen to any local feature" needs a second soft-edged local feature whose strength can be set. The
  generator has none. This stage adds one without touching tracked generator code.

## The spot

- **What it is.** A second lesion: one sphere with the lesion's own one-voxel soft edge and the lesion's own two
  intensities, at a second fixed place in the white matter (`spot.py`).
- **Its factor.** Column 3 of the bank's latents. The main bank's sampler drew it for every subject, independent of
  the other factors (standard normal), and the renderer never used it. It becomes an eighth shared factor, "spot".
  It has no parents and no children, so its own part is the factor itself and lowering it hides nothing else.
- **Its size.** The sphere's volume is linear in tanh(gain × z), as the lesion's is in tanh(burden). The full radius
  is 0.09 (the lesion's is 0.1). **Gain is the dose:** it sets how much the sphere changes when the factor moves.
- **Its place.** The voxel nearest (40, 32, 37) at which a full-size sphere lies in the white matter and clear of
  the lesion's full-size support. That target is stage 87's section centre across the midline from the lesion's
  place. The place depends on the anatomy only, never on either factor's value, as the lesion's does.
- **Nothing else changes.** The anatomy, the lesion, every latent and every random draw are the main bank's. The
  two constants that normalise each scan are computed with the spot switched off, so they are the main bank's too.
  Every voxel away from the spot should be the main bank's voxel exactly (gate K1).
- **Shared factors: 8. Matched width: 9 units.** Two units wider: 11.

### What was tried first, and measured before these rules (no bank built, nothing trained)

- **Drawing the left–right factor as the spot** (its hemisphere difference switched off). Dropped at 20:44: with
  the anatomy changed, a candidate draw that the main bank rejected can be accepted, so 1 of the first 6 test
  subjects had other latents than the main bank's. Stage 279's gate against that (no subject redrawn) would fail.
- **Room for the spot** (`size/room.json`, all 3,400 subjects of the main bank, 20:46–20:58): at full radius 0.1,
  7 subjects have no room for a second sphere clear of the lesion (6 training, 1 test). At 0.09 every subject has
  room. Its place then varies by 2.9 voxels (total SD) and is the target voxel itself or within 1 voxel in half
  the subjects; the lesion's place varies by 3.0 voxels. Hence radius 0.09.
- **Sizing** (`size/effect_r009_g*.json`, 60 test subjects per gain: the spot's E beside burden's) started 21:02
  and sets the two gains below. It reads no code and no positive control.

## The banks

- **H (spot above burden):** the gain that gives the spot the largest image effect in the sizing, if that is more
  than twice burden's. The rule says burden stays the part lost and the spot is kept.
- **L (spot below burden):** the gain that puts the spot's image effect at about 0.45 of burden's. The rule says
  the loss moves to the spot.
- Folders `bank_causal_nofield_fixedpos_s283h` and `…_s283l`, each with its residual channel
  (`residual_bank.py`, as the main bank's).
- The two gains are written here, dated, when the sizing ends and before either bank is built.
- **The gains, fixed 21:16 from the sizing** (60 test subjects, radius 0.09; burden's E there 0.88 / 2.12):

  | gain | spot's E (T1 / FLAIR) | ρ |
  |---|---|---|
  | 1.0 | 3.06 / 7.14 | 3.5 |
  | 0.5 | 1.15 / 2.74 | 1.3 |
  | 0.35 | 0.62 / 1.51 | 0.70 |
  | 0.25 | 0.33 / 0.82 | 0.38 |

  **H: gain 1.0** (the largest of the four; larger gains were not sized, because tanh then makes the spot nearly
  on-or-off, another kind of feature). **L: gain 0.275**, read off the two lowest rows (E grows as gain to the
  power 1.9 there) for ρ of about 0.45. The spot's change covers about 130–145 voxels in both views (burden's 220).

## Gates before any training (on the PC)

ρ is the spot's E over burden's E, each the smaller of its two views, on 120 test subjects.

- **K1, the bank is the main bank plus the spot.** For all 3,400 subjects: the latents and the lesion's records
  (`zc`, `vox`, `cells`) equal the main bank's exactly; no subject lacks room; in both views every voxel that
  differs from the main bank's lies within 6 voxels of the centre of that subject's changed voxels. (The spot's
  support is 3.3 voxels from its centre and the renderer's 3-voxel smoothing adds at most 1.8.)
- **K2, image effect.** H: ρ above 2. L: ρ at or below 0.5. In both, burden's E within 5% of the main bank's
  0.89 / 2.21 and every other part's E at 10 or more (they are untouched, so this checks the measurement).
- **K3, positive control.** A supervised linear reader of the raw scans (stage 279's `readable.py`: dual ridge,
  2,000 training subjects, scored on the 1,000 test subjects) reads the spot's own part at .52 or more in the lower
  view, and burden's own part at .52 or more (.62 on the main bank). It uses labels: a ceiling, never a method.
- **If L fails K3:** its gain is raised by a factor 1.22 (E by about half) and the gates are run again, at most
  twice. Its class is then the one K2 measures: with ρ between 0.5 and 2 it is an **equal** bank. With ρ above 2,
  or K3 still failing, L is dropped and the notes say so.
- **If H fails any gate** it is dropped; L alone is then read with R1 only.

## Runs (only after the user's OK)

- The frozen recipe (tracked `warm.py`, sha256 69506dc92387…) with stage 76 B's flags, changed only in
  `--content-units`: **9 and 11**. Seeds 6–15. Banks H and L: 40 runs, four A100 jobs of ten trainers on CREATE.
- **G1:** every run ends with DONE at 20,000 steps on an A100. A run that does not is named, never scored.

## Rules

Each code is read on its bank's 1,000 test subjects with stage 96's kernel rule over the eight own parts.

- **R1, per bank, on its incomplete 9-unit codes** (at least two are needed). s is the spot's mean share of the lost
  direction, b is burden's.
  - s at .50 or more: **the spot is the part lost.**
  - s from .25 to .50: **the loss is shared.**
  - s below .25 and b at .50 or more: **burden is the part lost.**
  - s below .25 and b below .50: **mixed.**
  - Fewer than two incomplete codes: **held at the matched width.**
- **R2, the stage's reading.**
  - H reads "burden is the part lost" and L reads "the spot is the part lost": **the weaker local feature is the
    one lost.** This is what the candidate rule predicts.
  - L reads "burden is the part lost": **the loss stays with burden.** The rule fails for a second local feature.
  - H reads "the spot is the part lost": **the spot is lost even when it is the stronger.** Then image effect does
    not order the loss; something else about the spot does.
  - Anything else: **not decided**, with both banks' shares given.
  - If L became an equal bank, "the loss is shared" in L counts as "the spot is the part lost" does above, and the
    reading says "at equal image effect".
- **R3, the wider code.** Complete codes at 11 units against 9 units, the two banks pooled, Fisher's exact test, one
  side. p below .05: **the wider code is complete more often, as on the main bank.** A bank with 2 or fewer of 10
  complete at 11 units: **lost at either width** there.
- **Described, no verdict:** each part's mean read in each arm; burden's own part in L beside H; the complete
  counts beside stage 279's arm M (the main bank, 8 units, same cluster).

## Chance, written before any result

- Under "the spot is one more part like the others", its share averages about 1/8. On the main bank no part other
  than burden has a mean share above .15 in the 16 primary incomplete codes (stage 278). A mean share of .50 for a
  part named in advance does not arise by chance at any rate worth computing; "shared" (.25) is the weak reading.
- The count of incomplete codes at 9 units for 8 factors is not known (the main bank: 4 of 10 at 8 units). If a
  bank has fewer than two, that bank is not read and R2 says "not decided".
- Ten seeds per arm. R3 pools 20 against 20 codes.

## Expectation (mine, before any result)

H: burden is the part lost. L: the spot is the part lost, or the loss is shared.

## Gate readings (20 Dec; H measured 21:39, L 21:58; written 22:04; nothing trained)

`gates.json`, `gates.txt`; per bank `gates/h/`, `gates/l/` (build log, image effects, positive control).

| | H (gain 1.0) | L (gain 0.275) |
|---|---|---|
| K1: latents and lesion records equal the main bank's | all 3,400 | all 3,400 |
| K1: subjects redrawn, or without room | 0, 0 | 0, 0 |
| K1: farthest changed voxel from its subject's centre of change (bar 6) | 4.9 | 4.8 |
| K2: spot's E (T1 / FLAIR) | 2.77 / 7.03 | 0.38 / 0.97 |
| K2: burden's E | 0.89 / 2.21 | 0.89 / 2.21 |
| K2: ρ and class | 3.10, above | 0.43, below |
| K2: smallest other part's E | 26.5 (sulcal) | 26.5 (sulcal) |
| K3: spot's own part read from the scans (T1 / FLAIR; bar .52) | .81 / .84 | .71 / .79 |
| K3: burden's own part read | .61 / .68 | .61 / .68 |
| verdict | **passes** | **passes** |

- Both banks pass all three gates, so both are trained and R1–R3 are read as written.
- The ventricle's E is 103.6 / 35.2 here against 102.0 / 29.2 on the main bank, and the brain's a little higher
  too. Moving those parts moves the white matter, and with it the spot's place in some subjects (as it moves the
  lesion's). The effect measurement drops a subject whose moved anatomy leaves no room (117–120 of 120 kept).
- A first run of the image-effect step failed at 21:31 on my own slip: the script's default spot radius was 0.1,
  not the bank's 0.09. Fixed in `size283.py` and `gates283.sh`; no number came from that run.

## What the gates show, written before any training

- **In bank L, image effect and readability disagree about which local feature is the weaker.** The spot changes
  the scan less than half as much as burden when its own part moves (E 0.38 against 0.89), yet a supervised linear
  reader finds it more easily (.71 against burden's .61). The spot's factor has no parents, so all of its variation
  is its own part; burden's own part is the remainder after the ventricle's share.
- So L separates two versions of the candidate rule that the main bank cannot tell apart (burden is lowest there
  on both counts):
  - "the part with the smallest image effect is lost" says the spot is the part lost in L;
  - "the part hardest to read from the scans is lost" says burden stays the part lost in L.
- This changes no rule. R2's readings stand as written: "the weaker local feature is the one lost" refers to image
  effect, and "the loss stays with burden" would then point to the second version. On the main bank, readability
  alone does not order the loss: thickness reads .67, close to burden's .62, and is kept (stage 278, 279).
- In H the spot is ahead on both counts (E 3.1 times burden's, read .81), so both versions say burden is the part
  lost there.

## Checked on the PC (20 Dec 21:33–21:36, not a result)

- The frozen recipe for 20 steps at 9 units on bank H ends with DONE; `bundle283.py` writes a bundle with eight
  factors (the spot fourth, every own part's SD .95–1.04, an 8 × 8 graph with the spot unconnected); stage 278's
  kernel readout and `score283.py` read it. A 20-step code is incomplete, as it should be. Outputs in the scratchpad.
- 19 tests pass (`tests.log`: 10 on the spot and the builder; `tests_score.log`: 9 on the rules and the gates).
- A dry run of `create/copy_banks.sh h l` and of `submit.sh train` passes the read-only checks on CREATE.

## Where it stands (22:04)

- Built on the PC: banks H and L (6.8 GB each) with their residual channels. Nothing is on CREATE; nothing is trained.
- **CREATE's scratch space is nearly full:** 197.3 of 200 GB at 22:03 (`stage157` 88.4, `crl-2` 58.9, `archive`
  20.6, `ADNI_stripped_masks` 11.8, `crl199` 8.4, `conda` 7.5). The two banks need 14.4 GB and the 40 runs about
  0.7 GB. Something there must go first, and that is the user's choice. Inside `crl-2` the largest item is the
  20,000-subject bank's copy (42.3 GB; stage 259, which used it, ended on 20 Dec).
- Waiting for the user: the OK to train (four A100 jobs of ten trainers: H and L at 9 and 11 units), and what to
  remove on CREATE.
  - **Update, 22:52:** both given at 22:43; see "Submitted" below.
- The queue there is long (stage 279's notes): jobs submitted now would start in days, not hours.

## Submitted (20 Dec, written 22:52)

- **The user's OK:** "Delete it, train" (22:43), to the question: delete the 20,000-subject bank's copy on CREATE
  scratch (after checking the original is still on Run:ai and no queued job reads it), copy banks H and L to
  CREATE, and submit the four A100 training jobs there.
- **Checked before deleting (22:43–22:45).** The original is on Run:ai
  (`aicheadnode:/nfs/home/nglazman/crl-2/…/bank_causal_nofield_fixedpos_n20k`, 40 GB): the same file names and
  sizes as the copy; sha256 of its seven small files and of the first and last 64 MB of its five large arrays
  equal the copy's. No job on CREATE read the copy: the queue held stage 279's four jobs and two of another
  session's stage 275, whose script names the main bank. Stage 259, which used the copy, is closed, and its notes
  left clearing its tree on CREATE to the user.
- **Deleted 22:45:** `bank_causal_nofield_fixedpos_n20k` on CREATE scratch (its test and validation files were
  links into the main bank; the main bank's 24 files are untouched). Scratch use went from 197.3 to 155.0 GB.
- **Copied 22:45–22:50** (`copy.log`): banks H and L, 25 files each, identical on both sides by sha256.
- **Jobs, submitted 22:51** (`submit_train.log`): 39430462 (H, 9 units), 39430463 (H, 11 units), 39430464 (L, 9
  units), 39430465 (L, 11 units). Seeds 6–15 each; 12-hour limit, 28 cores, one A100. No separate test job: the
  queue is days long and a job checks the GPU and the bank's READY file before any trainer starts; the PC run
  above covered the rest of the path.
- **Watching:** `wait.sh` (pid in `wait.pid`, log `wait.log`) polls every 10 minutes; when no stage 283 job is
  left it copies the runs back and scores them. Stage 279's jobs are ahead in the queue (expected starts 23 Dec).

## Readings (21 Dec; scored 15:11, written 15:15)

`read.txt`, `scores.json`. Shares and reads are the mean of the two views unless given as T1 / FLAIR.

**Gate G1 passes.** All 40 logs end with DONE at step 20,000. The four jobs ran on A100 cards with 80 GB
(arc-hpc-vm062, vm064, comp204) between 08:09 and 14:07, 3 h 19 min each.

| arm | complete | spot's own part read | burden's | ventricle's | the incomplete codes' lost direction |
| --- | --- | --- | --- | --- | --- |
| H, 9 units | 1 of 10 | .84 | .46 | .57 | burden .42, ventricle .34, sulcal .14, spot .00 |
| H, 11 units | 5 of 10 | .85 | .60 | .66 | ventricle .38, burden .25, sulcal .21, thickness .11, spot .01 |
| L, 9 units | 1 of 10 | .28 | .50 | .68 | spot .70, burden .21, ventricle .07 |
| L, 11 units | 3 of 10 | .42 | .61 | .77 | spot .72, burden .15, ventricle .08 |

### By the rules

- **R1, bank H (the spot above burden): mixed.** Over nine incomplete 9-unit codes the spot's mean share is .00 and
  burden's .42, below the .50 the rule asks for "burden is the part lost".
- **R1, bank L (the spot below burden): the spot is the part lost.** Its mean share is .70 and burden's .21, over
  nine incomplete codes.
- **R2: not decided.** "The weaker local feature is the one lost" needed H to read "burden is the part lost".
- **R3: the wider code is complete more often, as on the main bank** (2 of 20 at 9 units against 8 of 20 at 11;
  p = .032). Neither bank reads "lost at either width" (5 and 3 of 10 at 11 units).
- Against the expectation: L as expected; H was expected "burden is the part lost" and is "mixed".

### What the readings say together

- **A second local feature is lost when it is the weaker one.** In L the spot's share of the lost direction is .34
  to .86 in every incomplete code. The code reads its own part at .28, where a supervised reader finds .71 / .79 in
  the same scans.
- **The same feature is never lost when it is the stronger one.** In H its share is .00 to .02 in every incomplete
  code at either width, and all 20 codes read it at .81 to .88. The two banks' shares do not overlap (Mann–Whitney
  p = .0004). The only difference between the banks is the spot's gain.
- **Why H reads "mixed", not "burden".** In H the loss sits in burden and its parent, the ventricle: together .76 of
  the lost direction (.35 to .97 over the nine codes). On the main bank that pair also holds .76 (burden .63,
  ventricle .13; stage 278's primary set). My bar was on burden's share alone, so the rule reads "mixed". This is a
  description after the fact, not a rule reading.
- **Burden's share falls when the spot is the weaker.** .42 in H against .21 in L (p = .005). Its read is about the
  same (.46 and .50), so the spot does not take burden's place; it becomes the larger of two losses.
- **Image effect, not linear readability, goes with the loss between these two spots.** In L the spot changes the
  scan less than burden does (0.43 times) and is easier for a supervised linear reader (.71 against .61). The code
  loses the spot. One bank and one pair of features.
- **With stage 279.** Between two features of one kind (two soft spots) the smaller image effect is the one lost.
  Across kinds it is not: sulcal at burden's image effect was never learned (stage 279). So image effect ranks
  features only within a kind.

### Described

- **With eight factors the matched width fails far more often.** 1 of 10 complete in each bank at 9 units, against
  6 of 10 on the main bank at 8 units (2 of 20 against 6 of 10: Fisher, one-sided, p = .007). This holds in H,
  where the added feature is strong and always kept.
- **Two more units help and do not repair.** 8 of 20 at 11 units, against 15 of 15 on the main bank at 10 units
  (stage 278's `main10` group; p = .0002). 11 units is the width the method trains at for eight factors (|C| + 3).
  - Per bank the gain is 1 → 5 (H, p = .07) and 1 → 3 (L, p = .29); only the pooled count passes R3's test.
  - In L at 11 units the ventricle–burden pair holds in all ten codes (.49 or more) and the seven incomplete codes
    are short of the spot alone (share .60 to .82; its read .24 to .48).
  - In H at 11 units the five incomplete codes lose different parts (the ventricle, burden, sulcal, thickness).
- **The spot's own part held on its own count** (read at .40 or more in both views; added 15:16 because stage 296
  uses that count on bank L with another network): L 1 of 10 at 9 units and 4 of 10 at 11; H 10 of 10 at both.
  Burden's own part on the same count: L 7 and 10 of 10; H 7 and 10 of 10. So with the frozen recipe the
  weak spot is learned in some seeds and more often in the wider code: it is not a feature that no width recovers.
- **Not comparable seed by seed with the main bank:** another width means other initial weights.
- **The method's pick was never tested like this.** On the main bank every 10-unit code was complete (stage 97:
  "F2 works, not a test"). Here half or fewer of the wide codes are complete, so whether the label-free pick finds
  a complete one is a real question. Not run.

### What this does not show

- R2 as written. The contrast in the spot's share (.00 against .70) is clear; the rule also asked where H's loss
  goes, and that was split between burden and the ventricle.
- Why eight factors fail more often: one more part to hold, or a second spot competing with the lesion for the
  recipe's pooling. H and L cannot tell.
- Whether a wider code (13 units or more) is complete. Not trained.
- An independent sample: the recipe is deterministic (stage 279), so these are seeds 6–15 and no others.

## Files

- `spot.py` (the spot on one renderer; `configure` points `bank.py` at it), `build283.py` (the banks, and what
  differs from the main bank), `size283.py` (image effect with the spot drawn; a first room check), `size/`
  (`room.py`, `room.json`: room for a second sphere at six radii, every subject, run from the repository root;
  the sizing's image effects).
- `gates283.sh` (build one bank and measure its gates), `readable283.py` (K3), `gates283.py` (read the gates),
  `gates.json`, `gates.txt`, `gates/` (`first_try.log`: the run that stopped at the radius slip).
- `bundle283.py` (stage's bundle with eight factors), `score283.py` (rules R1–R3), `create/job.sbatch`,
  `create/copy_banks.sh`, `submit.sh`, `wait.sh` (stage 279's scripts with the names and widths changed).
- `test_spot283.py`, `test_score283.py`, `tests.log`, `tests_score.log`.
- `copy.log`, `submit_train.log`, `wait.log`, `read.txt`, `read.log`, `scores.json` (every run's rows), `logs/`.
