# Stage 262: does E512's held-out TwoNN width keep rising as new people are added?

Claimed 18 Dec 12:32 (desktop session 6abc8f08). The user asked "can we run twonn on the whole amigo test set?", then
"Write the rules". Rules written 18 Dec 12:34, before any code, export or result of this stage.

## Question

ADNI's held-out TwoNN width is "at most about 15 at 2 mm (maybe nearer 10)" (stage 244, finding 9 and A1). That was
read on only 396 held-out people. With that few, TwoNN may run out of people before it runs out of dimensions.

- **People:** stage 246's extra bank holds 1,565 AMIGO people with a T1 and a 3D FLAIR, preprocessed by the bank's
  route (ADNI 98, SABRE 722, EPAD 448, PREVENT-AD 230, POPPY 67). E512 (stage 251) trained on ADNI's 1,121 training
  people only, so with ADNI's 396 held-out people that makes **1,961 people E512 never saw**.
- **The question:** does E512's held-out TwoNN rise as the number of people grows from 250 to 1,961 (then "about 15"
  was the number of people talking), or does it level off (then the width is about what it reads)?
- **What it is for:** the paper's construction needs |C| only for the chart (HANDOFF section 5). If this reads a
  width, it is the chart's width on ADNI. If it cannot, the paper says |C| cannot be measured at ADNI's size.

## Data

- E512 = `adni_n4_96_codebatch_predict0_c512_20k_j3_aeenc_s{42,1,2}` (stage 251), loaded by stage 228's
  `export228.load`, pool recalibrated on the bank's clean training images, eval mode: its export's path.
- Codes for every row of the bank (1,552) and of the extra bank (1,565), both views, on the cluster only
  (`adni/stage262/codes/`). Each row's cohort as stage 246's cohort readability reads it. Nothing per person comes
  back to the PC.
- **Route (stage 107's, as stages 242 and 244 used it):** each view standardized on the kept training people
  (adni_purepy's 1,016 same-visit training subjects of the bank), m the views' mean, e half their difference.
  TwoNN = stage 107's `twonn` ((n − 1) / Σ log(r2/r1), no discard) on m.
- **New people:** ADNI's 396 kept held-out subjects plus the extra bank's 1,565 rows (1,961). The extra bank's
  people are all same-session T1 + FLAIR by construction.

## Measures (all aggregates)

- **T(n):** TwoNN of m on n new people drawn at random from the 1,961, for n = 250, 500, 1,000 (50 draws each, seed
  262; the median of the draws) and n = 1,961 (all). Per seed; each value is the median over the three seeds.
- **G = T(1,961) − T(500):** how much the reading still rises over the last fourfold increase in people.
- **Each cohort apart:** T within ADNI (396 + 98 = 494), SABRE (722), EPAD (448) and PREVENT-AD (230) at n = 200
  (50 draws each); the SABRE curve at n = 250, 500 and 722; the ADNI curve at 250 and 494. POPPY (67) is described
  only.
- **The noise:** E512's held-out noise ratio ν and PR(e) (stage 244's statistics) on the 1,961, and per cohort.

## Positive control (synthetic only, run first in the same job: it needs two of the job's numbers)

- Worlds of known width D = 10, 15, 20, 30 and 45. Each has 1,016 fitting subjects plus 1,961 read ones, 512 units
  and 20 worlds per D.
- Two generator families: stage 108's sine maps (noise244's generator) and stage 221's tanh worlds.
- The disagreement is stage 244's F type (independent noise in r random directions), with two settings taken from the
  job's E512 measurements: ν (the seeds' median) and r, chosen so the worlds' PR(e) matches E512's measured PR(e).
  The rule is fixed here, so taking the two numbers from the job leaves nothing to choose after the curve is seen.
- The same T(n) and G as for ADNI, read the same way.

## Rules (fixed before results)

- **Gate C, can the curve read a width at all?** It passes if both hold in both families:
  - T(1,961) rises with D: the worlds' medians are in order for D = 10, 15, 20, 30, 45;
  - the D = 15 and D = 30 worlds separate on G: their 95% ranges over the 20 worlds do not overlap.
  - If gate C fails: **R262 = unmeasured at this number of people**, and the curve is described.
- **R262, if gate C passes**, comparing E512's (T(1,961), G) with the worlds:
  - **The ceiling:** G is above the 97.5th percentile of the D = 15 worlds' G in both families. "About 15" was the
    number of people. The width is described as the D values whose worlds' 95% ranges contain both of E512's numbers
    (the union over families). It is "above 45" if no world reaches them.
  - **About 15 stands:** G lies within the D = 15 worlds' 95% range, and T(1,961) within the 95% range of a D = 10,
    15 or 20 world, in both families.
  - **Unclear:** anything else (described).
- **Rule K, are the cohorts adding width?** Compare T at n = 200 on a draw from all 1,961 with the mean of the four
  cohorts' own T at n = 200.
  - **Cohorts add:** the pooled T is higher by at least 2 (about the spread of stage 244's three c512 seeds at one
    width, 14.3–16.4).
    Then the pooled curve's rise is labelled cohort-raised. R262 is then read from the SABRE curve alone (n = 250,
    500, 722, with G_S = T_S(722) − T_S(250)), against worlds read at the same n, by the same rule and gate.
  - **Cohorts do not add:** otherwise.

## Gates

- **G (the route):** the job's held-out TwoNN of m for stage 150's c512 exports reproduces stage 244's within 1e-6:
  s42 15.3623, s1 16.4415, s2 14.2625 (`causal/stage244/run/score.json`).
- **X (the export):** the job's recomputed E512 codes for the bank's 1,552 people match stage 251's exports, per view
  and unit: correlation at least .999 and RMS difference at most .01 of the unit's SD (stage 260's A1). The job runs
  on the CPU and stage 251 exported on V100s.
- **T:** all three seeds pass X. If any gate fails, nothing is read.

## Plain explanations (named first)

- **The number of people:** this is the point of the stage.
- **Cohorts and scanners:** both scans of a session share their scanner, so the code keeps cohort differences as
  content. Stage 246 read the cohort from codes at .55 (chance .20). Rule K is the guard.
- **A wider population:** SABRE is older and multi-ethnic; EPAD and PREVENT-AD are mostly unimpaired. A mixed
  population genuinely varies in more ways. Rule K separates this only partly: within one cohort, population and
  scanner go together.
- **Noisier codes away from ADNI:** E512's pool is recalibrated on ADNI's images, so AMIGO codes may be noisier, and
  TwoNN can read noise. ν per cohort is described; the worlds take the pooled ν.
- **Noise shape:** ADNI's disagreement is not even noise (stage 244). The F worlds sized by PR(e) are the closest
  model so far; the generator family can bias widths (stage 239). Hence two families, and gate C in both.

## Expectations (written before results)

- T rises with n: G about +2 to +4. Within-cohort T at 200 is 1–2 below pooled, so rule K reads "do not add".
- Gate C is uncertain. Stage 239 found eight times more synthetic people did not let curve matching read widths of 6
  or more per box. Unmeasured and the ceiling are about equally likely; "about 15 stands" is the least likely.

## Runs

- **One CPU job, `burden-s262`** (16 cores, 64G; not h1–h3). It exports E512's three seeds for both banks (gate X),
  scores gate G, the curves, the cohorts and the noise, then runs the worlds. It writes `adni/stage262/score.json`
  (aggregates). Needs the user's OK before submission. The PC reads the rules from the copied score.
- **Before asking:** the scorer's tests, including a stand-in world of known D through the whole path, an export
  check on stage 251's stand-in, and a dry run.
