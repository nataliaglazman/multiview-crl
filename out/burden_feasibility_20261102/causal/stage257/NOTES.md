# Stage 257: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

Claimed 17 Dec 21:27 by desktop session 28783079. Stage 254 found that the readout used since stage 212 understates
ADNI's box reads. Asked "Write the rules for re-reading the affected verdicts with a widened reader?", the user said
"Write the rules".

### Stage 257: do the verdicts that compare different kinds or widths of features stand with the repaired readout? (no training; two CPU jobs and one GPU job; rules written 17 Dec 22:25, before any of its scoring code and before any ADNI result)

- **What the result decides:** which of the study's ADNI box verdicts can still be quoted, and above all whether
  training from public pretrained networks (stages 252 and 256) is still worth proposing.
- **Terms.**
  - **Own part:** a FreeSurfer measure minus what the other measure groups predict of it. **MTL**, **DGM**: the medial
    temporal and deep grey groups.
  - **Box:** one of stage 212's 256 grid boxes. **Components:** a box's top 64 principal components, fitted on the bank's
    training subjects.
  - **O, the old reader:** stage 235's corrected readout (`core235.py`), one box per group.
  - **W, the new reader:** stage 254's reader N (`core254.py`: one weighted kernel per block of features, components' own
    scale kept or evened out, alpha from .001 to 100, a box per measure) with gammas .0003, .001, .003, .01, .03, .1 and
    .3. N stopped at .01 and took it in 65–82% of T1 fits.
- **Why these verdicts.** The old reader's cost depends on what it reads: it charges for extra features and misses curved
  content. Two sides of the same kind and width pay alike. Two sides that differ do not, so a verdict can be the reader's
  doing.
- **The method: each stage's own rule, its own margin and its own words, with W on every side.** No rule is new. O reads the
  same features in the same job, so a change can only come from the reader.

  | | comparison (T1 unless said; own parts of MTL and DGM) | from | rule | published |
  |---|---|---|---|---|
  | V1 | per-box T1–FLAIR codes (160,000 steps, 32 units, seeds 42, 1, 2) − T1 components | 218, 235 (D218) | .02, two of three seeds | MTL no different; DGM less |
  | V2 | the same codes − aligned FLAIR components | 227 (R227c) | .02, two of three seeds | MTL above; DGM above |
  | V3 | T1 components − aligned FLAIR components | 227 (R227b) | .02 | the T1 bar overstates, both |
  | V4 | box and whole brain − box | 241 (R241c) | .02 | MTL closed; DGM the whole brain still adds |
  | V5 | 2 mm part and 1 mm-only part − 2 mm part, and − the 2 mm part's 128 components; T1 and FLAIR | 247 (R247) | .035 on both | no different, all four |
  | V6 | anatomix, MAE, SimCLR − T1 components, and − the random twin | 252 (R252) | .05 on both | MAE: MTL; SimCLR: MTL and DGM; anatomix: neither |

  - Every gain also needs its paired 95% interval on the right side of zero, as in each stage (1,000 resamples of people,
    here with seed 257).
  - **Blocks.** Where two sets of features stand side by side (V4, V5), each is its own block with its own weight, so a
    useless block can be given weight 0. In V5 the 128 components are two blocks, 1–64 and 65–128.
  - **V4 differs from its stage in one way.** R241c first took the base measures out of the features. Here the features
    are read as they are, as in stage 254.
  - **V6:** the box and the level (4 or 8 mm) are chosen together, as in stage 252, now per measure.
- **Outcome, per verdict** (18 in all).
  - **Grid-limited** (not ruled): for any representation the verdict uses, W takes its largest gamma or its largest alpha in
    more than a tenth of the fits, counting the measures that read above .02.
  - **Stands:** W gives the published words.
  - **Changes:** W gives other words. It **changes clearly** if the shift itself (the gain under W minus the gain under O,
    paired over people) has an interval clear of zero, in the comparison that flipped (two of three seeds for V1 and V2).
    Otherwise it **changes at the margin**: the reader did not move it much, and the verdict was never firm.
- **What follows** (fixed now; the user decides each).
  - **V6, MTL.** Read for SimCLR and for MAE:
    - **stands:** training from that network stays worth proposing;
    - **pass lost, but both gains' intervals still above zero:** reported as "ahead by less than the margin", with the
      number. The user decides whether that is worth a training run;
    - **an interval reaches zero:** the proposal is withdrawn for that network.
  - **V6, DGM:** reported. Stage 252 already calls SimCLR's DGM pass marginal.
  - **V1:** if the codes read less than the T1 components on MTL too, the line "the codes read MTL as well as the T1
    components" is withdrawn: the old reader had hidden a loss.
  - **V2:** where "above" is lost, "the codes hold at least what FLAIR shows" is withdrawn for that group.
  - **V5 "adds" anywhere:** a 1 mm box model can be proposed. Otherwise 2 mm stays.
  - **V3 and V4:** a change is corrected in its stage's notes and row. Nothing else hangs on them.
  - **Every changed verdict** is marked in its stage's `NOTES.md` and its `HANDOFF.md` row. Every standing one loses the
    note that stage 254 put on it.
  - **The reader:** if no verdict is grid-limited, W is proposed as the standard readout for box reads. Old and new reads are
    never compared with each other.
- **Not here.**
  - **Stage 256** (a code trained on SimCLR's features; session 1ffe2e43, submitted). Its own rules plan a re-read with the
    repaired reader, all sides alike. W is offered for it. Nothing in its folder is touched.
  - **Stage 254's pyramid and the caudate.** That needs overlapping boxes, a stage of its own, and would use W.
  - **Stages 212, 213 and 243.** 212 and 243 compare the same kind and width, so both sides pay alike. Stage 254's note named
    243 by mistake and left out 247; corrected 17 Dec. 213's codes are 218's at 20,000 steps, so 213 follows V1.
- **People and data.** V1 to V4: stage 227's aligned 2 mm bank, 1,014 people. V5 and V6: the 1 mm bank, stage 156's 1,019;
  V6's T1 components come from the 2 mm bank, as in stage 252.
  Own parts and honest training targets are stage 235's.
- **Gates** (any failure stops the job with no verdict).
  - G1: O reproduces the published reads within .002: stage 235's on the 1,014 (T1, FLAIR, three codes), stage 247's (three
    feature sets, two scans) and stage 252's (the T1 bar, the three networks, the two twins). O also gives each published
    verdict again, in the same words (V4 apart, which O never ruled in this form).
  - G2: W held to O's settings equals O within 1e-6, on box 214 for every kind of representation.
  - G3: every feature is finite and every block has the width written here.
  - G4: the networks are stage 252's (its own gate: weights by checksum, a fixed made-up volume within 1e-3).
- **Described, not ruled.**
  - The ventricles (VENT) for every comparison; each measure; the boxes, settings and weights chosen.
  - Every representation's read under O and W. This shows which kinds the old reader had held back.
  - The networks against the T1 box with the whole brain beside it, since a network sees beyond its box.
  - The networks' channels averaged over the box (stage 256's input); the codes computed from FLAIR.
- **Noise, on made-up data before these rules** (`pilot/pilot257.py`).
  - **The wider grid costs nothing.** On curved made-up content N takes its largest gamma in 49–66% of fits (65–82% on
    ADNI's T1). W moves to .03 and .1, never to .3, and reads between .005 less and .011 more (`curved.log`). On linear content the two agree
    within .0015 (`trial.txt`).
  - **O favoured narrow codes.** Stage 252's made-up table at n = 1,019, 56 runs, two groups (`noise.log`): a 32-unit code
    that holds exactly what 64 components hold reads .009 (MTL) and .012 (DGM) above them under O, and −.004 and −.000
    under W. W gives the 64 components .013 more and the codes nothing.
  - **The margins can stay.** When nothing differs, W calls the codes above in 3% of group verdicts and below in 4% (112
    verdicts), and passes a network in none of 112.
  - **Chance flips happen.** When nothing differs, the codes' verdict still changes between O and W in 9% of cases.
  - **W is strict on networks near the mark.** One that truly reads about .05 more passes in 26% of cases (36% under O).
    So a lost pass is weak evidence that a network holds no more. That is why V6 has its middle line above.
  - A first trial of 14 runs gave the codes too much noise for their width, so they held less. It was corrected before the
    56 runs and is kept apart (`runs_trial/`).
  - The pilot has one candidate box. The choice among 256 is not in it and can only add noise.
- **Known before these rules.** Stage 254's reads with N on the 1,014: T1 components .160 (MTL) and .179 (DGM), FLAIR .070 and
  .088, box and whole brain .171 and .238. So V3 and V4 are nearly known. No code, 1 mm or network read with N or W exists.
- **Expectation** (before any result; low confidence for V1 and V6).
  - **V6:** SimCLR stands on MTL (about 3 in 5), MAE on MTL about even. SimCLR's DGM pass is lost (about 3 in 5). T1 gained
    .054 and .035 from the repair. The networks should gain too, since they too were read from one box for both sides.
  - **V1:** DGM stands (9 in 10). MTL changes to "less" (about 2 in 5), because the old reader favoured the narrower codes.
  - **V2:** MTL stands (9 in 10), DGM about 2 in 3. **V3** stands (19 in 20), **V4** stands (9 in 10).
  - **V5:** stands in all four (about 4 in 5). T1 DGM is the likeliest to move.
- **Plain explanations, named first.**
  - A verdict that flips "at the margin" is noise around a threshold, not a finding. With 18 verdicts and the pilot's rate,
    one or two such flips are expected even if nothing differs.
  - The same people, targets and folds are used as before. "Stands" means the reader was not the reason. It is not a
    replication.
- **Limits** (before any result).
  - W is still one kind of reader on 64 components. What the components drop, W cannot find.
  - A box per measure picks among 256 boxes (512 box-and-level pairs for SimCLR and MAE). The choice is made on training
    folds only, so it adds noise, not bias, and a little more of it for the networks.
  - Four fifths of the scored people were in the codes' training set, under both readers alike.
- **The stand-in test must show, before any ADNI run:**
  - with two sides that hold the same, every verdict stands;
  - with curved content that O cannot read planted in one side, the verdict "changes clearly", and in the right direction;
  - a useless second block moves no verdict;
  - content too fine for the grid is called "grid-limited", not ruled;
  - a network's components saved by the GPU job and read by the CPU job give stage 252's reads;
  - each gate stops the job; no ID-like string is in the report.
- **Run and data.** Three Run:ai jobs, submitted only with the user's OK (times from stage 254's speed and stage 252's run):
  - `burden-s257-a` (CPU, 32 cores, 1 to 2 hours): V1 to V5. It does not wait for a GPU.
  - `burden-s257-net` (one GPU of any type, about 1 hour): stage 252's networks run again with its own code, because their
    features were never saved. It writes each box's 64 components per person to `adni/stage257/` (about 1 GB).
  - `burden-s257-b` (CPU, 32 cores, about 1 hour): V6, after the GPU job.
  - **Per-person data stays on the cluster.** Only `score_a.json`, `score_b.json`, the rules texts and the logs come back,
    each checked for subject IDs. The saved components stay until the user says to delete them.
  - Files: `causal/stage257/` here; `stage257/` and `adni/stage257/` in the cluster checkout.

#### Amendments before the build was finished (17 Dec 23:10 to 18 Dec 00:20; no ADNI result exists, nothing submitted)

- **A1, grid-limited needs four readable measures.** A feature set is judged for the grid's end only when at least four of
  the group's measures read above .02 (20 fits). Found on the stand-in: a random twin that held nothing had one measure
  just above .02 and one odd fit of its five, which passed "a tenth" and blocked a verdict about a network.
  - A fit counts as at the grid's end when it takes the largest gamma or the largest alpha.
  - What W says is in the report for every verdict, grid-limited or not.
- **A2, three reports, not two.** `score_codes.json` (V1 to V4), `score_fine.json` (V5) and `score_nets.json` (V6), with
  `rules_a.txt` and `rules_b.txt`. The network job's `components257.json` also comes back: sizes, checksums and the bank's
  subject order as one digest, nothing per person.
- **A3, the stand-in requirement "two sides that hold the same stand" holds only at equal width.** With 32-unit codes that
  hold exactly what 64 T1 components hold, O calls the codes better (+.03) and W calls them no different. That is the old
  reader's error, the one this stage looks for, so the test now expects "changes clearly" there and "stands" where the
  widths are equal.
- **How "clearly" is computed** (the rules gave the principle; this is its code, written before any ADNI result).
  - V1, V2: in at least two of the three seeds, the shift's interval is clear of zero in the direction of the change.
  - V3, V4: the one comparison's shift.
  - V5, V6 (two gains needed): a pass gained is clear when every comparison that newly passes has a clear shift; a pass
    lost, when any comparison that newly fails has one.
- **V4 under O:** O reads the box and the whole brain as one matrix side by side. W reads them as two weighted blocks.

#### The build (17 Dec 22:32 to 18 Dec 00:24; no ADNI data was read)

- **Files** (`causal/stage257/`; checksums: `core257.py` e73cb208a9ed, `score257.py` 748f213df99b, `nets257.py`
  6e0bfe27f85f, `job_s257.sh` b020df4622ec, `submit_s257.sh` 22bfd0454c88, `wait_s257.sh` a8c693a16765).
  - `core257.py`: reader W (`read`), W held to O's settings, the grid-end share, the outcome words.
  - `score257.py`: `codes`, `fine`, `nets`, `rules`. Each old rule runs as its own stage's code: stage 235's words,
    `score241.verdict`, `score247.call`, `score252.better`.
  - `nets257.py`: the GPU job. Stage 252's `extract` and `components`, unchanged; one float32 file per network, level and
    kind (16 files).
  - `test_score257.py`, `run_test257.sh`; `job_s257.sh`, `submit_s257.sh`, `wait_s257.sh` (each takes `a`, `net` or `b`).
- **The stand-in test passes, five parts** (`test_*.log`; code checksums in each last line).
  - **basics:** every old rule at its thresholds; the four outcomes; V6's middle line; W's two-block read equals stage
    254's; W held to O's settings equals stage 235's read.
  - **worlds** (V1 to V4, 1,014 made-up people, through the scorer's own code):

    | world | what is planted | T1 read, O to W (MTL) | result |
    |---|---|---|---|
    | same | T1 and FLAIR hold the same; codes and whole brain nothing | .178 to .228 | all eight stand |
    | narrow | codes hold the same as T1 in half the width | .178 to .228 | codes − T1: O +.03 ("more"), W +.005 ("no different"): V1 changes clearly |
    | curved | a curve in T1's leading components only | −.006 to .301 | V1 "less" and V3 "T1 overstates", both changes clearly; V2, V4 stand |
    | fine | a short wave in one dominant T1 component | −.003 to .846, largest gamma in every fit | V1, V3, V4 grid-limited |

    - G2 and G3 stop the job: a moved reader, a value that is not finite, a block too narrow.
  - **codes**, end to end as a script, on stage 235's stand-in world (109 people, 256 boxes, real file formats): 24
    published reads reproduced exactly; G2 3.1e-13; all eight verdicts stand. A moved read, another published word, a
    reordered bank and a stopped report each stop it with no reads.
  - **fine**, end to end on stage 243's worlds with stage 247's reports (1,019 people, 12 boxes): 18 published
    reads reproduced within 6.5e-16; G2 3.3e-12.
    - Nothing planted: all four stand ("no different"). A useless second block moves no verdict.
    - Planted 1 mm detail that follows the DGM own parts: T1 DGM stands ("adds"), FLAIR stands. T1 MTL changes clearly to
      "adds", and that is right: in that world the DGM own parts themselves predict .045 of the MTL ones (checked
      directly), so the planted detail holds a little of MTL. O read .010 of it and W reads .044.
    - A stopped report, other offsets, a reordered bank and another published word each stop it with no reads.
  - **nets**: stage 252's planted world rebuilt and scored by `score252.py` ("mae reads DGM better"). `nets257.py` saved the
    components and `score257.py nets` gave stage 252's 18 reads from them within 9.0e-10 (every level and average too),
    and all six verdicts stand. An unfinished network job, other people, a changed file and a moved read each stop it.
- **A limit found by the test.** A wave too short to read at all (tried: a quarter of a standard deviation, across two
  components) is not flagged. Neither reader reads it, no measure passes .02, and the verdict stands. "Grid-limited"
  catches content read at the edge of the grid, not content beyond it.
- **Dry run of the submit checks** (`DRY=1 bash submit_s257.sh a|net|b`, read-only): `a` and `net` pass every
  check: the four published reports, the box map and all 26 modules on the cluster are the PC's, every input exists, and
  no job, log or result of stage 257 is there. `b` is refused, as it should be, until the network job's log says DONE.
- **Checked by eye:** one rules text from the 109-person stand-in. There W reads nothing at −.2 to −.3 where O reads −.05
  to −.1: a box per measure, chosen among 256 on about 60 people, overfits. At ADNI's size this cost is not seen: lobar
  thickness, which the boxes hardly hold, read −.008 under O and +.016 under N in stage 254. Where it exists it works
  against the feature set with more candidates, so against SimCLR and MAE (512) in V6, never for them.
- **Time, from the test's speed on the PC** (loaded, so upper ends): `a` about 1.5 to 2 hours, `net` about 1 hour, `b` about
  1 hour. `b` needs `net` finished; `a` needs neither.
- **For stage 256** (session 1ffe2e43, which fixed its re-read on W at 23:40): `core257.read(first, {}, targets, splits)`
  is the reader; `core257.at_grid_end` now carries amendment A1.
- **Not done:** nothing is submitted and nothing is committed. Each of the three jobs needs the user's OK.

#### Submitted (18 Dec 07:14; the user: "Submit them")

- `burden-s257-a` and `burden-s257-net` submitted 07:14, both running by 07:17. Every submit check passed; the code on
  the cluster is the tested code (checksums above).
- `burden-s257-b` is submitted when the network job's log says DONE. The user's OK covers all three.
- `burden-s257-net` finished 08:07 (52 minutes, one A100). Gate G4 passed: the five networks are stage 252's (largest
  difference 4.7e-06 of a map's spread). 16 component files, 1.4 GB, stay on the cluster. `run/components257.json` (sizes,
  checksums, one digest of the subject order) and the log came back; neither holds a subject ID.
- `burden-s257-b` submitted 08:11, running.
- Nothing is committed.

#### Read: job a (18 Dec 09:41; `run/score_codes.json`, `run/score_fine.json`, `run/rules_a.txt`)

**V1 to V4: all eight verdicts stand. V5: not read; the job stopped on gate G2.**

- **Gates, codes part (V1 to V4):** G1: O gives stage 235's 24 published reads exactly and each published verdict again.
  G2: 3.0e-08 over nine feature sets. G3 passed. 1,014 people.
- **No set is at the grid's end** (share 0.00 for all nine sets and three groups). W takes gamma .01 in most fits (T1:
  72%), .03 or more in 3–25%, never .3; alpha above 1 in at most 23%. The wider grid was hardly needed.
- **Reads, O to W** (own parts; VENT described only):

  | feature set | VENT | MTL | DGM |
  |---|---|---|---|
  | T1 components | .182 to .374 | .107 to .157 | .144 to .177 |
  | T1 and whole brain | .273 to .401 | .118 to .167 | .170 to .232 |
  | FLAIR components | .182 to .370 | .053 to .071 | .072 to .087 |
  | codes, seed 42 | .219 to .401 | .117 to .139 | .118 to .115 |
  | codes, seed 1 | .213 to .415 | .122 to .141 | .112 to .131 |
  | codes, seed 2 | .193 to .401 | .116 to .149 | .096 to .113 |

- **Verdicts** (gain under W with its interval; in brackets the gain under O):

  | | comparison | MTL | DGM |
  |---|---|---|---|
  | V1 | codes − T1 (seeds 42, 1, 2) | **stands, "no different"**: −.018, −.016, −.008 (O +.010, +.015, +.009) | **stands, "less"**: −.062, −.046, −.064 (O −.026, −.032, −.048) |
  | V2 | codes − FLAIR | **stands, "above"**: +.068, +.070, +.078 | **stands, "above"**: +.028, +.044, +.026 |
  | V3 | T1 − FLAIR | **stands**: +.086 [.070, .104] (O +.054) | **stands**: +.091 [.062, .117] (O +.072) |
  | V4 | box and whole brain − box | **stands, "closed"**: +.010 [.002, .018] | **stands, "the whole brain still adds"**: +.055 [.037, .074] (O +.026) |

  - **V1 MTL stands narrowly.** The old reader had favoured the codes, as the made-up worlds said it would: the gain
    moved by −.028 [−.048, −.007], −.031 [−.050, −.012] and −.017 [−.037, .000]. Under W the codes sit .01 to .02 below the
    T1 components, two seeds within .004 of the −.02 line. By the rule that is "no different"; it is not "as good as".
  - V1 DGM: the codes' loss to the T1 components about doubles under W (−.05 to −.06).
  - V4 MTL: O in this stage's side-by-side form says "unresolved"; the published "closed" came from R241c's own form.
    W says "closed".
- **V5 (1 mm detail): no verdict.** Gate G2 stopped the fine part after all boxes were read; no V5 read was saved.
  - T1's three sets passed (2.5e-07). FLAIR's 128-component set (the 2 mm part and its width control, side by side)
    differed by 6.7e-04 on box 214, against the rule's 1e-6.
  - G2 measures the largest difference in any one person's prediction, in standard deviations. A difference of 6.7e-04
    can move that box's read by about .001 at most, against V5's .035 margin. But the gate is there to show W's code
    is O's reader when held to O's settings, and it did not show that.
  - Written at 09:47, before job b came back: "the cause is not known", after three made-up attempts on the PC that did
    not reproduce it (independent columns, heavy-tailed columns, a near-identical pair that fell in one fold). Withdrawn
    10:05 by the section below.
  - Until then stage 247's four "no different" verdicts keep stage 254's note.

#### Read: job b (18 Dec 09:46; `run/score_nets.json`, `run/rules_b.txt`)

**V6: no verdict. The same gate stopped it.**

- G4 passed (the 16 component files are the network job's). After all boxes were read, G2 found 3.7e-04 on box 214 for
  the T1 box with the whole brain beside it, again a 128-wide side-by-side set. No V6 read was saved.
- So the stage stands at: **8 verdicts read, all stand; 10 not read** (V5's four, V6's six).

#### Why G2 failed: tied settings taken in a different order (18 Dec 10:05; made-up data, `pilot/g2_ties.py`, `.log`)

- **Reproduced on made-up data; not yet checked on ADNI's box 214.**
- **What happens.** A measure that a 128-wide set does not read takes a setting whose kernel is the identity on the
  fitting rows (gamma .3 or 1 in O's grid). All eight such settings have exactly the same training score. O takes the
  first in its order, alpha .001. Stage 254's `read_chain`, which the check runs, takes the first in its own, alpha 1.
  Every prediction is then zero under both, except for a held person with one near neighbour among the fitting rows.
  That one prediction is exp(−gamma d) y / (1 + alpha), so the two differ by about half of exp(−gamma d) y.
- **Sizes on made-up data** (1,019 people, 26 noise measures, one near pair split between fitting and held rows):

  | columns | the pair's squared distance (typical) | largest prediction difference | largest change of a measure's R² |
  |---|---|---|---|
  | 128 | 23 (256) | 1.5e-03 | 5.5e-06 |
  | 128 | 46 (256) | 1.6e-06 | 5.9e-09 |
  | 128 | 52 (256) | 2.4e-07 | 8.6e-10 |
  | 128 | no near pair | 2.4e-15 | 2.2e-16 |
  | 64 | 25 (128) | 1.9e-11 | 5.1e-14 |

  - In half the fits (61–65 of 130) the two take a different tied setting even with no near pair. It shows only when
    a near pair exists.
- **It fits what ADNI showed.** Only 128-wide sets failed (6.7e-04, 3.7e-04) or came near (2.5e-07, 3.0e-08). Stage 254's
  check on 64-wide sets gave 5.3e-13: at 64 columns only gamma 1 gives an identity kernel, and exp(−d) is nothing.
- **What it means.** The check did not hold W to all of O's settings: O's order among ties was left out. Neither
  reader's arithmetic is in question, and the reads would move by about 1e-5 at most. But the gate as written failed,
  so nothing of V5 or V6 was read or seen.
- **Proposed amendment A4 (not made; needs the user's word).** `core257.held_to_old` takes ties in O's order (alpha
  ascending). G2's tolerance stays 1e-6. If ties are the cause on ADNI, G2 passes; if not, it fails again and says so.
  - Reader W itself (`core257.read`) is not touched, so V1 to V4 stand as read.
  - `score257.py` reads box 214 first, so a second failure costs a minute, not an hour and a half.
  - All five test parts run again on the PC (about 45 minutes), with a new test: a near pair in a 128-wide set.
  - Then two CPU jobs, V5 and V6, about 1.5 hours each. The network features are saved; no GPU job is needed.


#### Amendment A4: the check takes ties in the old reader's order (18 Dec 10:59; the user: "Fix and rerun"; made after a gate failure, before any V5 or V6 read exists)

- **What had been seen when this was written.** V1 to V4's reads and verdicts (above). Of V5 and V6: only the two G2
  numbers (6.7e-04, 3.7e-04) and the names of the sets they came from. No read, gain or verdict of V5 or V6 was saved
  or seen.
- **The change.** `core257.held_to_old` runs stage 254's `read_chain` once per alpha of O's grid and keeps, per fold
  and measure, the first alpha with the best training score. That is O's order among equal scores: the smallest alpha,
  then the smallest gamma. Before, one `read_chain` call took the largest alpha among equal scores.
  - G2's rule and tolerance stay: W's code held to O's settings equals O within 1e-6 on box 214, for every feature set.
  - Reader W (`core257.read`), reader O, and every rule, margin and word are untouched. V1 to V4 stand as read.
- **G2 runs first.** `score257.py` checks box 214 for every feature set before any box is read (V5: both scans before
  either is read). A failure then costs minutes, not an hour and a half.
- **If G2 fails again,** ties are not the cause, or not all of it. The part stops with no reads, as before, and nothing
  more is changed without the user.
- **Not confirmed on ADNI.** The tie explanation rests on made-up data. G2 passing on ADNI under A4 is its test.
- **Test added** (basics): a near pair in a 128-wide set, split between fitting and held rows. There one `read_chain`
  call must sit more than 1e-6 from O (the fault is present), and `held_to_old` within 1e-9 of O (it is repaired).
- **Jobs.** Two new CPU jobs: `burden-s257-c` (V5) and `burden-s257-d` (V6, from the components saved on the cluster).
  New code goes to `stage257/a4/` on the cluster and results to `adni/stage257/a4/`. The stopped reports and the 07:14
  code stay where they are; `as_submitted_0714/` on the PC holds the code and scripts as submitted then.

#### A4 built; submitted before the last test part ended (18 Dec 11:58; the user at 11:44: "Submit early")

- **Code** (checksums: `core257.py` 5f215b58fe5c, `score257.py` ec70f9f30f9b; `nets257.py` 6e0bfe27f85f, unchanged;
  `job_s257_a4.sh` 97c712a5b0ee, `submit_s257_a4.sh` 342e65c3a0d9, `wait_s257_a4.sh` 09ddfe78fe10).
  - `core257.held_to_old`: one `read_chain` call per alpha of O's grid, the first best alpha kept.
  - `score257.py`: `Job.gate` runs G2 (and G3) on box 214 before any box is read; `Job.read` stops if a set did not
    pass it. `read_box` makes the same reads as before.
  - `job_s257_a4.sh`, `submit_s257_a4.sh`, `wait_s257_a4.sh` take `c` (V5) or `d` (V6). The first run's code, scripts
    and test logs are in `as_submitted_0714/`.
- **Tests on this code** (`test_*.log`).
  - **basics** passes (11:01), with the new test: in a 128-wide set with a near twin, `read_chain`'s own order sits
    1.5e-03 from O and `held_to_old` 3.3e-15; 65 of 130 fits took another alpha among equal scores.
  - **codes** passes (11:20): G2 4.5e-14 on 9 sets, before any read; 24 published reads reproduced exactly.
  - **fine** passes (11:57): G2 at most 3.6e-14, both scans checked before either is read; same verdicts as last night.
  - **nets** passes (11:57): G2 9.9e-13 on 18 sets (about 6 minutes on the loaded PC); all six verdicts stand.
  - **worlds:** failed at 11:02 on a fault in the new test, not in the scorer. The test reused a job object whose
    report still held the difference of the deliberate failure before it; a real job ends at a stop. The test was
    corrected and restarted at 11:41. Its gate tests passed: G2 and G3 stop the job, G2 runs before any box is read, and
    a set that did not pass G2 is not read. Its four made-up worlds were still running at submission.
- **Submitted early, by the user's word.** The proposal said all five parts would pass first. Asked how to be quicker,
  I offered to submit once fine and nets passed (they run what the two jobs run), and the user chose that.
  - What is skipped: waiting for the four worlds. They test V1 to V4's verdict logic, which does not run again.
  - If the worlds part then fails for a reason in code the jobs share, the jobs' results are set aside until it is
    understood.
- **Dry run of the submit checks** (11:02, read-only): for both parts every check on the cluster passed. The published
  reports, the box map, the saved components' summary and the modules are the PC's; no job, log or result of `c` or `d`
  exists there.
- **Submitted 11:58** (`EARLY=1 bash submit_s257_a4.sh c`, then `d`): `burden-s257-c` on dgx1-a and `burden-s257-d` on
  dgx1-b, both running at 11:59 with the modules as expected. The code on the cluster is the tested code, in
  `stage257/a4/`; the first run's files in `stage257/` keep their 07:14 dates. Nothing is committed.

#### G2 under A4 on ADNI (18 Dec 12:05; from the two job logs)

- **V5 (`burden-s257-c`): G2 passes.** T1's three sets 2.4e-13, FLAIR's three 5.9e-14. FLAIR's 128-wide set sat at
  6.7e-04 this morning, so the order among equal scores was the cause there. The job reads on.
- **V6 (`burden-s257-d`): G2 fails again, with the same number.** T1 box and whole brain side by side: 3.7e-04, as this
  morning. The part stopped at 12:04 with no reads, six minutes in. The order among alphas is therefore not the cause
  for this set. The cause is not known. The same kind of set passed in the codes part (3.0e-08, 1,014 people).
- By A4's own words nothing more is changed without the user. V6 stays unread.
- **The worlds part passed at 12:10** on the amended code (all five parts now pass; `test_worlds.log`). The early
  submission skipped nothing that failed.

#### Diagnostic of G2 on V6's box 214 (18 Dec 12:20; the user: "Run the diagnostic"; written before it runs)

- **Question.** Under A4, G2 still finds the T1 box beside the whole brain 3.7e-04 from O on box 214, as before A4.
  Is that a different setting chosen (and if so, why), or the same setting computed differently?
- **What it does** (`diag257.py`). score257.py's nets part (the amended code) runs up to its gate on ADNI; the
  diagnostic takes the gate's place and stops there. For each of the 18 feature sets on box 214:
  - G2 as the gate computes it, under the amended check and under the first one; how many fold–measure cells differ;
    how much the difference moves this box's reads (differences only).
  - For every set past 1e-9, each cell that differs: the setting O, the amended check and the first check take; how far
    apart O's and the check's settings score in each code path's own arithmetic; how many settings share the best score;
    each path's prediction at the other's setting against the other's (a different choice, or the same choice computed
    differently); whether the best training score is that of predicting nothing; and how near the people who differ are
    to their nearest fitting row (rank among the fold's held people, squared distance).
- **What it writes.** One file, `adni/stage257/diag/diag.json`: settings, counts, ranks, distances and differences
  between the two code paths. No read, score or gain of any feature set; no row number, no ID. V6 stays unread.
- **Tests** (`test_diag.log`, made-up data and stage 235's stand-in world): on a 128-wide noise set with a near
  twin, the first check's 20 differing cells are each another alpha among exact ties, each path at the other's setting
  gives the other's prediction, and the person who differs is the fold's nearest to a fitting row; the amended check
  there has no cell; a planted change of read_chain's arithmetic shows as cells with the same setting and different
  predictions; end to end through the codes part up to its gate (9 sets), and a second run refuses to overwrite.
- **Files**: `diag257.py` 123d658ba646, `test_diag257.py` 6a106ada4e99, `job_diag257.sh` f0d72c6d5be0, `submit_diag257.sh` 7e752b613f8d, `wait_diag257.sh` 0a7a7c564ca5.
- **Job:** `burden-s257-diag`, CPU, 20 cores, about 10 minutes. The submit checks' dry run passed at 12:19.

#### Diagnostic: the result (18 Dec 12:26; `run/diag/diag.json`, `run/diag/logs/stage257-diag.log`; no subject ID in either)

- **Ran 12:20–12:25 on ADNI, box 214, 1,019 people, 18 feature sets.** Its own checks hold: its tables give O, the
  amended check and the first check again within 1.5e-13; O's scaling and read_chain's agree within 3.6e-15; every
  feature is float64.
- **Two sets differ under the amended check, each in one fold, one measure and one person:**

  | set | width | fold, measure | O's setting (alpha, gamma) | the check's | score gap, O's arithmetic | read_chain's | difference |
  |---|---|---|---|---|---|---|---|
  | T1 box + whole brain | 128 | 4, DGM ST53SV | .001, .3 | .1, .3 | 0 (2 settings tie exactly) | 4.3e-19 | 3.7e-04 |
  | simclr 4mm | 64 | 4, DGM ST16SV | .001, 1 | 1, 1 | 0 (4 tie exactly) | 2.2e-19 | 7.5e-07 |

  - **The same setting gives the same prediction:** each path at the other's setting gives the other's prediction within
    1.8e-17. Over all 24 settings the two paths' training scores agree within 6.4e-15. Neither reader computes anything
    differently.
  - **The choice is decided by rounding.** In O's arithmetic the two settings score exactly the same, and O takes the
    first. In read_chain's they are one rounding step apart (4.3e-19 = 2^-61 and 2.2e-19 = 2^-62, the smallest gap a
    number of that size can show), so the check takes the larger alpha as strictly best. Eight (T1 + whole brain) and four
    (simclr) settings lie within 1e-12 of the best in both arithmetics.
  - **It is the measure no setting reads:** the best training score is that of predicting nothing.
  - **It shows in one person:** the fold's held person nearest to a fitting row (squared distance 19.6; the median held
    person's nearest is 140, a typical pair 250). Their prediction moves by 3.7e-04 sd.
  - **What it moves:** that measure's read on this box by 1.4e-06; the DGM group's by 1.8e-07; VENT and MTL by nothing
    (1e-17). The simclr cell, below G2's 1e-6, moves the DGM read by 4e-11.
- **A4 did its part:** under the first check four more sets differed (anatomix 2mm 1.5e-05, simclr 8mm 1.2e-06, simclr 4mm
  averaged 1.2e-07, mae 4mm averaged 5.4e-09); under A4 they agree within 2.3e-13. The other 14 sets agree within 7e-12.
- **What it means.** G2 asks that the check's predictions equal O's within 1e-6 after each path chooses its own setting.
  Where settings tie up to rounding, no order rule can promise that: which one wins depends on the last bit of each
  path's arithmetic. The cause of both G2 failures is now known on ADNI, and it is not a fault in either reader. V6 is
  still unread; nothing of it was seen.
- **Proposed amendment A5 (not made; needs the user's word).** G2 passes a set when every prediction agrees within 1e-6,
  as now, or when every fold–measure cell past 1e-6 meets all three of:
  1. O's setting and the check's setting score within 1e-12 of each other in both arithmetics (a tie up to rounding);
  2. at each of the two settings, each path gives the other's predictions within 1e-9;
  3. over all 24 settings, the two paths' training scores agree within 1e-12.
  - Cells passed this way are listed in the report. Anything else stops the part with no reads, as before.
  - Reader W, reader O and every rule, margin and word stay as they are. V5 is not affected (its G2 passed).
  - Cost: the gate code (from `diag257.py`), a test, all five test parts again on the PC (about an hour), then one CPU
    job for V6 (about 1.5 hours).

#### Amendment A5: G2 also passes ties up to rounding (18 Dec 12:32; the user: "Make A5 and rerun"; made after the diagnostic, before any V6 read exists)

- **What had been seen when this was written.** V1 to V4's reads and verdicts; the diagnostic's numbers (above). Of V5 and
  V6, no read, gain or verdict.
- **The change.** G2 passes a feature set when every prediction agrees within 1e-6, as before, or when every fold–measure
  cell past 1e-6 meets all three of:
  1. O's setting and the check's setting score within 1e-12 of each other in both code paths' arithmetic;
  2. at each of the two settings, each path gives the other's predictions within 1e-9;
  3. over all 24 settings of O's grid, the two paths' training scores agree within 1e-12.
  - O's setting is the first best in core235's own scores; the check's is the one the amended check took.
  - The cells passed this way are listed in the report (`g2`, "ties up to rounding (amendment A5)"). Anything else
    stops the part with no reads, as before, and its message says the cell is not a tie up to rounding.
  - Reader W (`core257.read`), reader O and every rule, margin and word stay as they are.
- **V5 is not rerun.** Its G2 passed under A4 without any cell past 1e-6, so A5 would change nothing there.
- **Job.** `burden-s257-e`, V6 only, CPU, from the components saved on the cluster. Code goes to `stage257/a5/`
  on the cluster and results to `adni/stage257/a5/`. The 11:58 code, scripts and test logs are in
  `as_submitted_1158/` on the PC; on the cluster `stage257/a4/` and its results stay as they are.

#### Read: V5 under A4 (18 Dec 12:50; `run/a4/score_fine.json`, `run/a4/rules_c.txt`, `run/a4/logs/stage257-c.log`; no subject ID in any)

- **`burden-s257-c` ran 11:58–12:48** on dgx1-a. Gates: G1, 18 published reads within 1.6e-14 and the published words; G2,
  2.4e-13 (6 sets, before any read); G3 passed. No set is at the grid's end (share 0.00 for all six sets and groups).
- **Reads, O → W** (VENT / MTL / DGM; 1,019 people):

  | set | T1 | FLAIR |
  |---|---|---|
  | 2 mm part (64) | .171 → .359, .102 → .151, .140 → .168 | .161 → .332, .046 → .054, .060 → .071 |
  | 2 mm and 1 mm-only parts (64 + 64) | .180 → .359, .097 → .148, .125 → .166 | .151 → .331, .030 → .052, .061 → .070 |
  | 2 mm part, 128 (width control) | .160 → .357, .089 → .147, .118 → .167 | .152 → .324, .039 → .058, .066 → .080 |

- **V5: all four verdicts stand ("no different").** W's gains of the two parts together:

  | | over the 2 mm part | over the width control |
  |---|---|---|
  | T1 MTL | −.003 [−.007, +.001] | +.001 [−.005, +.007] |
  | T1 DGM | −.002 [−.004, .000] | −.002 [−.008, +.004] |
  | FLAIR MTL | −.002 [−.004, +.001] | −.006 [−.013, +.001] |
  | FLAIR DGM | −.002 [−.004, +.001] | −.010 [−.018, −.002] |

- **What changed under W.** O made width cost reads: T1's 2 mm part at 128 components read below the same part at 64
  (DGM −.022 [−.040, −.004], MTL −.013). Under W that cost is gone (DGM −.000, MTL −.004). So O's "no different" could
  have hidden a small gain behind the width cost; W finds none. Beside the 2 mm part, the 1 mm-only part adds nothing,
  to within about .007.
- **What follows (the rules).** V5 says "adds" nowhere, so no 1 mm box model is proposed; 2 mm stays. Stage 247's
  verdict loses stage 254's note.
- **The stage now stands at 12 of 18 verdicts read, all stand.** V6's six wait for its rerun under A5.

#### A5 built and tested (18 Dec 13:46)

- **Code** (checksums: `core257.py` 5b70bbf8b24d, `score257.py` 811d98bc40bb, `nets257.py` 6e0bfe27f85f unchanged;
  `job_s257_a5.sh` 02dc8fd6eb2c, `submit_s257_a5.sh` 540f1d4328c1, `wait_s257_a5.sh` ebe3d891e0c3).
  - `core257.rounding_ties` with `old_tables` and `chain_tables` (as in `diag257.py`); `score257.read_box` runs it
    for any set past 1e-6 on G2's box; `Job.gate` passes the set only if every such cell is a tie up to rounding, lists
    the cells in the report, and otherwise stops with "not a tie up to rounding". `core257.read` is unchanged.
- **All five test parts pass on this code** (12:35–13:45; `test_*.log`).
  - **basics:** on the near-twin world the first check's 26 cells past 1e-6 are ties up to rounding (score gaps 0);
    a planted change of read_chain's arithmetic (solutions times 1 + 1e-4) is not (7 cells).
  - **worlds:** the gate passes a box beside the whole brain with near twins, the first check standing in: 49 cells
    in T1, FLAIR and T1 + whole brain, largest difference 1.1e-01, listed in the report. A moved reader still stops
    the job. The four made-up worlds give the same verdicts as before.
  - **codes, fine, nets:** as before (G2 at most 9.9e-13; every published read reproduced; every gate stops its part).
- **Submitted 13:46** (`bash submit_s257_a5.sh e`; every check passed): `burden-s257-e`, running at 13:46. **G2 passes
  under A5 at 13:50:** the largest difference is the known 3.7e-04, and its one cell past 1e-6 (the T1 box beside the
  whole brain, fold 4, DGM ST53SV) is a tie up to rounding; the simclr cell (7.5e-07) is below 1e-6. The job reads on.

#### Read: V6 under A4 and A5 (18 Dec 15:03; `run/a5/score_nets.json`, `run/a5/rules_e.txt`, `run/a5/logs/stage257-e.log`; no subject ID in any)

- **`burden-s257-e` ran 13:46–14:59.** Gates: G1, 18 published reads within 5.7e-07 and the published words; G2, 3.7e-04
  (18 sets, before any read), its one cell past 1e-6 a tie up to rounding (A5); G3 and G4 passed. No set a verdict uses is
  at the grid's end (largest share .04, anatomix averaged on DGM; the bar is a tenth).
- **Reads, O → W** (MTL / DGM; each network at its best level per measure; 1,019 people): T1 components .100 → .152,
  .140 → .169; anatomix .092 → .106, .166 → .171; MAE .162 → .218, .181 → .245; SimCLR .173 → .242, .191 → .278.
- **V6: five stand, one changes clearly.**

  | verdict | published | W | gain over T1 components (W) | gain over the random twin (W) |
  |---|---|---|---|---|
  | anatomix MTL | not better | not better | −.046 [−.064, −.029] | +.079 [+.061, +.096] |
  | anatomix DGM | not better | not better | +.003 [−.021, +.025] | +.149 [+.125, +.173] |
  | MAE MTL | better | better | +.066 [+.051, +.082] | +.140 [+.123, +.157] |
  | **MAE DGM** | **not better** | **better (changes clearly)** | **+.076 [+.056, +.097]** | +.083 [+.063, +.103] |
  | SimCLR MTL | better | better | +.091 [+.075, +.108] | +.164 [+.145, +.183] |
  | SimCLR DGM | better | better | +.110 [+.088, +.130] | +.116 [+.093, +.139] |

- **The change.** Under O, MAE's DGM gain over the T1 components was +.041, under the .05 margin (its gain over the twin,
  +.055, already passed). Under W it is +.076; the shift is +.035 [+.015, +.055], clear of zero. Read with a box per
  measure, MAE gains more from the repair than the T1 components do (.181 → .245 against .140 → .169). The box choice
  among more candidates (256 boxes × 2 levels against 256) costs the networks, not the T1 side, so the pass is not the
  choice. Its interval's lower end (.056) is above the margin itself.
- **Described.** SimCLR's DGM pass, called marginal in stage 252, is not marginal under W: +.110 over the T1 components,
  and +.051 [+.028, +.073] over the T1 box with the whole brain beside it (O: +.016 [−.007, +.038]). anatomix now reads
  MTL clearly below the T1 components (−.046; O −.008), with the same words.
- **Expectation.** SimCLR on MTL stood (said 3 in 5) and MAE on MTL stood (said even). SimCLR's DGM pass was expected lost
  (3 in 5): wrong, it grew. No MAE DGM change was foreseen.

#### Stage 257's reading (18 Dec 15:03)

- **17 of 18 verdicts stand; one changes clearly: stage 252's MAE on DGM, "not better" → "better".** None is
  grid-limited.
- **What follows, by the rules (the user decides each):**
  - **V6, MTL:** both SimCLR and MAE stand, so training from either stays worth proposing.
  - **V6, DGM (reported):** MAE now passes DGM too; SimCLR's DGM pass is firm, not marginal.
  - **V1, V2:** nothing withdrawn (all stand).
  - **V5:** nowhere "adds", so 2 mm stays.
  - **Changed verdict marked:** stage 252's `NOTES.md` and its `HANDOFF.md` row. The standing ones lose stage 254's note
    (row 254).
  - **The reader:** no verdict is grid-limited, so **W is proposed as the standard readout for box reads.** Old and new
    reads are never compared with each other.

#### Decision: W is the standard box reader (18 Dec 20:50; the user: "Adopt it")

- From now on box reads use W: `core257.read(first, seconds, targets, splits)`, that is stage 254's `read_chain` (alpha
  up to 100, one weighted kernel per block, a box per measure) with gamma up to .3. A new scorer saves the chosen settings
  and flags both ends of every grid.
- Old reads (`core235`, `score212`, `crop_gate.GRID`) are never set beside W's. A verdict that must be compared with an
  old one is re-read with W on both sides, as here.
