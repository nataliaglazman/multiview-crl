# Stage 258: rules and readings

Claimed 17 Dec 22:24 by desktop session 25b1445a, after it checked two claims of a Codex review against stage 248. The
user's words: "Correct and measure" (to "Should I mark stage 248's 'near' reading withdrawn wherever it's recorded?").
Rules written 22:30; built and tested 22:38; C (synthetic, described) read 22:37; submitted 22:42 on the user's
"Submit it" (`burden-s258`); read 23:39: R258 "near".

### Stage 258: where did stage 248's swapped-in neighbours sit? (no training; one CPU job; written 17 Dec 22:30, before any code or result)

- **Why.** Stage 248 found that the stored gauge swapped about a quarter of each ADNI code batch (R248a: the median
  subject kept 22–25 of its 31). It read the swapped-in subjects as "just beyond" the intended 31 from K, which cannot
  see them (stage 248's correction 1). This stage reads their own ranks.
- **Terms** (stage 248's, plus these):
  - **Kept and swapped-in.** Of a subject's 31 stored-gauge neighbours, those also among its 31 recomputed-gauge
    neighbours are kept; the others are swapped-in. A swapped-in subject's rank in the recomputed code is 32 or more
    (stage 248's `rank_matrix`: rank 1 is the subject's nearest other subject, distances as the rebuild computes them).
  - **S:** the median rank of all swapped-in subjects at one checkpoint, pooled over the 1,121 training subjects
    (about 7,000–8,000 swaps). **S90:** their 90th percentile. If the swapped-in subjects were drawn at random from
    the 1,089 others, S would be about 576.
  - **F62 and F112:** the share of swapped-in subjects ranked within 62 (twice the batch) and within 112 (a tenth of
    the training subjects).
  - **Reach:** per subject, the largest rank among its 31 stored-gauge neighbours (how far down the recomputed ranking
    its batch reached); median and 90th percentile over subjects.
  - **Mean rank:** per subject, the mean rank of all 31 stored-gauge neighbours. Unlike K, it moves with the
    swapped-in subjects. Median over subjects.
  - **Distance ratio:** a swapped-in subject's distance to the subject over the subject's distance to its 31st nearest,
    both in the recomputed code as the rebuild measures them. In 15–30 effective dimensions distances crowd together,
    so a rank far down may be only a little farther away. The same ratio at ranks 62, 112 and 560 gives the scale.
- **Checkpoints:** stage 248's. **A (the rule):** stage 220's CV seeds 42, 1, 2 at the nine rebuild checkpoints,
  2,000–18,000. Step 20,000 of A, **B** (stage 131's finals) and **C** (stage 97's ten synthetic 10-unit runs, PC,
  no ADNI data) are described.
- **References** (every checkpoint):
  - **Gauge noise, S_b:** the swapped-in subjects of stage 248's 20 bootstrap gauges (the same resamples: seed 248,
    drawn in the same order) against the full recomputed gauge, ranked the same way; S_b is the median pooled over the
    resamples. It is the null at the real n on the real codes: where honest estimation noise in the gauge sends swaps.
  - **Training's drift, S_T:** the subjects that enter a subject's recomputed 31 between one checkpoint and the next
    (2,000 steps later), ranked in the earlier checkpoint's recomputed code.
  - **Random:** about 576.
- **Rule R258 (A, the nine rebuild checkpoints):**
  - **"near":** S ≤ 62 at all nine checkpoints in all three seeds. The typical swapped-in subject was among the
    subject's 62 nearest: the swaps came from just beyond the batch.
  - **"far":** S ≥ 112 at 5 or more of the nine checkpoints in at least 2 of 3 seeds. The typical swapped-in subject
    lay outside the subject's nearest tenth (stage 248's "far" size).
  - **"in between":** anything else.
- **Plain explanations, named now:**
  - **Edge swaps.** Neighbour sets are fragile where the 31st and the next few sit at nearly the same distance; small
    changes swap them for ranks just past 31 (near). Gauge noise keeps 29–30 of 31 (stage 248), so the sets are not
    very fragile; S_b shows where its few swaps land.
  - **A smooth distortion.** The stored gauge shifts and rescales each pooled feature (median shift .12–.40 SD) before
    a smooth head, moving every subject a little: mostly near, S modestly above 31.
  - **Large moves of some subjects.** Features with large gauge errors (90th percentile shift up to 1.7 SD) or the head's
    kinks can move some subjects far: a long tail (S90 large), S modest. A subject that itself moved would lose most
    of its batch (O ≤ .5), which stage 248 found in at most 2.1% of subjects.
  - **Crowded distances.** Far in rank may be close in distance; the distance ratio reads that, described.
  - **CPU against GPU arithmetic:** stage 248's gates bound it (no TF32 on CV's V100s); gate G0 reruns stage 248's
    figures.
- **Gate G0 (A and B).** Every stage 248 figure this job recomputes equals stage 248's `score.json` at every
  checkpoint: O's and K's median and quartiles, the share with O ≤ .5, the intended rank and gauge noise's four figures
  exactly; O's and K's means within .001; top-1 on all training subjects under each gauge within .002. A failure in A
  stops the reading; one in B withholds B. Stage 248's G1 (logs) and G2 (exports) passed on the same code path, so
  no validation images are read. C's figures are compared with stage 248's `run/synthetic.json` and described (C ran
  on the PC's GPU, whose convolutions need not repeat bit for bit).
- **Stand-in test (G1, before submission; PC, CPU):**
  - on a copy of stage 248's stand-in run (64 made-up subjects, checkpoints at steps 4, 8, 12): every stage 248
    figure equals stage 248's test `score.json` (G0 passes), and the swapped-in ranks equal a direct recomputation;
  - G0 fails on a stage 248 score with one figure moved by one neighbour's worth;
  - on made-up ranks, swaps planted at known ranks are read back exactly; a code against itself has no swaps and is
    reported as such; the rules read made-up S values as written, edges included;
  - no planted subject ID reaches the outputs.
- **Expectation** (written now, low confidence): "near", S about 40–60 with a tail (S90 about 100–250), distance
  ratios under 1.1. C: higher S than A (C kept fewer).
- **What follows** (fixed now):
  - **"near":** stage 248's description returns as measured: three quarters of each batch kept, the swapped-in
    quarter from just beyond (S quoted).
  - **"far":** the ADNI recipe's batches are described as about three quarters neighbourhood and a quarter from
    outside the nearest tenth; stage 253's reading notes that CV's batches differed from G's that way.
  - **"in between":** described with S, S90 and the distance ratio.
  - No training decision waits on it: stage 253 runs either way.
- **Described:** S90, F62, F112, reach, mean rank, distance ratios, S_b, S_T; step 20,000; B; C; how S follows O over
  checkpoints.
- **The job.** One CPU-only Run:ai job, `burden-s258` (32 cores), about an hour: the 33 checkpoints, `bank_n4_96`'s
  training images and stage 248's `adni/stage248/score.json`. It writes `adni/stage258/score.json` and `rules.txt`;
  only those and the job log come back, each checked for a subject ID. C runs on the PC (`run/synthetic.json`).
  Submitting needs the user's OK.

- **Built (17 Dec 22:38, desktop session 25b1445a; not submitted).**
  - Files (`causal/stage258/`): `swap258.py` (a76d9cba3df2), `test_swap258.py` (79208101a622), `job_s258.sh`
    (13f5544481a2), `submit_s258.sh` (3c854e8c0b6d), `wait_s258.sh` (f3197a4a9789, stage 248's watcher with the
    number changed). `swap258.py` takes the codes, gauges, neighbours, ranks and resamples from stage 248's
    `overlap248.py` (5801877854e0, unchanged; the submission checks the cluster's copy is identical).
  - **The stand-in test passes, 36 of 36** (`test_swap258.log`), on a copy of stage 248's stand-in run (64 made-up
    subjects; copied from session c9201e90's scratchpad, which was only read):
    - every stage 248 figure of that run's test score is reproduced exactly at steps 4, 8 and 12 and on the drift (G0
      passes), and the swapped-in ranks equal a recomputation through `features()` and `recalibrated_pool`;
    - G0 fails on each figure moved by one neighbour's worth (O's and K's medians, O's mean by .0013, stored top-1 by
      .003, gauge noise's lowest O, a drift) and on a checkpoint with no stage 248 figure;
    - swaps planted at ranks 40–47, 150–157, and 33–36 with 250–253 read back exactly (S 43.5, 153.5, 143), while stage
      248's K reads 16 for all three; a code against itself has no swaps;
    - the rules read made-up S values as written, the edges 62 and 112 included;
    - no planted subject ID reaches `score.json` or `rules.txt`, and a report holding one is not written.
  - **One reading the rules did not state, fixed now, before any ADNI result:** a checkpoint with no swaps at all has
    no S; it counts as within 62 and never as 112 or more. It cannot arise where O is about .75.
  - **`DRY=1 bash submit_s258.sh` passes (22:38).** Every input is on the cluster (30 CV checkpoints, 3 stage 131
    checkpoints, their reports, the bank's training arrays, stage 248's `score.json`). The modules match, Run:ai is
    logged in, and there is no `burden-s258` job, no `adni/stage258` and no `logs/stage258.log`. Nothing was copied
    or submitted.
  - **Timing:** stage 248's job made the same passes plus 275 validation subjects in 63 minutes on 32 CPU threads;
    this one should take under an hour.
  - **To submit (needs the user's OK):** `bash out/burden_feasibility_20261102/causal/stage258/submit_s258.sh` from
    the repo root. It repeats the checks, copies `swap258.py` and `job_s258.sh` to the cluster's `stage258/`, submits
    `burden-s258` and starts `wait_s258.sh` (PID in `run/wait.pid`), which copies back `score.json`, `rules.txt` and
    the log.
- **C read (17 Dec 22:37; PC, synthetic, described only; `run/synthetic.json`, `run/synthetic.txt`).** Stage 97's ten
  10-unit runs at step 20,000, 2,000 training subjects, the PC's GPU with 6 threads as in stage 248's C.
  - **G0 passes in all ten:** stage 248's synthetic figures are reproduced exactly.
  - **S 49–68 (median of the ten 57), S90 92–166; F62 .45–.71, F112 .77–.95.** The gauge's own noise swaps at the
    edge (S_b 32–33, 90th percentile 36–37), so the stored gauge's swaps are not edge swaps. The typical swapped-in
    subject sat at about twice the batch's rank, and one in ten beyond rank 92–166. Read by R258's words (described
    here), 9 of 10 runs are "near"; seed 67, which kept the fewest (O .484), reads S 68.
  - **In distance they sat close.** A swapped-in subject's median distance is 1.08–1.13 times the subject's 31st
    nearest (90th percentile 1.21–1.32). For scale, rank 62 sits at 1.11–1.14, rank 112 at 1.23–1.28 and rank 560 at
    1.71–1.94.
  - Mean rank of all 31 (median subject) 26.5–49.2, against 16 for the intended batch; reach (median subject) 94–196.
  - C has 2,000 training subjects against ADNI's 1,121. At equal distances ranks grow with the number of subjects, so
    C's ranks do not carry over to A's scale. C keeps one checkpoint per run, so it has no drift reference.
  - What this says of stage 248's withdrawn C sentence ("the rest sat just beyond them"): about 60% of each synthetic
    batch was the intended 31, and the other 40% came from ranks typically around twice the batch, a little farther
    away in distance (about a tenth) than the 31st.
- **Submitted 17 Dec 22:42 on the user's "Submit it"** (`burden-s258`, CPU, 32 cores; checks repeated and passed;
  `swap258.py` a76d9cba3df2 and `job_s258.sh` 13f5544481a2 copied with matching checksums). Running at 22:42 on 32
  threads with torch 2.3.1, as stage 248's job, and the expected modules: 33 checkpoints, 1,121 training subjects.
  `wait_s258.sh` (PID in `run/wait.pid`, log `run/wait.log`) copies back the aggregates.
  - **Noted before any result:** this node shows 256 CPUs where stage 248's showed 80, so its CPU kernels may differ.
    A rare neighbour flip from that could move one of G0's exact figures; G0 is read as written either way.

### Reading (17 Dec 23:39, desktop session 25b1445a; `run/rules.txt`, `run/score.json`; the rules of 22:30)

- **The job** ran 22:42–23:33 on 32 CPU threads (torch 2.3.1): 33 checkpoints, 1,121 training subjects. Only
  `score.json`, `rules.txt` and the log came back, each checked for subject IDs (none). The verdict was recomputed
  from `score.json` apart from the job's summary and agrees.
- **Gate G0 passes** in A and B. Every stage 248 figure this job recomputes is exact (largest difference 0), means,
  top-1 and training's drift included. The node's different CPUs (noted at submission) changed nothing.
- **R258: "near."** At the 27 rule checkpoints S is 41–48, so at or under 62 at every one. The typical swapped-in
  subject was the subject's 41st–48th nearest in the exported code. S90 64–94: nine in ten sat within rank 94. F62
  .72–.89, F112 .94–.99.
- **Against the references.** The gauge's own noise swaps at rank 33 (S_b 33 at every checkpoint, 90th percentile
  35–39), so the stored gauge's swaps reach about 10–15 ranks further than noise. Over 2,000 steps, training's drift
  brings in new neighbours from median ranks 40–55: the stored gauge's swaps came from about as far as training's
  own movement does. Random swaps would read about 576.
- **In distance they sat close.** A swapped-in subject's median distance is 1.035–1.051 times the subject's 31st
  nearest (90th percentile 1.10–1.15). For scale, rank 62 sits at 1.11–1.12, rank 112 at 1.23–1.26 and rank 560 at
  1.80–1.93 (CV, first checkpoint).
- **Expectation** ("near", S about 40–60, S90 about 100–250, ratios under 1.1): right on the verdict, S and the
  ratios; the tail is shorter than expected (S90 64–94). C higher than A (S 49–68 against 41–48): right, though C's
  ranks are among 2,000 subjects.
- **Described.**
  - Step 20,000 of A: S 45–47 (S90 79–89). B (stage 131's finals): S 48, 42, 44 (S90 90, 68, 75). B's distances are
    more crowded (rank 560 at 1.45–1.46 times the 31st).
  - S follows O closely (Spearman −.97 over A's 30 checkpoints): where fewer were kept, the swaps came from a little
    farther. S rises over training (+.72 with the step), from 41–43 at 2,000–8,000 to 44–48 at 14,000–18,000.
  - Mean rank of all 31 (median subject) 19.5–25.2, against 16 for the intended batch; reach (median subject) 58–91;
    6.0–9.2 swaps per subject.
- **What follows (fixed at 22:30): stage 248's description returns as measured.** About three quarters of each ADNI
  code batch was the subject's 31 nearest in the exported code. The swapped-in quarter came from just beyond:
  typically its 41st–48th nearest, about 4–5% farther away than the 31st.
