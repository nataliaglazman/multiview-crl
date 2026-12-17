# Stage 221: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 221: on ADNI, what content features do the per-box T1–FLAIR codes hold, box by box, are they the same across seeds, and what do they track? (no training; one CPU job; rules written 15 Dec 13:46 (first written by mistake into stage 219's folder; moved here 15 Dec 13:47), before any of its code and before any result; the user asked "how do we extract features from the readout codes in this? and can we run causal discovery with them", then said "yes" to writing the rules for the feature extraction first)

- **Why.** Each box's code (32 numbers per scan) has so far been read as a whole block. The theory identifies a box's
  shared content only up to an invertible mixing of its units, so single units mean nothing. A causal analysis needs
  a small number of features per box that are content (both scans agree on them), the same across seeds, and named.
- **The codes:** the per-box T1–FLAIR codes of seeds 42, 1 and 2 at 160,000 steps (stage 218's exports). If either of
  stage 218's verdicts reads "longer training lowers it", the 80,000-step codes (stage 216's) are used instead. This
  choice is fixed before stage 218's result.
- **Content features, per box and seed, without labels:**
  - the box's T1 code and FLAIR code, each unit standardized with the training split's mean and spread;
  - canonical correlation between the two (ridge 1e-3 on each side's covariance), fitted on the bank's training split
    (1,121 subjects, the codes' own training subjects);
  - each component's cross-scan correlation measured on the held-out val and test splits (431 subjects);
  - a component is **kept** when its held-out correlation is at least .20 and above the 99th percentile of 200
    shuffles of the held-out subjects' pairing; *withdrawn by amendment A1 (15 Dec 14:47, before any result): the
    paper's shared-part test, .5 and the 95th percentile;*
  - the box's content features are the kept components' T1-side scores, for every bank subject. They stay on the
    cluster for the causal stage (`adni/stage221/features_s{seed}.npz`). *Withdrawn by A1: the features are the
    chart's code at the box's label-free width.*
- **Rule R221** (whether the features go on to causal discovery):
  - **(a) content:** in every seed, at least half the 256 boxes keep at least one component;
  - **(b) the same across seeds:** for each box that keeps components in all three seeds, one seed's kept features
    predict another seed's first feature (linear, fitted on the training split, R² on held-out subjects), averaged
    over the six ordered seed pairs. The median over those boxes is at least .70; *withdrawn by A1: one seed's
    block predicts the other seed's whole block (kernel ridge), as a block is identified only up to an invertible
    map;*
  - both: **"the features go to the causal stage"**; otherwise **"they do not"**, and the stage returns to the user.
- **Naming (described; labels never build the features):** on stage 156's 1,019 subjects, each kept feature's
  correlation with:
  - the 37 FreeSurfer measures (as in every stage) and their own parts;
  - age, sex, the acquisition one-hots (cross-validated linear R²);
  - the clinical and fluid labels stage 156 keeps (MMSE, ADAS-13, CDR-SB, APOE4, p-tau217, Aβ42/40, tau PET,
    CSF and others; each on the subjects who have it).
  - Reported per box: its best-matching own part and measure, with r. Also, per FreeSurfer group, the boxes whose
    features match it best.
- **Described:**
  - the content width map (kept components per box);
  - how global each box's first feature is (cross-fitted R² from the first five components of all boxes' first
    features);
  - the anchors: box 214 (left hippocampus and amygdala), box 121 and box 028 (putamen), and the ventricle boxes.
    Stages 212–216 chose these boxes with labels, so they check the naming and are not discoveries.
- **Expectation, before any result:** most boxes keep one to a few components; first features agree across seeds
  (R² above .7); box 214's first feature tracks hippocampus or the temporal horn; many boxes' first features are
  global (head size, overall atrophy).
- **What follows.** "Go": rules for a layered causal discovery on a few dozen named box features with the clinical
  variables (the user decides). "Do not": the per-box codes are not stable or content-like enough for causal use.
- **Run.** One CPU-only Run:ai job (16–32 CPUs), after stage 218's exports exist, submitted only with the user's OK.
  Only `score.json`, `rules.txt` and the log come back, each checked for a subject ID.

#### Stage 221 built and stand-in tested (15 Dec 14:02, this session; waits for stage 218's result and the user's OK)

- **Files** (sha256, first 12): 162066d2f309 score221.py;d64caefa9185 test_score221.py;4f6549d8a24c job_s221.sh;4e55812b0b6d submit_s221.sh;e30d3dd28c8c wait_s221.sh;
- **`test_score221.log` passes:**
  - two latents shared by a box's two views through different mixings keep exactly components 0 and 1 (held-out r
    .99); the features rebuild the latents (held-out R² above .9); a box with nothing shared keeps none (largest
    held-out r .11);
  - mixings of the same latents agree across seeds (R² .976), unrelated features do not (−.008); a shared factor
    reads as global (.89), a box's own factor does not (−.01);
  - R221 needs both lines; the codes switch to 80,000 steps when stage 218 reads "lowers it";
  - end to end on stage 213's stand-ins; a stopped stage 218 and a non-finite code each stop the job.
- The job and watcher were made from stage 217's. Stage 217's job prints "score212.py exited" if its scorer writes
  nothing, a label it inherited from stage 212's; it never fired. Stage 221's says score221.py.

#### Amendment A1 (15 Dec 14:47, before any code ran on ADNI and before any result): the number of latents per box

- **Why.** The user asked: "what about the fact that we need to find the correct number of latents per block for
  identifiability? can we work that in?" The paper's construction says a wide code holds the shared content (T1) and
  that a chart at the right width makes it one-to-one (T3); the label-free width is the smallest chart width that
  rebuilds the wide code's shared part within .10 (M5). The per-box codes have 32 units, far more than a box's
  content, so each box needs its own width and chart.
- **Changes, every one the paper's procedure reused unchanged:**
  1. **Shared part per box and seed:** stage 90 B''s \`adni_width.unseen_variates\` (chart_check's standardization and
     CCA, ridge 1e-3, fitted on four fifths of the training split): a direction is kept when its cross-scan
     correlation on the held-out val and test subjects beats both .5 and a shuffled pairing's 95th percentile.
  2. **Width per box and seed:** chart_check's chart (an MLP k → 128 → 128 → u → 128 → 128 → k shared by the views,
     AdamW, early stopping on the remaining fifth, 5 restarts) at u = 1, 2, … in turn, each with chart_check's
     *(5 restarts and the open-ended widths withdrawn at 14:47, before any result: 3 restarts and widths 1–8;
     see the note below)*
     certificate on the held-out subjects. The box's width is the first u whose worst-direction 95% bound is at most
     .10 (M5, stage 84 B's rule). If no u below the number of shared directions s meets it, the width is s and the
     features are the shared variates themselves (no compression). Width 1 is charted too (stage 90 started at 2),
     since a box may hold a single latent.
  3. **Features:** the chart's code at the box's width, T1 view; every bank subject; they stay on the cluster.
  4. **Rule R221:** (a) unchanged in spirit: in every seed at least half the boxes keep at least one shared direction;
     (b) for each box with a shared part in all three seeds, kernel ridge (RBF, inner grid, fitted on the training
     split) predicts one seed's whole block from another's, R² on the held-out subjects averaged over the target
     block's units and the six ordered seed pairs; the median over those boxes is at least .70. Both: "the features
     go to the causal stage".
  5. **Described:** each box's shared count s and width per seed (how often the chart compresses, and whether seeds
     agree on the width); the certificates; naming by each block's cross-validated linear R² for every own part,
     measure, age, sex, acquisition and label (top three per box).
- **Noise and limits, before any result.** The bound sets the width; it does not certify the chart (T4). ADNI has no
  true factors (L4), so a box's width cannot be checked against truth. On ADNI's whole-brain codes the label-free width
  followed the trained width and never levelled at a small number (claim A1); a box whose width equals its shared count
  would show the same thing.
- **Expectation, before any result:** most boxes keep 3–10 shared directions and chart to widths 1–4; widths agree
  across seeds in most boxes.
- **Cost.** One chart fit takes about 23 s on one CPU core (measured on the PC, a stand-in box with two latents and
  six shared directions; it charted to width 2 with held-out loss .019). All 256 boxes × 3 seeds is about 2–3 hours
  with 30 workers: one CPU-only job, after stage 218's result, submitted only with the user's OK.
- **Note (15 Dec 14:47, before any result): restarts and the widest width charted.** The per-box codes are trained to make
  the two views agree, so most of their 32 directions may pass the .5 test, and charting every width up to 31 would
  take days. The charts use 3 restarts (the paper's 5 keep the best of five; 3 keeps the job within hours) and widths
  1 to 8. A box that no width up to 8 rebuilds within .10 is reported as **wider than 8**: its features are its shared
  variates, and it is counted under (a) but described apart in every width summary.
- **A limit of R221(b), found while testing (15 Dec 14:51, before any result).** The cross-seed reading is kernel
  ridge from one seed's block to another's. Two blocks that carry the same two latents through sharply nonlinear maps (a
  saturating tanh and a cubic, n = 800) read only R² .68, with any grid tried; smooth maps read above .9. So (b) can
  understate agreement when seeds' charts differ by sharp maps. Chart codes are smooth networks of the shared variates,
  so this is not expected to matter; the rule is unchanged.

#### Stage 221 rebuilt after A1 and stand-in tested (15 Dec 17:11, this session; waits for stage 218's result and the user's OK)

- **Files** (sha256, first 12): 4f094d0f0b5d score221.py;e4ce2147c820 test_score221.py;9665ab4a1ffb job_s221.sh;14c7ecc235c8 submit_s221.sh;e30d3dd28c8c wait_s221.sh; The pre-A1 scorer and its test log are kept as
  `test_score221_before_a1.log` (and in the session's scratchpad).
- **`test_score221.log` passes** (run with the paper's own adni_width and chart_check):
  - **the width rule finds the true width:** a box whose two views carry two latents and curves of them shares 6
    directions and charts to width 2 (worst-direction bound .711 at width 1, .046 at width 2); its block holds the
    latents (held-out R² .99). A box with nothing shared has no shared part;
  - smooth invertible maps of the same latents agree across seeds (R² .999), unrelated blocks do not (.001); a shared
    factor reads as global (.92), a box's own factor does not (−.01);
  - end to end on stage 213's stand-ins (widths capped at 2 and one restart for time: every stand-in box reads
    "wider than 2"); a stopped stage 218 and a non-finite code each stop the job.
- The submit script also checks that the cluster's `adni_width.py`, `chart_check.py` and `bank.py` are the PC's,
  and the job asserts it imports them from the stage's folder.
- **The width code on the cluster (15 Dec 17:45, before any result).** The cluster keeps stage 90's older copies of
  adni_width.py, chart_check.py and pool_check.py in its stage90/ folder, which the job's path reaches before the PC's
  layout would. So the submit script now copies the PC's own width code, the exact files the test ran, into stage221/
  (first on the job's path): adni_width 88a447c26879; chart_check 978d7496f9c3; pool_check 2f8b736fe7ea; holds a81934a9648d; own_directions 7cc3ba0df049; compress_code a3d8aa6cd998; code_audit c969414df558; warm 24d2c6355401; batch_price ead7857f3630; bank 94607df5e7c6; 
  The job asserts that all ten load from stage221/. That check passes in a copy of the cluster's folder layout on the
  PC. The repo's training package still comes from the cluster's checkout; bank.py only imports it (no use at import
  time). Scripts now: job_s221.sh 6b2aea5a86d1;submit_s221.sh 5b846c2c101a;
- **The global share in parallel (15 Dec 18:00, before any result).** On the real sizes the serial global share would take
  about 20–37 minutes on one CPU after the charts (one SVD of the other 255 boxes per box). `global_shares` now runs
  the same computation across boxes; the test checks it equals the serial `global_share` (largest gap 0.0) and
  passes again (`test_score221.log`, 17:59). Files now: score221.py a67f69e6ff0f;test_score221.py de340b6df8cc;

#### Stage 221 submitted (15 Dec 18:11, this session; the user: "Check and submit")

- Stage 218 read "no different" for both groups, so the rule takes the 160,000-step codes.
- The read-only checks passed. Copied into the cluster's stage221/ with checksums: score221.py (a67f69e6ff0f),
  job_s221.sh (6b2aea5a86d1) and the ten width-code files listed above. No ADNI data moved.
- Submitted as `burden-s221` (CPU only, 32 cores, 32–64 GB); `wait_s221.sh` copies back only score.json, rules.txt
  and the log, each checked for a subject ID. The per-subject blocks stay in the cluster's adni/stage221/.

#### Stage 221 result (scored on the cluster, 160.8 min of charts; copied back 15 Dec 21:53; read 15 Dec 22:25, this session)

- **R221: the features go to the causal stage, by the letter of the rule.** (a) Every box has a shared part in every
  seed (need half). (b) Each box's blocks agree across seeds: median kernel-ridge R² .754, quartiles .737–.771, range
  .64–.86 (need .70).
- **The width: almost no box has a small one.** 239–241 of 256 boxes per seed are "wider than 8". *Withdrawn post hoc (16 Dec 15:05): the rule reads every simulated world with 4, 8 or 16 shared latents "wider than 8" as well, so this says nothing about the boxes' width (post-hoc section below).* Their blocks are
  therefore the shared variates themselves, not a chart. 13–16 boxes per seed chart, at widths 4–8, and these are the
  boxes with only 5–11 shared directions. The same width in all three seeds: 7% of boxes.
  - Shared directions per box: median 25 of the code's 32 units (5th–95th percentile 9–31). Held-out cross-scan
    agreement of the 1st, 5th and 10th direction: .91, .80, .73 (medians).
  - Worst-direction 95% bound, median over boxes: 1.17 at width 1, 1.02 at width 4, .83 at width 8 (need .10). This is
    no near miss: at width 8 the typical chart still loses at least one shared direction almost entirely.
  - Reading: per box, the T1 and FLAIR codes share about 25 directions that no 8-number chart rebuilds. This repeats,
    box by box, A1 of CLAIMS for the whole-brain codes: the label-free width does not settle at a small number. *Withdrawn post hoc (16 Dec 15:05): the
    count of 25 and the failed charts are what the rule gives in simulated worlds with only 4 shared latents.* The
    cross-seed agreement in (b) is the agreement of these wide blocks, and does not depend on the width
    (correlation .01).
- **Global share:** five components of the other 255 boxes predict a box's block at median R² .08 (quartiles
  .06–.11). The blocks are mostly box-specific.
- **Naming (described):**
  - box 214 (left hippocampus/amygdala): best own part the left inferior lateral ventricle, R² .22–.23; best measure
    the same, .69–.70; age .29–.32;
  - box 121 (right putamen): best own part the left putamen, .11–.14; best measure the right lateral ventricle,
    .66–.68;
  - best boxes per group (own parts): VENT .57; WMH .29; MTL .18 (boxes 198, 224; box 214 .15); GLOBAL .17; THICK
    .15; DGM .12 (box 121); ASYM .06;
  - acquisition predicts the blocks at R² −.04 to −.06 (none, linearly).
- **What follows (not yet decided):** the rule sends the blocks to the causal stage. But with about 25 dimensions per
  box (about 6,000 variables over 256 boxes at n = 1,019), PC on the units is not feasible. The causal stage's rules
  must say how blocks become nodes. The user decides.

#### Post hoc (16 Dec 15:05): the width rule fails a positive control; "no small per-box width" withdrawn

- **Why checked.** The user asked whether problem 4 (no small width per box) could be addressed. A training-free
  check on raw T1 and FLAIR components was proposed first and tested on the synthetic banks; it failed there, and that
  raised the same question for this stage's count and charts.
- **Raw components on the synthetic banks** (`posthoc221_control.py`, `posthoc221_control.log`; the paper's
  `unseen_variates` on each view's top-k principal components; 1,121 training and 431 held-out subjects, ADNI's
  sizes): the main bank (7 shared factors) reads 10 / 23 / 46 / 94 shared directions at 16 / 32 / 64 / 128
  components, the drawn bank (10 factors) 10 / 24 / 46 / 86; boxes cut from them (octants, 64 components) read 42–47.
  A linear count of shared directions follows the number of inputs: a few factors that change the image in curved
  ways each show up as many straight-line directions.
- **This stage's rule on simulated codes** (`posthoc221_world.py`, `posthoc221_rule.py`, logs
  `posthoc221_rule_k*.log`): two 32-unit views, each the same random two-layer tanh map of k shared latents plus its own
  Gaussian noise, at ADNI's sizes; `score221.box_width` unchanged (3 restarts, widths 1–8, bound .10).

  | shared latents k | curvature, noise | shared directions | read as | bound at width k | bound at width 8 |
  |---|---|---|---|---|---|
  | 4 | 2, .3 | 28 | wider than 8 | .91 | .69 |
  | 4 | 4, .5 | 18 | wider than 8 | .80 | .50 |
  | 8 | 4, .5 | 23 | wider than 8 | .92 | .92 |
  | 16 | 1, .5 | 27 | wider than 8 | – | .90 |

  The agreement profiles match ADNI's boxes (for example k 16: .93 / .91 / .89 at directions 1 / 3 / 5; ADNI .91 /
  .84 / .80), and ADNI's median bound at width 8 (.83) sits among them.
- **Reading.** The rule cannot find a small width under ADNI-like noise and curvature at ADNI's sample size: it read
  4-latent worlds as "wider than 8". So this stage's "almost no box has a small one" is withdrawn: the per-box width is
  unmeasured, not shown to be large. R221's letter (every box shares a part; blocks agree across seeds) stands, and
  stage 225's nodes do not depend on the width.
- **Likely reasons (from the runs, not separately tested):** the bound is set by the worst direction, and weakly shared
  directions (agreement near .5) carry scan-specific noise no narrow chart rebuilds; and about 900 fitting subjects
  are too few for the chart to learn a curved map (stage 107 found the same for its bottleneck estimators).
- **Not tested here:** CLAIMS A1 (ADNI's whole-brain label-free width follows the trained width) uses the same chart
  rule on 16–24-unit codes. A positive control at its settings is needed before A1 is read as a property of ADNI.

