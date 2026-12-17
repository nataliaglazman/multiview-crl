# Stage 241: rules and readings

Claimed 16 Dec 17:24 by desktop session a8d51fa3. The user said own parts seem very hard to extract when measures are
tightly linked or one measure suppresses the others, and asked for ways round it. The answer split the difficulty in
two: a real limit (near-copies leave little behind) and a part our own setup causes (what the own parts subtract, and
how they are read). The user said "Write the rules", then, after a plainer explanation, "yes, write the rules".

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 241: how much of the low ADNI own-part reads comes from how own parts are defined and read? (no training; one CPU Run:ai job; rules written 16 Dec about 17:30, before any code or result)

- **Why.**
  - An *own part* is a FreeSurfer measure minus its cross-fitted kernel prediction from every other measure group
    (stage 156's `unique_parts`). The best box reads the MTL and DGM own parts at only about .10 and .14 (T1, stage
    235's corrected readout), and the anatomical masks read no more.
  - These own parts are not small: the other groups predict MTL .37, DGM .43 and VENT .58 of each measure (stage 235,
    mean over columns), so 42–63% of each measure is left.
  - Two features of the setup can lower every read. Neither is a property of the images.
    - **The definition subtracts near-copies.** MTL's base holds the inferior lateral ventricles (the temporal horns,
      which grow as the hippocampus and amygdala shrink) and the hippocampal asymmetry index, which is computed from
      MTL's own hippocampus columns. DGM's base holds the lateral and third ventricles, whose walls the caudate and
      thalamus form. Subtracting them removes part of the structures' own atrophy.
    - **The read gives the reader nothing to subtract with.** The target has the brain-wide variation taken out; a box
      code read alone cannot see it. In a linear Gaussian model, a code that holds the measure exactly but nothing
      brain-wide reads its own part at (the own part's reliability) × (1 − ρ²), ρ² the noise-free base R², and at the
      reliability with the base beside it (checked by simulation 16 Dec, the session's scratchpad). Stage 234's
      whole-brain gain (X − B own DGM +.035) fits this.
  - If neither matters, the low reads are what these images hold at this n with this readout: the user's "fundamental
    limit" reading.
- **Plain explanations, named first.**
  - Noise: at n = 1,014 null differences between reads have an SD of about .011–.013 (stage 234's noise check); the
    margin comes from this stage's own noise check.
  - A different target reads differently: a definition that subtracts less leaves a target closer to the raw measure,
    which every box reads better (raw MTL .26 against own .10 for box 214). A read that rises under N is evidence that
    the removed measures took variance the box holds, not only that the target got easier; the raw-measure read is
    described beside it so the two can be compared.
  - Removing brain-wide variation from the features can help an RBF reader even with no suppressor, because the
    kernel's distances are then set by local variation (the 16 Dec simulation: +.045 on a stand-in with no
    suppressor). A rise under the conditional read says the current read understates what the box holds, whichever
    mechanism; the two are not separated here.
- **Data, folds and readout: stage 234's, with stage 235's honest targets.**
  - `adni/bank_n4_96_coreg` (stage 227's aligned bank); its 1,112 training subjects for every component fit; stage
    227's 1,014 matched subjects with stage 156's measure table (37 columns, acquisition-residualised, standardised).
  - The readout's 5 outer folds (KFold, shuffle, seed 0), stage 212's kernel readout (`fast_reads`' grid), stage
    235's corrected design (`core235.honest_targets`, `corrected_reads`, `chosen`): the readout is fitted on honest
    residuals and predicts the held rows' own parts. Each box is chosen per outer fold among the 256 on training
    folds alone.
  - T1 is ruled. FLAIR (aligned) is read the same way and described.
- **Three definitions of an own part** (the base: the columns a group's measures are predicted from; fixed now):
  - **A, stage 156's:** every column outside the group.
  - **N, near-copies out:** A minus the measures of structures that wall the group's CSF spaces or whose walls the
    group's structures form, and minus any asymmetry index built from a removed column or from the group's own columns.
    - MTL: minus the inferior lateral ventricles (ST30SV, ST89SV) and the hippocampal asymmetry index.
    - DGM: minus the lateral ventricles (ST37SV, ST96SV), the third ventricle (ST127SV) and the lateral-ventricle
      asymmetry index.
    - VENT: minus hippocampus (ST29SV, ST88SV), amygdala (ST12SV, ST71SV), thalamus (ST61SV, ST120SV), caudate
      (ST16SV, ST75SV) and both asymmetry indices.
  - **G, brain-wide only:** GLOBAL's four columns (ICV, total GM, supratentorial, cortical WM): head size and global
    atrophy, no regional measure. Total GM contains the MTL and DGM volumes (about 3% and 5% of it); kept, and named
    as a limit.
- **Two reads** of each definition's own parts, on the same features, subjects, folds and resamples:
  - **U, unconditional:** the representation alone (stage 235's corrected read).
  - **C, conditional:** in each outer fold, every feature of the representation minus its least-squares prediction
    from the definition's base columns, fitted on the fitting rows and applied to all rows; then read as U. The base
    columns enter only the scoring; the method stays label-free.
- **Representations (existing features; no training):**
  - **B:** the box's first 64 T1 components (stage 227's reader), chosen per fold among the 256;
  - **WB:** the whole domain's first 64 T1 components (stage 234's whole brain);
  - **X:** B and WB side by side (stage 234's arm X);
  - described: the same three for aligned FLAIR, and stage 218's 160,000-step per-box codes (T1 and FLAIR views,
    three seeds, as stage 235's pass B reads them).
- **Gates.**
  - G1: stage 156's measure table and 1,014 subjects rebuild; under (A, U), B reproduces stage 235's pass-B corrected
    T1 and FLAIR box reads within .002.
  - G2: the base columns of N and G are exactly the lists above (checked by measure key, not by position).
- **Noise check before the margin is fixed** (`noise241.py`, on the PC, synthetic data only, before the scorer is
  built; the margin goes in this file before any result):
  - stage 234's null world (n = 1,014; two groups; three candidate boxes, two carrying the targets' latents, one noise;
    own parts at R² about .10 from the best box), with a measure table added: per group, the target columns, two
    near-copy columns and the other groups' columns, all driven by a shared brain-wide latent;
  - nulls: the near-copy columns carry only the shared latent, plus noise (dropping them changes the base by noise
    alone); the box features carry no base-related variation (residualizing them changes nothing but noise); the
    whole-brain features are pure noise;
  - per group, the three comparisons below with paired bootstrap intervals (1,000 resamples); 200 repeats;
  - **m** = the larger of .02 and the 95th percentile, over repeats, of the largest absolute difference among the six
    (three comparisons × two groups) whose interval excludes zero.
- **Rules** (T1 B, own parts of MTL and DGM; paired bootstrap intervals over subjects, 1,000 resamples, seed 241; a
  difference **gains** when it is at least m with its interval above zero, and **loses** when at most −m with its
  interval below zero):
  - **R241a, the definition:** B's read under (N, U) minus under (A, U). **"near-copies cost reads"** if it gains;
    **"near-copies help reads"** if it loses; otherwise **"no different"**.
  - **R241b, the read:** B's read under (A, C) minus under (A, U). **"the current read understates"** if it gains;
    **"it overstates"** if it loses; otherwise **"no different"**.
  - **R241c, stage 234's suppressor:** X − B under (A, C). **"the whole brain still adds"** if it gains; **"closed"** if
    its interval's upper end is under m; otherwise **"unresolved"**. Read for both groups; stage 234 found the gain
    under the old read for DGM (+.035) and not for MTL (+.008), so MTL is described against that.
- **Described, not ruled:**
  - every read for B, WB and X, T1 and FLAIR, own and raw, under all six cells (A, N, G × U, C);
  - each definition's base R² per group (mean over columns and weighted by own-part variance; cross-fitted kernel
    ridge, as `unique_parts`), per column for MTL's hippocampus and amygdala and DGM's caudate and thalamus, and the
    share of each measure left as own part;
  - G against A under both reads (how much all regional measures together remove);
  - the per-box codes under all six cells, and the comparisons stages 223, 227 and 235 ruled on (T1 box − FLAIR box;
    code − FLAIR box, per seed), with whether each would read the same verdict at margin .02 (their margin);
  - which boxes each cell picks.
- **Expectation (before results), low confidence:**
  - R241a: MTL "near-copies cost reads" by about .02–.04 (the temporal horns); DGM "no different" (the lateral
    ventricles also track global atrophy, which stays in the base through GLOBAL).
  - R241b: DGM "the current read understates" (stage 234's whole-brain gain came from the read); MTL "no different".
  - R241c: DGM "closed"; MTL "closed" or "unresolved".
  - Base R² under N: MTL about .05–.10 below A; under G, every group below .30.
- **What follows from each verdict:**
  - **near-copies cost reads:** propose N as the own-part definition from now on, with stage 235's verdicts read under
    it before any is quoted in the paper. The user decides.
  - **the current read understates:** propose C as the standard own-part read (FreeSurfer still only scores); old
    verdicts described under it.
  - **closed:** stage 234's "whole-brain summary beside every box read" is not needed for scoring; the gain was the
    read. Whether the method should keep a whole-brain summary is a separate question.
  - **all "no different":** the definition and the read do not explain the low reads; these images hold about that
    much of the own parts at n = 1,014 with this readout. That supports the user's fundamental-limit reading, and the
    next lever is measuring each own part's ceiling (repeat measurements), not another readout.
- **Data rule.** Per-subject data stays on the cluster. Only `score.json`, `rules.txt` and the log come back, each
  checked for subject IDs. The noise check runs on the PC on synthetic data only.
- **Run.** One CPU-only Run:ai job (32 cores, 64–128 GB), after the noise check, the build and a stand-in test,
  submitted only with the user's OK. Files under `causal/stage241/`; per-subject work under `adni/stage241/` on the
  cluster. Reuses stage 234's data path and stage 235's `core235`.

#### Amendment A1 (16 Dec about 17:45, before any code ran on ADNI and before any result): one margin per rule family

- **Why.** A two-repeat smoke run of `noise241.py` (synthetic; output in the session's scratchpad, not kept) showed
  the null differences differ in kind:
  - R241a and R241b compare reads of one representation on the same subjects, so their nulls are tight (SD about
    .002, intervals about .01 wide);
  - R241c compares X (128 features) with B (64): under the null, X's 64 noise features cost about .02 (a width cost
    stage 234 described the same way), so its nulls call losses of .02–.035.
  - One margin over all six, counting losses, would be set by R241c's width cost, which R241c's verdicts never use
    (it has no "loses" verdict), and would hold R241a and R241b to a bar their noise does not justify.
- **Change.**
  - **m_ab** (for R241a and R241b) = the larger of .02 and the 95th percentile, over repeats, of the largest absolute
    difference among their four (two rules × two groups) whose interval excludes zero.
  - **m_c** (for R241c) = the larger of .02 and the 95th percentile of the largest *gain* among its two whose interval
    lies above zero. R241c's "closed" reads its interval's upper end against m_c.
  - The margin as first written is still computed and reported. The nulls, rules and verdict words are unchanged.
- Also fixed before the full run: the script's base R² diagnostic divided standardized residuals by the raw variance
  (it read .67 for a base R² of about .4); it now reads 1 − the residual variance. Diagnostic only.

#### The margin (16 Dec 22:37, from `noise241.py`, before any scorer exists and before any ADNI result)

- **Run.** 200 repeats on the PC, synthetic data only, n = 1,014, 3 candidate boxes (2 carry the own parts), 64
  features each plus 64 whole-brain noise features, 1,000 paired bootstraps per difference. 18,409 s (5.1 h: the PC
  ran at load about 30 alongside stage 240's noise check). `noise241.json` (= `noise241.log`).
- **Margins (A1).** **m_ab = .02** (R241a, R241b) and **m_c = .02** (R241c): both 95th percentiles fell under the
  floor, so the floor sets them. The margin as first written (one for all six, losses counted) would have been .032.
- **False positives at those margins.** R241a/b: 1% of repeats call any of their four. R241c: 0% call a gain.
  At .02 with one margin over all six, 52% of repeats would call something (all from R241c's width cost), which is
  why A1 was needed.
- **Nulls.**
  - R241a/b: means −.002 to +.001, SD .0035–.0044, median interval width about .009.
  - R241c: mean −.014 (X's 64 extra noise features cost about .014), SD about .010, median interval width about .033.
  - Under the null R241c reads "closed" in 100% of repeats.
- **Stand-in level.** Median reads .079–.094 (ADNI own-part reads are of that order); base R² under A median .36
  (ADNI .37–.43). The signal box was picked in every fold of every repeat.
- **Caveat on R241c, recorded before any result (rules unchanged).** Because X pays a width cost of about .014,
  "closed" (upper end < .02) can hold even if the whole brain carries a real gain of a similar size. So "closed"
  means "no gain beyond about .02–.03 that survives the width cost". It does not mean "no whole-brain content".
  When reporting R241c, quote X − B beside the null mean (−.014).

#### The build (17 Dec, before any ADNI result; the user: "Build it")

- **Files.** `score241.py` (C is `noise241.reads`, the noise check's own code; margins m_ab = m_c = .02 as set above),
  `test_score241.py`, `job_s241.sh`, `submit_s241.sh`, `wait_s241.sh`. One CPU job, 32 cores: about 2,560
  representations (256 boxes × B and X, T1 and FLAIR; the whole domain twice; 1,536 per-box codes), each read in ten
  cells (own parts under A, N, G × U, C; raw under U and under C on each definition's base). Expected about 1–1.5 h.
- **Test** (`test_score241.log`, passes):
  - verdict words and thresholds; G2's lists by key on stage 156's real keys (a missing key, a repeated key and an
    unmatched list stop); C's fit uses the fitting rows only;
  - null world at n = 1,014: R241a −.002 and +.001, R241b +.008 and +.011 (all "no different"), R241c −.026 and −.019
    ("closed");
  - planted world (MTL's near-copies carry MTL's shared own factor; the boxes and whole brain carry the brain-wide
    latent; DGM's shared factor only in the whole brain): R241a MTL +.096 "near-copies cost reads", DGM +.004 "no
    different"; R241b +.053 and +.047 "understates"; R241c MTL "closed", DGM +.156 "the whole brain still adds";
  - G1 bites (a stage 235 read moved by .01 stops); end to end on stage 235's stand-in world (n = 109): G1 reproduces
    stage 235's pass-B T1 and FLAIR box reads within 4e-16 and the codes' within 5e-16. That world's verdicts mean
    nothing (its reads are negative). The stop checks bite: a stopped stage 235 report, a report without pass-B reads,
    a reordered bank.
  - A first run of the test failed on an assertion of mine, not of the scorer: I had expected the whole brain to add
    under the old read in the planted world, but there the boxes already carry the brain-wide latent, so it adds
    nothing (−.014). The planted world was changed so that R241c's "adds" is tested on a real gain.
- **Noted before any result.** In the null world R241b's intervals lie above zero (+.008, +.011) though under m_ab:
  there the boxes carry other groups' shared factors, which are in each group's base, so C removes them as well. On
  ADNI, a rise under C below about .01–.02 can come from this alone.
- **Dry run** (17 Dec): every file, checksum and module check passes; it stops at listing Run:ai jobs because the
  Run:ai login on aicheadnode has expired (`runai login`). Not submitted.
- **Submitted** 17 Dec 08:59 with the user's OK ("Submit it"): one CPU job, `burden-s241`, 32 cores; checks passed,
  `noise241.py`, `score241.py` and `job_s241.sh` copied with checksums. Running at 09:00 (1,014 matched subjects
  rebuilt). `wait_s241.sh` copies back score.json, rules.txt and the log after an ID check (PID in `run/wait.pid`).
