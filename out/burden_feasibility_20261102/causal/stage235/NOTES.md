# Stage 235: rules and readings

Claimed 16 Dec 12:32 by desktop session 1b1fe883, started by desktop session aab5d21a, which the user asked for an audit
of where the results might be going wrong.

### Stage 235: the own-part comparisons of stages 212, 213, 218, 223 and 227 re-read with targets that do not share the readout's folds (no training; rules written 16 Dec, before any ADNI result)

- **Why.** An *own part* is a FreeSurfer measure minus what the other measure groups predict of it. Stage 156's
  `region_adni.unique_parts` makes it: the measure (stage 156's `inputs.npz` column: acquisition-residualised,
  standardised over the 1,019 subjects) minus its out-of-fold kernel-ridge prediction from every column of the other
  groups (`crop_gate.residual`, `KFold(5, shuffle=True, random_state=0)`). The *readout* (`crop_gate.kernel_r2`;
  `score212.fast_reads`) then predicts the own parts from a representation with **the same folds on the same rows**.
  So in readout fold k, every training row's target comes from a base fit that saw fold k's held-out rows. A
  representation that also encodes the *removed measures* (the other groups' columns) can use that link, with a
  negative sign, so its read moves by an amount that depends on the representation. Stage 208 found the bias (a code
  with nothing beyond the table read −.053); the audit's simulation (n = 1,019, 6 removed measures) found a .011 gap
  between two representations with equal own-part information. The real residualisation removes 25 (MTL), 29 (DGM)
  and 31 (VENT) measures, and stages 211–218, 223 and 227 call verdicts at a .02 margin.
- **The corrected readout** (`core235.py`; stage 209's design: the other groups plus the representation against the
  other groups alone, inside one cross-fit). In each outer fold (the readout's own folds):
  - the held-out rows' target is the own part from the base fitted on the readout's fitting rows. On stage 156's
    subjects this **is** stage 156's own part (its folds are the readout's), so the corrected and original reads
    score the very same targets;
  - the representation's readout (the same kernels, grid, inner 3-fold search and solves as `fast_reads`) is fitted on
    the fitting rows' *honest residuals*: each fitting row's measure minus a base fitted without it (an inner
    `KFold(5, shuffle=True, random_state=235)` over the fitting rows only), centred on the fitting rows, the centre
    added back. No held-out row enters anything that predicts it;
  - the read is stage 156's statistic: R² per measure of the held-out predictions, measures weighted by their own
    parts' variances. Only the readout's training targets change;
  - a set of boxes is read as before, the box chosen per outer fold on its training-fold score, here the inner score
    on honest residuals, measures weighted by their honest variances on the fitting rows.
  - Checked on random data: the fast base reproduces `unique_parts` to 5e-13 and the readout with the original targets
    reproduces `fast_reads` exactly (difference 0).
- **Simulation, before the rules** (`sim235.py`, `run_sim235.sh`, `sim_summary.txt`; synthetic only; n = 1,019 study
  subjects plus 3,000 reference subjects). The 37-column table with the real group sizes. Each measure mixes 4 shared
  latents and its group's own latents through a mild nonlinearity, plus noise, so that kernel ridge on the other groups
  leaves part of the shared signal (base R² about .41, as on ADNI). Representations of 64 features:
  - A: the group's own latents and the shared latents, each seen through noise, then mixed;
  - A2: A's twin (the same mixing, independent noise): equal information;
  - C: A's exact features plus a nonlinear encoding of the removed measures, plus independent noise;
  - F: the own latents seen through more noise (a weaker representation, the size of T1 against FLAIR);
  - N: the removed measures only.
  Each is read four ways: *original* (stage 156's own parts, shared folds), *corrected* (above), *nested* (honest also
  inside the readout's inner grid search) and *reference* (own parts from a base fitted on the 3,000 separate subjects:
  no leak by construction). The leak's size is (C − A) under a design minus (C − A) under the reference.
  - **Results** (40 worlds at the base setting, 20 with the removed measures encoded twice as strongly in C; 84 minutes
    on the PC, 16 Dec 12:58–14:22; `sim_summary.txt`, `analysis.txt` from `analyse235.py`):
    - **The leak**, (C − A) under a design minus under the reference: original −.009 (MTL) and −.007 (DGM), standard
      error .0006; corrected +.000 and +.001; nested the same as corrected. With the stronger encoding: original −.009
      and −.009, corrected +.001 and −.001. So the shared folds pull down a representation that encodes the removed
      measures by about .01 against one that does not, and the corrected design removes it.
    - **How far the design change moves a gain:** for pairs whose members encode the removed measures equally (A−A2,
      A−F), mean within ±.001, standard deviation .0015–.0024, largest .006; for A−C, −.008 to −.010 (largest .016).
    - **Power:** A−F (a gap of .07–.08, like T1 against FLAIR) fires in 95–100% of worlds under both designs.
    - **Levels:** the corrected design reads every representation that sees the shared latents about .009 higher
      than the original (A at MTL: .128 against .119; the reference .120). The shift is common to A and C, so it
      cancels in the comparisons the rules call; on ADNI the corrected reads may sit about .01 above the published.
    - **The twins** (A−A2, 120 comparisons pooled): fire at .02 in 10% (original), 9% (corrected), 11% (reference);
      at most 5% only from a margin of .035 (.037 for the reference). The original and corrected designs call a twin
      pair differently in 3 of 120 comparisons, and A−C in 12–25% of worlds per setting and group.
  - **What this decides.** The corrected design removes the representation-dependent bias at the real n; nesting adds
    nothing (and costs about four times as much), so the corrected design is used. At the stages' .02 margin, the
    twin representations fire at the same rate under the corrected design as under the original, so the correction
    adds no false calls: the margin stays .02, as in every stage re-read, and a verdict that changes is not a change
    of rule. Every verdict is also called at .035, the margin at which the twins fire at most 5% (described; the job
    passes `--strict-margin 0.035`). The summary's own margin line (.031) pools A−C, which differs in truth (the
    reference reads C above A), so it is not used.
- **What is re-read** (`score235.py`, one CPU Run:ai job; stages 212–227's own code for features, readout and choice):
  - **Pass A**, the original bank, stage 156's 1,019 subjects rebuilt as before: the MT and DG masks' T1 components
    (stage 212's bar), the 256 boxes' (GEO256) T1 and FLAIR components, and each seed's per-box code, T1 view, at
    20,000 steps (stage 213's exports) and 160,000 steps (stage 218's).
  - **Pass B**, stage 227's 1,014 matched subjects: the boxes' T1 (aligned bank), FLAIR as stored (old bank, the new
    bank's training subjects) and aligned FLAIR, and the 160,000-step codes' T1 and FLAIR views. The original design
    keeps stage 227's targets (stage 156's own parts over 1,019 subjects, the matched rows taken, folds over 1,014),
    whose folds no longer match the residualisation's; the corrected design refits the base inside the readout's own
    folds over the 1,014.
  - Each representation is read both ways on the same features, subjects, folds and resamples.
- **Gates** (each stops the job; the original design must be the published one before anything new is read):
  - G1: stage 156's subjects rebuild exactly (`subjects_156`, as stages 212–227).
  - G2: the fast base reproduces `unique_parts` within 1e-9.
  - G3, reads: the boxes are stage 212's 256; their T1 per-box reads reproduce stage 212's within .002; the masks'
    reads reproduce stage 156's within .005 (stage 212's check); every set's chosen read reproduces its stage's within
    .002 (the boxes' T1 against stage 213's, FLAIR against stage 223's, the codes against stages 213 and 218's, all
    nine pass B sets against stage 227's).
  - G4, comparisons and verdicts: every published comparison re-read here (51: stages 213, 218, 223 and 227) recomputes
    its gain and both interval ends within .002, and the original design recomputes all 16 published verdicts.
  - No stopped cached report, no missing verdict, every export complete and finite, the new bank's rows the old bank's
    minus the dropped, no ID-like string in the report.
- **Rules** (own parts, MTL and DGM; each verdict as its stage called it, the same margin .02, the same paired 95%
  bootstrap with the same seed: 212 for R212, 213 for R213, 218 for D218, 223 for R223 and R227):
  - **R212**, stage 212's "the boxes reach the mask": the boxes' chosen T1 read at least the mask's T1 read minus .02.
    Published: MTL and DGM reach (the boxes .094 and .136 against the masks .083 and .137).
  - **R213**, stage 213: each seed's 20,000-step code against the boxes' T1 components; "more" or "less" when 2 of 3
    seeds call it, else "no different". Published: MTL no different (−.010, −.008, −.014), DGM less (−.064 to −.079).
  - **D218**, stage 218's described reading of the same comparison at 160,000 steps, called with R213's rule.
    Published (described): MTL no different (+.007 to +.010), DGM less (−.031 to −.051).
  - **R223a**, stage 223: the boxes' T1 read against their stored-FLAIR read. Published: above for both ("the T1 bar
    overstates the content bar"; MTL +.057, DGM +.074).
  - **R223b**, stage 223: each seed's 160,000-step code (T1 view) against the stored-FLAIR read, 2 of 3 seeds.
    Published: above for both (DGM: +.043, +.031 [+.003, +.058], +.023 [−.002, +.049]).
  - **R227a, R227b, R227c**, stage 227 on the matched subjects: aligned against stored FLAIR (published: no
    different), T1 against aligned FLAIR (above), each seed's code against aligned FLAIR (above; DGM: +.043, +.031
    [+.009, +.055], +.019 [−.005, +.045]).
  - **R235**, per verdict (16): **"stands"** when the corrected design gives the published verdict, **"changes"**
    otherwise. A verdict that changes is replaced, in HANDOFF and the paper, by the corrected one, with both numbers.
- **Described:** VENT for every comparison; the corrected minus original read of every pass A set (the same held-out
  targets, paired interval, seed 235); for every comparison, how far the correction moves its gain (corrected gain
  minus original gain, paired interval, seed 235); the boxes chosen per fold under each design; the base R² per
  measure; the FLAIR-view code against aligned FLAIR; all 16 verdicts under both designs at the strict margin .035.
- **Expectation (before results), low confidence.** Most verdicts stand: their gains (.05–.08) are far larger than the
  simulated bias (about .01). The fragile ones are R223b DGM and R227c DGM, each resting on one seed whose interval
  clears zero by .003 and .009; FLAIR shows white-matter lesions and CSF, both among the measures removed from the deep
  grey's own part, so if FLAIR's components encode them more than the codes do, the correction raises FLAIR's read and
  could turn those two to "level". D218 MTL (+.007 to +.010) would need the correction to favour the codes by about
  .01 to become "more". R212 DGM (boxes .0015 under the mask) would need the correction to favour the mask by .019 to
  fall short.
- **Plain explanations, before calling a change the leak's:** (1) an edge effect: without any difference in what two
  representations encode of the removed measures, the design change alone moves a gain by up to .006 (simulation), so
  a verdict whose gain moves less than that, or whose change interval covers zero, changed at the edge of the margin
  and is reported as such; (2) the honest residuals come from bases on 80% of the fitting rows (about 650 subjects
  against 815), so they keep slightly more of what the base misses, and a representation that encodes the other
  groups gets a little more credit for that under the corrected design (in the simulation N, which holds only the
  removed measures, read .001 higher under the corrected design than under the reference); (3) pass B's corrected
  targets differ from stage 227's (a base refitted over 1,014 subjects), so a pass B change mixes the leak with that
  difference; (4) the honest residuals' inner split is one draw (seed 235): in 6 simulated worlds a second draw (seed
  236) moved a gain by .0016 (standard deviation; largest .0035; `seedcheck.log`).
- **Limits.**
  - Stage 212's learned (Ward) parcels and its 64- and 128-box sets are not re-read. Its GEO family chose a 256-box in
    every fold for MTL and DGM, so "the boxes" are GEO256; Ward's gaps to the boxes (MTL −.012, DGM −.061) are larger
    than the simulated bias except MTL's, whose "no better" would need a .03 swing to change.
  - The mean-of-views codes (stages 213 and 223) are not re-read.
  - An own part keeps whatever the base misses of the other groups; that is part of the target's definition in every
    design (at the base setting the simulation's C read about .007 above A even under the reference), not a leak.
  - The paired bootstrap holds the out-of-fold predictions fixed, so it leaves out the readout's own fitting noise. In
    the simulation, twin representations with equal information fire the .02 rule in about 10% of worlds under every
    design, the leak-free reference included (5% only from .035). That concerns every stage's .02 rule, not this
    stage's question; the strict-margin calls show which of the 16 verdicts depend on it.
- **Stage 230.** Built but not submitted, it reads `R.unique_parts` targets with `SC2.folds_of` folds (its
  `score230.py`, lines 152 and 166), the same shared folds. Its scorer should use the corrected targets
  (`core235.honest_targets` and `core235.corrected_reads` in place of the `unique_parts` targets read by
  `fast_reads`), whatever this stage finds.
- **Files:** `core235.py` (the corrected readout), `score235.py` (the job's scorer), `test_score235.py`
  (`test_score235.log`: stand-ins, run as a script; the honesty check; every gate exact; the checks bite), `sim235.py`
  and `run_sim235.sh` (the simulation; `sim.json`, `sim.log`, `sim_summary.txt`), `analyse235.py` (`analysis.txt`),
  `seedcheck235.py` (`seedcheck.json`, `seedcheck.log`), `job_s235.sh`, `submit_s235.sh` (read-only checks first;
  `DRY=1` checks only), `wait_s235.sh`.
- **State, 16 Dec 14:50:** rules final; simulation done; the stand-in test passes (`test_score235.log`, 74 minutes on
  the loaded PC: 112 and 109 stand-in subjects, every gate reproduces its stage exactly, all ten checks stop the job);
  `DRY=1 bash causal/stage235/submit_s235.sh` passes every check on the cluster. Submitted 14:48 with the user's OK
  ("Yes, submit"; `burden-s235`, CPU, 32 cores); running 14:48, G1 and G2 pass on ADNI (the fast base reproduces
  stage 156's own parts to 3e-12); `wait_s235.sh` copies back the aggregates to `run/`. Done 15:20 (32 minutes);
  read 15:25: every verdict stands.

### Stage 235 reading (16 Dec 15:25; `run/score.json`, `run/rules.txt`, `run/logs/stage235.log`)

- **Gates:** all pass exactly. Stage 156's 1,019 subjects rebuild; the fast base reproduces its own parts (3e-12);
  the original design reproduces stage 212's per-box reads (0), 26 pass A reads (2.5e-16), stage 227's 27 pass B
  reads (0), all 51 published comparisons (0) and all 16 published verdicts.
- **R235: all 16 verdicts stand** (MTL and DGM: R212 reaches the mask; R213 no different / less; D218 no different /
  less; R223a, R227b the T1 bar overstates the content bar; R227a no different; R223b, R227c above).
- **The leak was real but small next to the margins.** Corrected minus original gain, MTL and DGM:
  - the codes against the boxes (R213, D218, R223b, R227c): all 24 gains move toward the codes, by +.002 to +.016;
    largest R223b DGM (+.013, +.012, +.016, each interval above zero), then D218 (MTL +.007 in all three seeds,
    intervals above zero);
  - T1 against FLAIR (R223a, R227a, R227b): −.007 to +.008; the boxes against the masks (R212): −.001, −.005;
  - the boxes chosen are the same in 164 of 170 fold picks (6 differ, one fold each).
  So the per-box codes encode more of the removed measures than the boxes' components, and the shared folds held
  them back by up to .016: the size of the simulated leak (C against A: −.008 to −.010, at most .016), and larger
  than the design change alone moves equal representations (at most .006).
- **Levels** (pass A, the same held-out targets): corrected minus published read −.002 to +.016 (masks .000 to
  +.011, T1 boxes +.003 to +.006, FLAIR boxes −.002 to +.011, codes +.001 to +.016; MTL and DGM codes +.007 to
  +.014), as the simulation expected (about +.009). Pass B's corrected targets are refitted over 1,014 subjects, so
  its reads move more (up to +.022).
- **The fragile verdicts got stronger.** R223b DGM now clears in all three seeds (+.056, +.042, +.039; published
  +.043, +.031, +.023), and so does R227c DGM (+.046, +.039, +.024; s2's interval clears zero by .00002; published
  +.043, +.031, +.019). The expectation's worry did not hold:
  FLAIR's DGM read moved −.002, the codes' +.010 to +.014. D218 MTL rose to +.014, +.017, +.014, still under .02 with
  every interval crossing zero (s1's by .001): still "no different".
- **Strict margin .035 (described):** under the corrected design all 16 verdicts are the same at .035 as at .02.
  Under the original design R223b DGM and R227c DGM were "level" at .035. So with honest targets none of the 16
  rests on the margin between .02 and .035 (the twins' caveat in the limits).
- **Described:** VENT, the codes read above the T1 boxes (R213 +.051, +.040, +.047); the FLAIR-view code against
  aligned FLAIR, MTL +.037, +.032, +.026, every interval above zero (published design: s42's only), DGM −.008,
  −.020, −.029. Base R² (mean over measures): VENT .58, MTL .37, DGM .43.
- **What it means:** the verdicts of stages 212, 213, 218, 223 and 227 hold with targets that do not share the
  readout's folds. Their published numbers can stay, noting that honest targets raise the code-against-box gains by
  about .01 (R223b DGM by .012 to .016). Stage 230 should still use the corrected targets (above).
