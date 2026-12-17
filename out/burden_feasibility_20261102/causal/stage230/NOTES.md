# Stage 230: rules and readings

Claimed 16 Dec 10:55 by desktop session 1434213d. The user asked "what else could help us improve the flair DGM own
part ?", then said "Write the rules" to a reader check before any training.

### Stage 230: is FLAIR's deep-grey shortfall the reader's or the scan's? (no training; one CPU Run:ai job; rules written 16 Dec about 11:00, before any code or result)

- **Why.** On the aligned bank (stage 227), the boxes' FLAIR components read the DGM own part at .072 against T1's
  .136, and MTL at .049 against .102. Every FLAIR read so far has used one reader: the single best box (chosen on
  training folds) through its 64 components and the kernel readout. Stage 223's claim rests on this read: a T1–FLAIR
  code holds at least what FLAIR shows. If a better label-free reader gets much more DGM out of FLAIR, the reader is
  the limit, and so is the bar the per-box codes were held to. If none does, FLAIR shows little of the DGM own part
  and no training on T1–FLAIR pairs will change that.
- **Plain explanation, named first.** FLAIR has little contrast inside the deep grey, so its DGM read may come mainly
  from borders (caudate against ventricle, putamen against white matter). If so, the scan is the limit.
- **Data:** `adni/bank_n4_96_coreg` (stage 227's aligned bank), its 1,112 training subjects for every component fit,
  and stage 227's 1,014 matched subjects with stage 156's targets (own parts, acquisition already regressed out of
  the targets). The same 5 outer folds (KFold, shuffle, seed 0), the same kernel readout (`score212.fast_reads`) and
  the same training-fold choice. T1 and FLAIR are read in exactly the same way in every arm.
- **Arms** (each on T1 and FLAIR; each applied to every target group):
  - **B, baseline:** stage 227's reader (GEO256, one box, 64 components). Gate: it reproduces stage 227's family reads
    within .002.
  - **M, several boxes:** in each outer fold, the 4 boxes with the best training-fold score for the group (the scores
    B already computes), their 64 components side by side (256 features), read by the same kernel readout. The fold's
    held-out subjects never enter the choice or the fit.
  - **G, finer boxes:** 512 grid boxes (`region_adni.geometric(domain, 512)`, k-means on voxel coordinates as for
    GEO256; label-free, agnostic); one box, 64 components, chosen on training folds as B.
  - **C, more components:** GEO256, one box, 128 components.
  - **A, scanner removed:** GEO256, one box, 64 components, each component then residualized on the acquisition
    one-hots (stage 154's `residualized`, cross-fitted) before the readout, as the targets already are.
  - Not included: N4 off for FLAIR (lower prior), 1 mm FLAIR (stage 217: 1 mm T1 read no better), supervised readers
    (a bound, not the method; stage 199 never trained).
- **Noise check before the rules' margin is fixed** (`noise230.py`, run before the scorer is built; the margin goes
  in this file before any result): at n = 1,014, synthetic box features carrying a target at R² about .07 (FLAIR's DGM
  level), four arms holding the same information as B with fresh feature noise (no true gain), read through the same
  folds and `fast_reads`, 200 repeats. The margin **m** is the larger of .02 and the 95th percentile of the largest
  gain over 4 arms × 2 groups that also has its paired interval above zero. So by chance at most 5% of nulls pass any
  arm in either group.
- **Rules** (own parts, DGM and MTL; paired bootstrap intervals over subjects, 1,000 resamples, seed 230, as stage 223):
  - **R230a, does a better reader raise the FLAIR read?** Per arm and group: FLAIR(arm) − FLAIR(B). "Raises" when at
    least m with the interval above zero; "lowers" when at most −m with the interval below zero; else "no different".
  - **R230b, does it close the gap to T1?** Per arm and group: [T1(arm) − FLAIR(arm)] − [T1(B) − FLAIR(B)]. "Closes"
    when at most −m with the interval below zero; "widens" when at least m with it above zero; else "no different".
  - **Verdict, per group:** **reader-limited** if any arm raises FLAIR (R230a) **and** closes the gap (R230b);
    **reader helps both scans** if an arm raises FLAIR without closing the gap; **scan-limited** if no arm raises FLAIR
    and every arm's FLAIR gain has its interval's upper end under m (a gain of m or more excluded for each); else
    **unresolved**.
- **Described, not ruled:**
  - each arm's T1 and FLAIR reads for VENT, MTL and DGM, raw and own parts; the boxes each arm picks;
  - per measure (the 8 DGM, 12 MTL and 6 VENT measures): own-part R² for T1, FLAIR and, from the old bank on the same
    subjects, stored FLAIR, under B, with paired intervals. This is the per-measure breakdown of stage 227's alignment
    change the user asked about. With 26 measures, about one interval in twenty clears zero by chance, so none is
    read as a finding;
  - across all 256 boxes, the distribution of each box's own-part read change from stored to aligned FLAIR (median,
    quartiles, the number of boxes gaining at least .02): whether alignment helped a little everywhere or a lot in a
    few boxes.
- **Expectation (before results), low confidence:** M raises both scans' DGM (both hemispheres together) by about
  .02–.04 without closing the gap, so "reader helps both scans"; G, C and A no different; DGM overall
  **scan-limited or reader helps both scans**, not reader-limited. MTL the same.
- **What follows from each verdict:** reader-limited → the per-box codes' bar was too low; rerun stage 223's code
  comparison with the better reader before any training. Reader helps both scans → adopt the better reader for every
  read (bars and codes alike), with no change to the claim. Scan-limited → stage 223's claim stands as the limit of a
  T1–FLAIR code; the only lever left for DGM is a different partner scan (a second-visit T1), and that is the user's
  call given the 14 Jan abstract.
- **Data rule.** Per-subject data stays on the cluster; only `score.json`, `rules.txt` and the log come back, each
  checked for subject IDs. The noise check runs on the PC on synthetic data only.
