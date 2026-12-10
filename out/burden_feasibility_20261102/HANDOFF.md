# Burden feasibility: handoff (rewritten 27 Nov 2026)

This file holds what matters now: the goal, how to run things, the findings the paper rests on, what is running and
what comes next. The full history to 27 Nov, merged from both sessions' copies, is in `HANDOFF_archive_20261127.md`.
Its section 7 (items 1–70) and section 9 (each stage's rules, written before its results) are the record behind
everything here. Item and stage numbers below, and "HANDOFF section 9" in scripts' docstrings, refer to that archive.
Repo-wide conventions are in `CLAUDE.md` at the root.

**Since 10 Dec 2026 this file is short.** At 1.16 MB it had grown past what a session can read whole, so it was
split. Nothing was reworded: each part moved verbatim. The file as it stood is kept byte for byte in
`HANDOFF_archive_20261210.md` (a record; do not edit it), and `HANDOFF_split_20261210.json` lists where each of
its line ranges went.

- **Read this file whole before working.** It holds the goal, how we work (section 2, with the stage-number list),
  setup, the findings the paper rests on, the theory's outline, every stage's one-line verdict (section 8), next
  steps and what was dropped.
- **A stage's rules and readings** are in `causal/stageN/NOTES.md` (section 6 lists the exceptions). Read the notes of
  every stage you work on or cite.
- **The theory checks** (S1 onwards) are in `HANDOFF_checks.md`; **the dated log** (section 1's entries until 10 Dec 2026) is
  in `HANDOFF_log.md`.
- **Where to write.** A stage's rules and readings go in its `NOTES.md`, rules before results as before. Its verdict
  goes in section 8 and is kept current: a correction changes the row too, and marks the withdrawn sentence where it
  stands in the notes. Dated entries go at the end of `HANDOFF_log.md`. No stage detail goes in this file.

## 1. Where things stand

- **The paper: "identifiable in theory, missed in practice".** Yao et al.'s multiview theorem says a contrastive code
  as wide as the shared content (matched width) is a one-to-one function of that content. On a synthetic paired
  T1/FLAIR brain-MRI bank with a known causal model, the matched-width code (8 units for 7 factors) keeps all seven
  factors in only about half of training runs, and no change to training fixes that.
- **The method: identify wide, chart narrow.** Train slightly wider (10 units), keep the run whose code best
  predicts the other runs' codes, and compress it with a non-linear chart. On fresh seeds (stages 85 and 97) the wide
  codes, the pick and the label-free width (7) replicate. Read non-linearly, charts at the rule's width (|C|) are
  complete in 28 of 28 on both banks (stages 96 and 97); the linear hold rule passes 14 of 28. So what fails at |C|
  is linear readability, not content. One unit wider, charts pass the linear rule in 25 of 27 (stage 97: 8 of 10).
  Where the lesion's position is shared, complete wide codes are rare (sections 4 of 10, drawn bank 0 of 19), and
  without code batches there are none.
- **3 Dec, about 11:25: the user's decision on the criterion.** "the thing is i don't think we need to chase linear
  readability; we need consistent completeness, even if it's non-linear".
  - **The target is completeness:** every own part's kernel R² at least .7 of the readings' ceiling, in both views,
    and consistently across seeds. The linear hold rule is described from now on, not required.
  - **Read this way, the crops (S12, S13) are complete in every crop arm:** 6 of 6 at 7, 11 and 18 units, against
    0–3 of 6 for whole views at the same widths.
  - **But read on the whole view, crops plus whole views at 7 units are not complete (0 of 6).** And on the main
    bank the method's charts already hold when read non-linearly (stage 96: 18 of 18 at |C|; stage 97: 10 of 10).
  - **The open comparison is crops against the method itself,** and on the harder banks.
  - **Corrected 3 Dec about 15:45** (a read-only search of both handoff files, checked against the source lines).
    - The counts above are not all the same measure. Stage 96's and 97's are the kernel hold: both kernel-ridge
      values at least .40 in both views (line "A code holds non-linearly …" in stage 96). They are not .7 of the
      ceiling, a rule used only in the simulations S6–S13.
    - The harder-bank counts I cited before (stage 92 A's 5 of 10, stage 85 E2's none; also finding 10's 0 of 5,
      0 of 19 and 4 of 10) are linear hold counts. Stage 92's adds a section-accuracy condition.
    - So the harder banks were never read non-linearly, and whether the method's completeness is inconsistent there
      is open. Stage 116 reads them (section 6).
- **Paper draft:** the theory section is `paper/theory-matched-width-draft.tex` (four `\todo` notes for the user).
- **Not committed:** everything since `79ba8bc` in this checkout (stages 75–77, 84–86, `pool_check.py`,
  `panel_check.py`, `continue_check.py`, `warm.py --sufficiency-weight`, tests). The other session's work (stages
  78–83, items 63–66) is on `fork/temporal009-attention-full-width` at `7fab9e7`. Merge and commit only when the user
  asks; the archive already holds both sides' text.

- **The dated log** of what happened when (this section's entries until 10 Dec 2026) is in `HANDOFF_log.md`. New
  entries go at its end.

## 2. How we work with the user

- **Rules before results.** Every stage gets written rules (what counts as works and fails) and an expectation in
  this file before any of its results exist. A change after that is recorded with its reason, and only before results.
  Read results against the rules; report misses plainly.
- **Ask before:** any new Run:ai submission, any commit or push, anything destructive. Commit only when asked; name
  files explicitly in `git add` (the tree holds the user's unrelated uncommitted work); end messages with the
  attribution line.
- **Agents run on the PC directly** (`ng24@sie114-u-pc`, RTX 3090, repo `~/projects/multiview-crl`) and reach Run:ai
  over `ssh aicheadnode`.
- **Never edit `run_pc.sh` in place while a stage runs:** bash reads it by offset. Edit a copy and `mv` it over, or
  append below the running block.
- **Run heavy reports one at a time** (`style_audit.py`, bundles, audits): 16 CPUs, and each uses many threads.
- **ADNI per-subject data stays on the cluster** (the user's rule since stage 90): codes, exports, subject-id files
  and the bank's manifest stay in the cluster checkout (`adni/`). Only aggregate reports (curves, accuracies,
  counts) come back to the PC. Anything per subject needs the user's explicit OK first. (On 1 Dec this session
  copied stage 90's exports to its scratchpad for about 20 minutes before the other session pointed to the rule; the
  copies were deleted.)
- **Another Claude session may be working in the same tree** (it writes under `causal/stage78`–`83`). Do not touch
  its files; agree stage numbers before using one (the next free number is 174). 173 is multiview-crl-e0's new ADNI labels against the codes: UC Davis FLAIR WMH volume, DTI tract measures, vascular risk (vital signs, Hachinski, medical history) and amyloid PET, read from the contrastive codes and the autoencoders at matched width (does one objective keep a measured factor the other drops?), and tested against the contrastive-only content (claimed 10 Dec about 12:45; the user downloaded the tables after the 7 Dec proposal and said "pull it to the pc and use it"; copying the tables to the cluster and the job need the user's OK). 172 is multiview-crl-62's follow-up to stage 167: arm B (per-parcel batches) trained to 80,000 steps, and the same with stage 169's dense readout, seeds 166–170 (claimed 10 Dec 05:50; the user: "Ok let's do that. Submit when you've written."; writes under `causal/stage172/`). 171 is multiview-crl-62's third candidate arm, rules and code only until stage 167 is read and the user chooses (claimed 9 Dec 23:06; the user: "Write up stage 171"): each parcel gets its own pair of backbones, untied from one shared start; it writes under `causal/stage171/` Since 10 Dec 12:34 it is to run as a test: B80's settings with `--untied`, 40,000 steps, seeds 166–170, against B80 at 40,000 (the user: "could we maybe run the separate networks idea on the cluster as a test?", then "yes"). CREATE is fully booked, so it runs on Run:ai, after the user's OK. 169 and 170 are multiview-crl-62's two candidate follow-up arms to stage 167, rules and code only until stage 167 is read and the user chooses (claimed 9 Dec 22:40; the user asked for both): 169 replaces each parcel's averaged summary (TailCode) with a dense readout, 170 gives each parcel a learned (Gumbel) mask over its units; both write under `causal/stage169/` and `causal/stage170/`. 168 is multiview-crl-62's evaluation of stage 166's runs: where each parcel's content sits in the code, whether training was still improving the reads, a matched-width bar, and how much signal each parcel's two views share (no training, on the PC; claimed 9 Dec about 11:35; the user asked "Can you fully evaluate the results of stage 166 and draw any further conclusions on the training and readout"; writes under `causal/stage168/`; stage 166's files are read only). 167 is multiview-crl-62's follow-up to stage 166: the same GEO16 parcel training on the synthetic bank, trained twice as long (arm A), and twice as long with each parcel's batch drawn from its own block's code neighbourhoods (arm B), seeds 166–170 (claimed 9 Dec about 10:40; the user asked "How can this be? The parcels can't be that bad" and "Can you think of a way to improve this", then said "Yes" to writing the rules and the batch change; every Run:ai job needs the user's OK; writes under `causal/stage167/`; stage 166's files are read only). 166 is a desktop session's contrastive training on GEO16's parcels: stage 145's crop trainer with the 16 geometric parcels, 8 units each; synthetic first (S166: each block holds what its parcel shows; T166: it tolerates the shift that costs fixed-voxel components), then ADNI (A166: the blocks against the parcels' components on the measure groups) (claimed 8 Dec 19:10; the user asked whether the contrastive model was ever trained on GEO8 or GEO16 crops, then said "Yes, write rules"; every Run:ai job needs the user's OK; writes under `causal/stage166/`). 165 is a desktop session's test of why ADNI's crops read their own anatomy weakly: more components, position-free summaries, dilated crops and each person's own crops against stage 156's features, with a synthetic misalignment control first and a second-segmentation reference (no training; claimed 8 Dec 18:40; the user said "Test the crop readout"; copying the segmentations and the Run:ai job need the user's OK). 164 is a desktop session's check of whether the 2 mm autoencoder's NfL link (stage 159) is scanner or age left over: stage 159's test again with scanner cells (site × phase and protocol pairs), each scan's quality statistics, or age entered flexibly also removed, against a shuffled control, plus which view carries it (no training; claimed 8 Dec about 18:40; the user said "Yes, draft rules"; the Run:ai job needs the user's OK). 163 is a desktop session's check of what MT's shared directions are (stage 161): each crop's features with scan nuisance (position, scan statistics, crop coverage) or FreeSurfer and demographics removed, then stage 161's counts again (no training; claimed 8 Dec 18:25; the user said "Yes, write rules"; the Run:ai job needs the user's OK). 162 is a desktop session's longitudinal step 0 on the synthetic main bank: a second visit rendered for the 1,000 test subjects (a re-scan, each factor's own part moved, the move passed down the SCM), and whether a code that lost a factor's own part misses that factor's change (no training; PC only; writes under `causal/stage162/`; claimed 8 Dec about 15:40; the user said "Yes, rules and build" to `LONGITUDINAL_PROPOSAL.md`'s step 0). 161 is a desktop session's label-free crop-pair sharing: how many dimensions each pair of crops shares image to image (kernel ridge, across scans), raw and after a global direction is removed, on synthetic then ADNI (claimed 8 Dec 15:07; the user said "run the kernel CCA check between crop pairs"). 160 is a desktop session's crop training with learned sharing (Yao et al., ICLR 2024): one encoder per crop and view with learned per-crop gates, InfoNCE on the units each pair keeps; synthetic first (rule S160), then ADNI's ANAT crops (rule A160) (claimed 8 Dec 14:54; the user said "i like the 2. Crop training with learned sharing version"; the Run:ai job needs the user's OK). 159 is a desktop session's marker test beyond FreeSurfer at 2 mm: each code's content after the whole FreeSurfer table, age, sex, APOE4 and acquisition are removed, tested against the plasma, CSF and tau PET markers (stage 147's tests), against the 2 mm autoencoder, the floor and the image itself, then per crop (no training; claimed 8 Dec about 14:20; the user said "Yes, draft rules"; the Run:ai job needs the user's OK). 158 is a desktop session's ADNI step A with a less strict own part: each measure column minus only the shared atrophy scores (the first principal components of the group-balanced columns), on stage 156's cached inputs (no training; claimed 8 Dec 13:58; the user said "Yes, do both"; the Run:ai job needs the user's OK). 157 is a desktop session's 1 mm step: a 1 mm bank and its check (the gate), a 1 mm autoencoder, stage 131's recipe trained at 1 mm, and stage 144's comparisons at 2 mm against 1 mm (claimed 8 Dec about 09:35; the user asked "can we train a contrastive model on 1mm and an autoencoder on 1mm and then run some of the comparisons again", then said "Yes, write rules"; each submission needs the user's OK). 156 is a desktop session's ADNI region sub-blocks at 2 mm: anatomical and geometric crops, FreeSurfer measure groups as the ceiling, stage 149's read map on the 2 mm contrastive codes and autoencoder (no training; claimed 8 Dec about 09:45; the user said "sure let's do that"; the Run:ai job needs the user's OK). 155 is a desktop session's region map on the method's charts: stage 149's read map, unchanged, on stage 97's 7- and 8-unit charts of the M10 codes, with a curve ceiling described (no training; claimed 7 Dec about 22:40; the user said "Yes, draft rules"). 154 is a desktop session's both-scan gap and the autoencoders' own left-over (no training; claimed 7 Dec about 22:45; the user said "Yes, draft rules"). 153 is the region-map session's reversed read map: each crop's subspace from what its image depends on given the whole code, then stage 149's pieces (no training; claimed 7 Dec about 20:30; the user said "Yes, draft rules"). 152 is the region-map session's conditional read map (claimed 7 Dec about 18:20). 151 is the region-map session's label-free parcels (claimed 7 Dec about 17:50). 150 is another session's TwoNN at 2 mm (rules written 7 Dec about 16:06). 149 is the region-map session's read map (claimed 7 Dec about 14:20). 148 is multiview-crl-e0's controls for stage 147: the contrastive content against a strong base, the roles swapped (the autoencoder's content against the contrastive codes, with two new 64³ autoencoder seeds as its partners), both with acquisition in the base, and how much of the content the autoencoders predict (one A100 job for the two seeds, then the CPU analysis; claimed 7 Dec about 13:35; multiview-crl-62 proposed the swap and the partner fix; the user said "ok" to rules with the clean fix). 147 is multiview-crl-e0's direct, power-calibrated tests of the contrastive-only content against every clinical label: the content's own directions, linear partial R² with permutations, FDR across targets, a spike-in power check on the real data, and Cox and weighted-slope models for prognosis (no training; one CPU job; claimed 7 Dec about 13:13; the user asked "are you sure this is the best way to test this association?", then said "yes" to rules for this design). 146 is multiview-crl-e0's further labels for the contrastive-only content on ADNI: whether seed 42's code adds to both autoencoders for prognosis (decline and conversion within 3 years), tau PET and CSF, the neuropsychological battery, and handedness and ancestry, from tables already in the user's ADNI folder (no training; one CPU job; claimed 7 Dec about 12:49; the user asked "is there anything else in the adni datasets that we could use to test for association/causal links with the 'leftover' parts?", then said "yes let's do this" to rules for the four on-hand tests; copying the tables to the cluster and submitting need the user's OK). 145 is the region-map session's sub-blocks from regions: the factor map of stage 137's four crops (each factor's unique visibility, its signature and the pieces they predict), the code's region map (each crop regressed on the whole code, pieces found without labels) on the bank's existing codes, and crop training with one 8-unit block per crop if the crops separate at least 5 pieces (claimed 7 Dec about 11:10; the user said "Include crop training" to these rules; the A100 job needs the user's OK; writes under `causal/stage145/`). 144 is multiview-crl-e0's 2 mm step: a 2 mm autoencoder (stage 120's trainer on `bank_n4_96`), then stages 139–143's comparisons rerun at 2 mm against the same at 3 mm (code-to-code, clinical, own parts, naming), and a count of the bank's FLAIR protocols (claimed 7 Dec about 10:24; the user said "I think we need to run everything at a higher resolution because that's where the fine information is", then "Yes" to writing these rules with stage 143 run at 3 mm meanwhile; each submission needs the user's OK). 143 is multiview-crl-e0's naming of stage 141's contrastive-only content on ADNI: the part of seed 42's 20-unit code that the autoencoders cannot predict and the other seeds can, read against FreeSurfer, clinical, acquisition, scan-statistics and geometry labels, and mapped onto the bank's voxels (no training; one CPU job; claimed 7 Dec about 10:07; the user said "Sure let's do that" to rules for it, and asked at which resolution stages 141 and 142 ran: 3 mm). 142 is multiview-crl-e0's joint clinical readout on ADNI: whether the contrastive code adds to the autoencoder's code, and the reverse, for diagnosis, cognition, amyloid and the plasma markers (one CPU job; claimed 7 Dec about 08:56). 141 is multiview-crl-e0's code-to-code test: what each code predicts of the other (the contrastive code from the autoencoder's and back), against the part another seed reproduces, first on the synthetic bank (stage 123's codes, on the PC), where the autoencoder is known to miss burden's own part, then on ADNI (one CPU job; claimed 7 Dec about 08:56). For both, the user asked "is there any way to test whether the contrastive model contains any info that the autoencoder misses? Apart from freesurfer readings", then said "Let's do both" and chose to submit stage 140 and write both stages' rules. 140 is multiview-crl-e0's 2 mm own parts: stage 139's readout on stage 131's 2 mm codes (seeds 42, 1, 2) against the same seeds at 3 mm, with the 2 mm image; does WMH's own part become readable from T1 (shared) at 2 mm, and do the 2 mm codes read the own parts better? A gate for a 2 mm autoencoder (no training; claimed 7 Dec about 08:27; the user asked "What if we run the contrastive model at full resolution?", then said "Ok" to writing these rules; submission needs the user's OK after seeing them). 139 is multiview-crl-e0's own parts of FreeSurfer's measures on ADNI: each measure's residual on the table's main axes, and stage 112's own parts of the five anchors, read from stage 138's representations; does the autoencoder fall behind there? (no training; claimed 7 Dec about 00:48; the user asked "What about reading the 'own parts' of each of the factors? Wouldn't that improve in the contrastive model", then said "Yep" to writing its rules and submitting once seen). 138 is multiview-crl-e0's ADNI comparisons across FreeSurfer's whole table (UCSFFSX7: subcortical and cortical volumes, thickness, area) on stage 134's representations: view symmetry, the autoencoder's deficit against structure size, cross-view transfer (no training; claimed 6 Dec about 20:20; the user asked "can we run other comparisons to see this" about the ADNI section). 137 is multiview-crl-e0's region-crop views on the synthetic bank's images (S13's design: four crops per view, one 7-unit code), with a geometry gate before any training (claimed 5 Dec about 18:52; the user said "Ok let's do that"). 136 is multiview-crl-e0's 16-unit synthetic autoencoder: stage 123's trainer and job script unchanged at 16 units, seeds 76–80, one A100 job, against stage 99's 16-unit contrastive codes (claimed 5 Dec about 17:07; the user said "Sure" to writing its rules; submission needs the user's OK). 135 is multiview-crl-e0's check of how much of stage 123's synthetic adjustment gap comes from lesion burden: stage 123's effect task with burden, the other factors or noise columns added to each code, per-factor readouts and the codes' covariance spectra (no training, on the PC; claimed 5 Dec about 16:53; the user asked "Is all the synthetic gap really coming from the lesion??"). 134 is multiview-crl-e0's stage 105 anatomy readout on the autoencoders (64³ and 16³, trained and untrained) beside the three ADNI picks, their twins, the method's charts and the image (claimed 5 Dec about 15:13; the user asked for it). 133 is multiview-crl-e0's tests of why the synthetic autoencoder's causal disadvantage does not transfer to ADNI: whether ADNI's per-scan z-scoring removes the style the synthetic autoencoder spends units on, how view-specific the codes are on each dataset, and whether stage 112b's benchmark can see a code that misses an anatomy factor (claimed 5 Dec about 10:48; the user asked for it). 132 is multiview-crl-e0's stage 112b confounding benchmark (committed code, unchanged) with the 64-, 256- and 512-unit codes' 14 and 32 shared directions and their twins added as adjustment sets (claimed 5 Dec about 10:35; the user asked for it). 131 is multiview-crl-62's 2 mm training: stage 90 C's 20-unit recipe on `adni/bank_n4_96`, seeds 42, 1 and 2, scored against the same seeds at 3 mm (claimed 4 Dec about 17:28; the user asked for it after stage 130 said no gain: "let's do training at 2mm"). 130 is multiview-crl-62's 2 mm ADNI bank (`adni/bank_n4_96`) and its check: does the 2 mm image carry FreeSurfer anatomy that the 3 mm image does not? Training the recipe at 2 mm (step 2) follows only if the check says so (claimed 4 Dec about 16:10; the user asked for it). 129 is multiview-crl-e0's method charts (stage 90's chart tool, unchanged) of the 64- and 256-unit codes after a 32-component reduction, at 14 and 17 units, through stage 126's analyses (claimed 4 Dec about 15:55; the user asked for it). 128 is multiview-crl-62's protocol-path confounding benchmark: stage 112b's tasks plus one whose treatment also depends on the T1 protocol family, with the codes, charts and autoencoders as adjustment sets (claimed 4 Dec about 15:30; the user asked for it; rules in section 6). 127 is multiview-crl-e0's 512-unit ADNI contrastive codes (stage 114's recipe, three seeds) and their TwoNN width (claimed 4 Dec about 15:10; the user asked for it). 126 is multiview-crl-e0's stages 118–124's biomarker analyses on the 64- and 256-unit codes with 32 shared directions instead of 14, against the 14-unit autoencoder (claimed 4 Dec about 15:10; the user asked for it). 125 is multiview-crl-62's acquisition-nuisance audit of ADNI's codes: stage 106's scanner audit plus each scan's own noise and contrast, read from the contrastive codes and charts and from both autoencoders (claimed 4 Dec about 15:05; the user asked for it; rules in section 6). 124 is multiview-crl-e0's stage 120 64³ autoencoder (and its untrained version) through stages 117–121's analyses (marker tests, flexible linear test, consensus graphs with MMSE as a sink), plus what separates p-tau217 from the image in every group (claimed 4 Dec about 12:00; the user asked for it). 123 is multiview-crl-62's reconstruction baseline on the synthetic main bank: autoencoder codes against the contrastive codes in completeness, style and stage 95's causal benchmark (claimed 4 Dec about 11:30; the user asked for it; rules in section 6, written about 11:35). 122 is multiview-crl-62's stage 112b confounding benchmark with stage 120's and the stage 115b follow-up's autoencoder codes added (claimed 4 Dec about 11:30; the user asked for it). 121 is multiview-crl-e0's check of the linear test's one-test links with every conditioning node entered flexibly (claimed 4 Dec about 10:10; the user asked for it). 120 is multiview-crl-62's full-resolution (64³) rerun of the stage 115b follow-up's 14-unit autoencoder baseline and its comparison (claimed 4 Dec about 09:55, agreed with multiview-crl-e0; the user asked for it; scripts in `causal/stage120/`). 119 is multiview-crl-e0's re-run of stages 117b's and 118's full-sample graphs with MMSE as a sink (claimed 4 Dec about 09:15; the user asked for it). 118 is multiview-crl-e0's biomarker graphs on the wide ADNI codes (64 and 256 units, three seeds, their top 14 shared directions against untrained twins built for it; claimed 4 Dec about 00:15; the user asked for it). 117 is multiview-crl-e0's ADNI age and marker check (GFAP with age entered
  non-linearly; marginal image–marker tests; claimed 3 Dec about 22:45; the user asked for it; read 3 Dec about 23:00).
  116 is multiview-crl-e0's non-linear re-read of the harder banks' existing codes
  (claimed 3 Dec about 15:45; the user asked for it, step 2 of the recommendations). The autoencoder baseline once
  planned as 116 became the other session's stage 115b follow-up. 115 and its
  extension 115b (the image as one block node) are multiview-crl-e0's causal discovery on ADNI's codes with
  plasma biomarkers (claimed 3 Dec about 11:00; the user asked for it; writes under `causal/stage115/`). 114 is multiview-crl-e0's 256-unit ADNI
  codes (stage 113's design one width up; claimed 3 Dec about 10:15; the user asked for it). 113 is multiview-crl-e0's wider ADNI
  codes (96 and 128 units, with a TwoNN calibration at those widths; claimed 2 Dec about 16:30; the user asked for
  it; read 2 Dec about 22:15). 112 is multiview-crl-e0's ADNI causal
  benchmark (plan item E8d; no training; ADNI per-subject data stays on the cluster; writes under `causal/stage112/`;
  claimed 2 Dec about 16:10; the user asked for it). 111 is multiview-crl-62's Euclidean
  loss (S10's, no sphere, τ .2) on the main bank at 8 units, seeds 6–15 (claimed 2 Dec; the user asked for it). 110 is
  the paper-outline session's
  plain-InfoNCE baseline at 8 units (seeds 6–15, Run:ai; runs `…fixedpos_abl_plain_c8_20k_a100_sN`, scripts in
  `causal/stage110/`; the user asked for it; agreed with the other session 2 Dec 12:35; read 10 Dec, item 88). 109 is the paper-outline session's
  48- and 64-unit ADNI codes (stage 90's recipe, three seeds per width; does TwoNN level off; Run:ai; the user asked
  for it; read 2 Dec, item 87). It imports the cluster's `stage107/adni_purepy.py` (sha256 ce1c901f4d23) unchanged, so keep
  `same_visit_subjects`, `code` and `estimate` as they are. 108 is the paper-outline session's
  TwoNN calibration on synthetic codes (can TwoNN at n = 1,412 tell a width of 12 from 16; no ADNI data; it imports
  `causal/stage107/width_estimators.py` read-only, so keep `twonn`, `levina_bickel` and `standardize` unchanged; the
  user asked for it; read 2 Dec, item 85). 107 is this session's search for a width estimate that does not follow the code's width (no
  training; banks, then ADNI on the login node; read 2 Dec, item 84; the user asked for it).
  106 is this session's ADNI block audit (the cross-view agreement curve and a scanner audit of stage 90's codes; no
  training; the user asked for it; read 2 Dec, item 82). 105 is the paper-outline session's
  FreeSurfer anchors on ADNI (no training; claimed 1 Dec; the user asked for it). 104 is the other session's
  exogenous chart of stage 97's ten 10-unit codes (no training; the user asked for it). 103 is the other session's seed 4
  continued to 400,000 steps from stage 93's control arm (the user asked for it). 101 and 102 are this session's
  offline test of a worst-direction prediction gap and its shift test on independent factors (agreed with the other
  session 1 Dec). 100 is the other session's
  AnInfoNCE run at 8 units (the user asked for it). 99 is this session's too-wide test of the causal estimates. 96 is
  this session's non-linear
  completeness check, 97 its fresh-seed test of the method, and 98 its hold-rule threshold sweeps. 93 is this
  session's learning-rate
  test on seed 4. 94 is held for the other session's proposed 13-unit quarter-bank run until the user
  decides. 95 is this session's causal benchmark of the charted codes.
- **Writing style:** define every term at first use; plain words and short sentences; numbers as T1 / FLAIR.
- **Keep this file current:** a stage's rules before its results, its reading as a finding after.

## 3. Setup

### Data

- **`bank.py`** renders synthetic subjects: 64³ volumes, 2,000 / 400 / 1,000 train / validation / test subjects.
  Each subject has 7 anatomical factors drawn from a known causal model (an SCM, structural causal model):
  ```text
  brain → ventricle → burden → temporal ← thickness ← brain;  temporal → sulcal;  lr (left–right) alone
  ```
  Each child is `leaky_relu(weighted parents) + 0.4 × its own noise`. A factor's **own part** is that noise: the
  variation its causes do not explain. Each view (T1, FLAIR) has its own style (gain, bias, noise level), drawn
  independently, so style is not shared content.
- **`bank_causal_nofield_fixedpos`, the main bank:** the multiplicative intensity field off, the lesion at a fixed
  site. The shared content is the 7 factors (|C| = 7). Matched width under the cosine is |C| + 1 = 8 units.
- **`bank_causal_nofield`, the drawn bank:** the same with the lesion's position drawn, so |C| = 10 (the factors and
  the lesion's x, y, z); matched width 11. Its position is a near-unique fingerprint that takes about half a narrow
  code (item 39), which is why the fixed bank became the main one.
- **`residual_bank.py`** adds each view's normative residual (the scan minus the training mean and its first 16
  principal components).
- **ADNI:** `adni_bank.py` writes paired ADNI scans in the same layout for `warm.py --real` (stage 68, Run:ai).

### The model and the frozen recipe

- **`warm.py BANK RUN cold STEPS EVERY [options]`** trains one encoder pair.
- **The frozen recipe** (every matched-width and wide run since stage 64):
  ```text
  --pool tail --t1key t1_04 --residual --jitter 2 --rotate 3 --patch-weight 0 --contrastive-loss-type infonce
  --predict-weight 1 --code-batches 500 --code-neighbours 31 --content-units N --seed S;  20,000 steps, evals every 2,000
  ```
  - Input: the scan and its normative residual as two channels. Separate T1 and FLAIR conv backbones give a 64-channel
    16³ map.
  - TailCode pooling (`--pool tail`): the map's average (GAP) plus rectified tails over the interior cells, 448
    features, a per-view BatchNorm gauge, then a head shared by the views; the code is its first N outputs.
  - InfoNCE (temperature .1, cosine on codes standardized per batch, the other view's codes as negatives).
  - Code batches: every 500 steps each batch is rebuilt as an anchor and 31 of its nearest subjects in the current
    code (no labels), so the loss pays for what the code does not yet separate.
  - Independent jitter: each view gets its own random 2-voxel / 3° move every step.
  - The prediction term: each view's code predicts the other view's whitened GAP (from a momentum copy) through a
    linear map.
  - Each of the residual, the jitter and the prediction term is needed; the tails keep a narrow code linearly
    readable; code batches beat uniform batches on everything (items 41, 42, 44).

### Holding all seven factors: the rule

- A code **holds** when, on the 1,000 test subjects and in both views, the own-parts spectrum's last value (the R² of
  the least-recovered direction of the seven own parts) and the ventricle–burden worst direction are each at least
  .40 (`holds.py`, `own_directions.py`, via `pool_check.py`). "Last value" near 0 means one own-part direction is lost.
- Raw factor R² misleads on the causal bank (a code can read burden .73 from its causes alone); read own parts.

### Tools in use

| tool | what it does |
|---|---|
| `causal_bundle.py RUN OUT.npz` | a run's test codes, latents and own parts (needed by every score below) |
| `pool_check.py export / detect` | exports codes and GAP (`causal/pool/RUN.npz`); `detect OUT.json LABEL=RUN...`: holds, last values, worst direction and ρ1 per run, by cell |
| `panel_check.py` | cross-seed completeness (stage 84 A), the chart-width rule (84 B), and stage 85's `panel` and `pipeline` |
| `chart_check.py` | the non-linear chart of a wide code (`--units U`, `--certificate`: held-out rebuild error with a bootstrap bound) |
| `continue_check.py`, `long_check.py` | trajectories of continued runs (stages 86, 81) |
| `style_audit.py OUT.json RUN...` | each view's gain, bias and noise read from the code against a null |
| `gap_content.py` | factors read from the code and from the backbone's GAP (stage 77) |
| `eval.causal.tabular_benchmark`, `block_tabular.py` | downstream: effect estimation (AIPW, linear and rbf learners) and causal discovery with tabular variables |

### Running things

- **Python and paths:** `/home/ng24/miniconda3/envs/monai_env/bin/python`, from the repo root, with
  `PYTHONPATH=out/burden_feasibility_20261102:out/regional_pilot_20261028/shim:.`. Tests: `python -m unittest
  tests.test_NAME` (no pytest). Results stay on the PC (`runs/`, `logs/`, `causal/`; `*.json` is git-ignored).
- **`run_pc.sh STAGE...`** runs numbered PC stages (`DRY=1` prints, `PARALLEL`, `PY`); finished arms are skipped.
  Newer stages keep their scripts in `causal/stageNN/` instead.
- **Run:ai.** Host `aicheadnode` (ssh, BatchMode). Checkout `/nfs/home/nglazman/crl-2/multiview-crl` at `3b83c41`,
  whose tracked `warm.py` is the one every A100 recipe run used. Untracked there: `runai_warm.sh` (this checkout's
  version: one run per call, `WARM` and `THREADS` variables) and job folders `stage77/`, `stage83/`, `stage85/`,
  `stage86/`.
  - Submit as `submit_stage85.sh` does: `runai training standard submit NAME --project nglazman --image
    aicregistry:5000/nglazman:multiview-crl --run-as-user --large-shm --node-type A100 --gpu-devices-request 1
    --cpu-core-request 16 --cpu-core-limit 32 --cpu-memory-request 64G --cpu-memory-limit 128G --host-path
    path=/nfs,mount=/nfs,readwrite --command -- bash -c "..."`. Check names are new on both machines first.
  - Timing: one 20,000-step run alone about 2 hours; five side by side in one job about 3.5–4 hours.
  - Copy finished runs back with `scp -r` after checking the log ends in `DONE`.
  - **Name hazard:** the cluster's `runs/` holds stage 74's 8- and 10-unit runs at seeds 42, 3, 4 under exactly the
    names of this PC's stage 64–65 runs. Never copy those back.
  - The same seed can hold on one GPU type and fail on another (stage 71a): compare arms on one GPU type.

## 4. Findings the paper rests on

1. **Matched width holds about half the time.** The frozen recipe at 8 units on the main bank holds in 3 of 5 seeds
   on the PC (stage 64) and 5 of 10 on A100s (seeds 6–15, stage 76 B); about half of 8- and 9-unit codes hold
   (item 51). Which seeds hold is a lottery, and the GPU type changes it (items 50, 51, 58, 61). A failure costs the
   causal outputs: across 15 codes, the failures' effect bias is .115 / .113 against the holders' .067 / .057 (rbf
   learner; tabular covariates alone .60), and their image–tabular F1 is .09–.11 lower (stage 95, item 75).
2. **What is lost, and to what.** A failing code loses one own-part direction outright, usually in the
   ventricle–burden plane, and spends that unit on a curve: a non-linear function of factors it already holds.
   Holders spend one unit on curves, failures two (items 46, 56, 58). Wider codes put every unit past the seventh into
   curves (joint functions of several factors, boosted R² about .75), never style or new content, and their intrinsic
   dimension is the factors' (TwoNN 6.36 for 16-unit codes against 6.37 for the true factors) (items 63, 64). No code
   carries style at any width (items 23, 63).
3. **No change to training makes 8 units reliable.** One bank, 5–10 seeds each: a faster code-batch rebuild (items
   49, 50), prediction weight 3 (49), a compressed 10-unit start (52), a harmonic penalty (54, worse), temperature 1
   (56, worse), a projector head at the code's width (58), a wider 16-output projector (69: 2 of 10), a sufficiency
   term on what the views share beyond the code (67: 0 of 10; it also degraded the backbone), and a fresh head on a
   frozen backbone (65: 0 of 3).
4. **Longer training helps slowly and not always.** 10,000 more steps repaired no seed (item 52). 40,000 more (three
   times the recipe) repaired seed 42, whose lost direction rose steadily from .01 to .44 and held at the last
   checkpoint, while seed 4's stayed at .00–.03 as its gap moved between burden and left–right (item 70). To 120,000
   steps (six times the recipe, stage 86, item 72) seed 42 stays complete (last .57 / .55) and seed 4's last value
   creeps from .01 to .10, a quarter of the way to holding, its gap settling on left–right. To 180,000 steps (nine
   times, stage 86b, item 74) seed 4 still fails. Its last value reaches .19 / .16, under half the .40 it needs, and
   since 130,000 it has gained only about .005–.01 per 10,000 steps. A larger step does not speed it usefully (stage
   93, item 77): over 20,000 more steps, three times the rate ends .02 / .03 above the recipe's rate, and ten times the
   rate drops the last value to .07–.12. Twenty times the recipe does not repair it either (stage 103, item 86).
   From 200,000 to 400,000 steps its last value moves from .20 / .22 to .22 / .22 (+.0013 / +.0004 per 10,000), and
   it fails at every scored checkpoint: the creep has stopped.
5. **ρ1, a failure detector at matched width, with limits.** ρ1 is the top held-out canonical correlation between the
   two views' backbone features once each is regressed on its own code (`pool_check.py detect`). At 8 units failures
   read higher than holders in 69 of 69 within-cell pairs, and the lowest ρ1 among three runs held whenever one did
   (items 59, 61). It fails at 9–10 units (7 of 10 pairs, item 60). It is measured against the run's own backbone,
   so training on it lowers it without fixing the code (items 65, 67): use it only to rank runs of one recipe.
6. **Identify wide, chart narrow: complete at |C| read non-linearly, linearly readable at |C| + 1 (stages 82, 85, 87,
   96, 97 and 99, items 66, 71, 73, 76, 78 and 79).** Read non-linearly (kernel ridge), the charts at exactly |C| of holding
   parents are complete in 18 of 18 on both banks, while the hold rule's linear readout passes 8 of 18. On ten fresh
   seeds (stage 97) that is 10 of 10 (linearly 6 of 10), and one unit wider the linear rule passes 8 of 10. Below,
   "holds" is the linear rule. A
   non-linear chart (an MLP autoencoder, shared by the views, of the wide code's whitened shared canonical directions,
   fitted on training subjects) brings a holding 9- or 10-unit code to 8 units without loss: it holds wherever its
   parent holds (13 of 13), own parts within .05. At 7 units it holds in 7 of 9; the two failures (stage 85) drop a
   weak direction and spend units on curves, as matched-width training does. With the lesion in one of four sections
   (|C| = 8, the section counted as one dimension) the chart holds at 9 units in 4 of 4 and at 8 in 0 of 4, each
   failure losing part of burden. In all: at |C| 7 of 13, at |C| + 1 17 of 17; with stage 97, 13 of 23 and 25 of
   27. The best linear compression never holds. Wider parents
   chart worse (at 8 units 12-unit parents 2 of 3, 16-unit 0 of 2; at 7 units none, stage 89 A). Downstream, stage
   82's charts match their parents: effect estimates with the rbf learner within .02, discovery of image–tabular
   edges F1 .88–.94 against .88–.96 (the true own parts .98). Over all ten main-bank charts (stage 95, item 75), 8 of 9
   with a holding parent keep its estimates. The charts' bias is .077 / .066, against .067 / .057 for codes trained at
   8 units that hold and .115 / .113 for those that fail. Linear adjustment reads the charts worse (.117 / .113). On
   fresh seeds (stage 97) 7 of 10 keep their parent's estimates; the other three's bias is .021–.026 higher in T1,
   and on average the charts sit .01 above their parents (.092 / .080 against .080 / .073). Training far wider
   (stage 99, item 79) costs the estimates nothing: complete 16-, 24- and 32-unit codes sit at .083 / .069, .076 /
   .069 and .082 / .078. Their charts cost more the wider the parent (8-unit charts .105 / .086, .113 / .103 and
   .130 / .115), as their rebuild bounds at 8 units grow (.05–.08 from 16 units, .12–.37 from 24 and 32). So the
   chart serves completeness at |C| and linear readability, not the estimates, and is best taken from a parent
   slightly wider than |C|. On independent factors (stage 102, item 81) every complete code and every 7- and 8-unit
   chart still holds all seven factors read non-linearly (linearly 6 and 8 of 10 charts, as on the main bank, but
   not the same ones). Readouts fitted on the main bank lose .1–.2 R² there on the factors with causes.
7. **Label-free checks for both steps (stages 84, 85 and 87, items 68, 71 and 73).**
   - Which wide code is complete: score each run by how much of the other runs' shared content its code predicts
     (worst direction, against the other run's own other view as the ceiling). The complete code scores higher in 10
     of 10 pairs at 9–10 units (ρ1: 7) and 68 of 69 at 8; among any three runs the top score is complete in 194 of 196
     triples that contain a complete one (stage 85: 10 of 10, every code complete; stage 97 again had every code
     complete, so it adds no test). It needs a complete run among
     those compared. It is weaker where failures miss narrowly: on the sections bank 16 of 24 pairs, and the top of
     three is complete in 62 of 100 triples (a random pick 48; stage 87).
   - The chart's width: the smallest width at which the chart rebuilds the wide code within .10 (worst direction, 95%
     bound) is 7 = |C| for every complete 10-unit code (9 of 9, and 10 of 10 on fresh seeds in stage 97; 6 units:
     .135–.31), and 8 on the sections bank (9 of
     10 codes: the section takes one dimension); incomplete codes read one less (stage 84's seed 4: 6; stage 85's
     drawn-bank codes: 9 in 7 of 10). The bound gives the width but does not certify the chart at it: incomplete
     charts read .025–.026 at 7 units from 10-unit parents (holders up to .033), .042–.082 from 12- and 16-unit
     parents (stage 89 A), and .010–.029 at 8 units on the sections bank (stage 87).
8. **What two views cannot give.** They identify the shared block, not its factors: the units are mixtures at every
   width, label-free discovery on them is at the mixing baseline, and the causal graph needs anchors (measured
   factors) (items 33–36, 40, 43). The paper's causal claims run on the block plus anchors.
9. **ADNI so far.** The 24-unit recipe trained on ADNI (stage 68). Its evaluated code dipped mid-training because
   evaluation read TailCode's gauge through stored running statistics; recomputed on clean training images, the dip
   is gone (stage 73). On the synthetic bank the stored statistics change one hold verdict of 55 (stage 78). The
   method of findings 6–7 has not run on ADNI. ADNI's shared width has no plateau: the FreeSurfer anatomy needs 8–12
   units (stage 105), while TwoNN on the two views' averaged code reads about 8–11 at 16–32 units and still rises,
   to 13.75 at 48 and 14.65 at 64 (about 14 calibrated) (stages 107–109, items 84, 85, 87).
10. **Where the method stops (stages 79, 85 and 87, items 71 and 73).** It needs a complete wide code to start from.
    Without code batches no 10-unit code is complete (0 of 5; every factor weaker, brain's own part most). On the drawn
    bank, where the lesion's exact position is shared content, none is at 12–16 units (0 of 19: stage 79's nine, stage
    85's ten): burden's and sulcal's own parts stay at .23–.44, while the codes keep the lesion's position (stage 89
    C). With only the lesion's section shared (one of four), 4 of 10 10-unit codes are complete and matched width
    holds in 0 of 5, again losing burden or sulcal: a coarse position still crowds them out (stage 87).

## 5. Theory (draft: `paper/theory-matched-width-draft.tex`)

- Yao et al.'s result is two certificates. Alignment makes the code depend on content only, at any width. Maximum
  entropy at matched width makes it one-to-one, through a lemma that needs equal dimensions and an exact uniform
  density.
- With 2,000 subjects the entropy term sees uniformity only at the batch's resolution, so a curve of well-read factors
  can stand in for the weakest factor's dimension, and alignment prefers the curve: finding 2.
- The construction keeps alignment (in a slightly wide code, where curves get their own units) and replaces entropy
  by reconstruction. If the wide code is one-to-one and the chart has a left inverse on its image, the chart's code
  is one-to-one at width |C| (two-line proof). The rebuild error bounds, per direction, what the chart leaves
  undetermined, on held-out subjects.
- Not covered by the theory: that the wide code is complete (measured; checked by finding 7), and code batches and the
  linear prediction term (they only matter for the entropy step, which the construction does not use).
- Likely reviewer objections, and what answers them: one bank and few seeds (stage 85); dependence on code batches
  (stage 85, F10uni); a bespoke hold threshold (report threshold sweeps and standard metrics); no ADNI ground truth
  (anchors); a thin theorem (frame the contribution as diagnosis, a certified construction and a label-free width).
- **The theory checks** (S1 onwards), each with its rules (written before its results) and readings, are in
  `HANDOFF_checks.md`. New checks go at its end.

## 6. Stage notes (moved out of this file on 10 Dec 2026)

- Each stage's rules (written before its results) and readings are in `causal/stageN/NOTES.md`, for stages 85 to 172.
  A new stage's rules go in its own `NOTES.md` before its results, as before. Its verdict goes in section 8.
- In the file of the stage they belong to: Stage 86b (`causal/stage86/NOTES.md`); Stage 104 B
  (`causal/stage104/NOTES.md`); Stage 114 follow-up (`causal/stage114/NOTES.md`); Stage 115b
  (`causal/stage115/NOTES.md`); Stage 115b follow-up (`causal/stage115/NOTES.md`); Stage 117b
  (`causal/stage117/NOTES.md`); Not scored: stage 79 (`causal/stage79/NOTES.md`); Stage 161 follow-up
  (`causal/stage161/NOTES.md`).
- Folders made for the notes alone: `causal/stage79`, `causal/stage153`, `causal/stage163`.
- Stages before 85: section 9 of `HANDOFF_archive_20261127.md`.

## 7. Next steps (proposed)

1. Stages 85 and 87 failed at the chart (at |C|: 7 of 13 hold; at |C| + 1: 17 of 17, post hoc) and where no wide
   code is complete. For the user to decide: test charting at |C| + 1 on fresh main-bank seeds, rules first (Run:ai,
   about three hours of training), or present the chart at |C| as unreliable and |C| + 1 as the width that has held.
   Either way code batches are part of the method (E3); present them as conditioned negatives.
2. Where the lesion's position is shared, complete wide codes are rare: stage 87 had 4 of 10 holding wide codes at
   10 units, and the drawn bank 0 of 19. At 11 units (stage 92 A), 5 of 10 are complete, and the cross-seed score
   finds them. But the label-free width reads |C| − 1 there, so the chart at its width + 1 fails (2 of 5). At
   |C| + 1 it held 5 of 5 (post hoc). For the user: a width rule that holds on this bank (rules first), or present
   it as the method's limit.
3. ADNI: stage 90 is done. The label-free width follows the trained width (16 units read 9–10, 20 read 10–13, 24
   read 14–17), so rule 1 fails and ADNI has no stable |C| at these widths. For the user: a wider pass (for example
   32 units) to see whether the reading levels off, or treat ADNI's width as a chosen tolerance and check what the
   code keeps, against FreeSurfer anchors. The gauge is recomputed before any export (stage 73).
4. The paper: resolve the theory draft's `\todo` notes; threshold sweeps and standard metrics for the hold rule.
5. Housekeeping: score stage 79 (the other session's); merge the two branches and commit when the user asks.
6. Longitudinal (`LONGITUDINAL_PROPOSAL.md`, updated 8 Dec):
   - Step 0 on the synthetic bank (PC only, no training) is ready for rules. It would take the next free stage
     number once the user agrees.
   - The ADNI steps wait for the user's LONI image list and for word on how the brain masks were made.
   - Time as a view is a follow-up after 22 Jan.

## 8. Recent stages at a glance

| stage | question | verdict | item |
|---|---|---|---|
| 167 | does training twice as long (L167, arm A) or per-parcel code-neighbourhood batches (P167, arm B) give each GEO16 parcel its content as a block, do the batches add (D167) and widen the blocks (W167)? | rules written 9 Dec 10:40; submitted 11:15 (burden-s167-a/b-s166…s170); reading fixed 16:16; scored 10 Dec 02:49, read 05:31 | L167 no (0 of 5; 38–43 held), P167 no (0 of 5; 36–39), D167 no difference (median −2), W167 no widening; A and B trade lr (A 3–4 of 15, B 15) for sulcal (A 14–15, B 0–1); g09–burden held in neither |
| 166 | does contrastive training on GEO16's parcels give each parcel's content as a block (S166), tolerate the shift that costs fixed-voxel components (T166), and read ADNI's measure groups better than the parcels' components (A166)? | rules written 8 Dec 19:10; built on the PC 8 Dec 23:35 (13 tests, parity passes, GEO16 smoke 0.74 s/step, 14 GB); 5 synthetic seeds submitted 9 Dec 00:06 (burden-s166-s166…s170), scored 9 Dec 10:12 | S166 does not (0 of 5 pass, 16–21 of 57 held; g09 burden never read); T166 tolerates (blocks drop .11 vs components .29, guard passed); A166 not run (gate) |
| 164 | is the 2 mm autoencoder's NfL link (stage 159) explained by scanner cells, scan quality or flexible age (E per set, N overall), with a synthetic control first (S164)? | rules written 8 Dec about 18:40; built 19:15 (base takes Z in full); control FAILS (21:16): cell and age pass, real link found 7 of 10 and 'neither' 4 of 10; nothing submitted; options (a)–(c) of 21:25 for the user | – |
| 159 | at 2 mm, does each code carry marker information beyond FreeSurfer's whole table (P the image, H the contrastive codes, V against the autoencoders), and which crops hold it on their own (G)? | rules written 8 Dec about 14:30, amended 14:45; built 15:10; control FAILS (v1: weak planted signal); amended (a)+(b) 15:20; rerun: codes pass (9 of 10), image arm fails (top-5 by variance loses focal signal); (c') adopted 15:20; rerun: 3 of 4 checks pass, part B 'diffuse' (L own q .054); (d) adopted 15:45; control PASSES 4 of 4 (15:34); submitted 15:38, stopped ~15:48 (F kept 1 of 255 columns: QC blanks); filter fixed 15:50; resubmitted 15:43 (F 253 of 255 columns, 792 subjects); read 18:25: P none found (underpowered, MDE .05), H unresolved (C20 0 markers), V partly (AE20 NfL 3/3, .06), G absent for all | – |
| 165 | why do ADNI's crops read their own anatomy weakly: too few features, misalignment, or the labels (R165), with a synthetic misalignment control first (S165)? | rules written 8 Dec 18:40; synthetic control read 18:42: S165 fails (a 2-voxel shift costs .19; neither quantiles nor dilation win it back), so nothing is copied or submitted; revision 1 written 18:46 (moved crops M1, M2; check S165r); S165r read 19:20: passes (M1 wins back .19 of the .19 drop, M2 .18, so M2 enters the ADNI rule); segmentations copied and `burden-s165` submitted 19:24 (CPU); read 20:05 | R165 unresolved: no arm lifts (median gain: A1 −.08, M1 −.01, M2 +.03); C .44, between the lines (VENT .90 and DGM .70, where the crops read .64 and .34), so rigid misalignment is not the cause and the readout is the open candidate |
| 163 | are MT's shared directions with every crop scan nuisance, FreeSurfer anatomy or neither (M163), with a synthetic control first (S163)? | rules written 8 Dec 18:25 | – |
| 161 | without labels, how many dimensions does each pair of crops share image to image, and is it structured beyond a global direction (K161)? | read 8 Dec 18:21 (removal amended 15:23, before any result) | K161: subset-shared structure, found without labels: V–PV 9, V–DG 6, PV–DG 6 (reads VENT); CB 0 with those; MT 2 with every crop, unnamed by FreeSurfer; the global removal changes little. Synthetic (described): T–C 9, V–L 1, others 0 |
| 160 | can crop training learn which crops share which factors (learned per-crop gates, Yao et al.): the synthetic pieces (S160), then subset-shared blocks on ADNI (A160)? | synthetic read 8 Dec 18:21 | S160: it does not (the gates kept every unit in every crop; brain found 5 of 5, the subset pieces 0 of 5); A160 not run |
| 158 | with only the shared atrophy removed (k = 1 shared score), do the crops separate the measure groups on ADNI at 2 mm (A158), with a synthetic control first? | rules written 8 Dec 13:58; built, synthetic control passes (4 pieces at k = 1); submitted 14:09; read 8 Dec 18:26 | A158 (ANAT): 4 pieces (GLOBAL + DGM | VENT | MTL | ASYM): the regions separate sub-combinations of the measures; the gate fails (the read map recovers no piece at its ceilings); D1 +.026 unresolved; GEO8 2 pieces (they do not); GEO16 4 (described) |
| 157 | does a 1 mm image carry fine anatomy that 2 mm does not (R1, the gate), and at 1 mm do the codes read it better (T1, K1), does the autoencoder miss more of the contrastive content (G1), and the clinical and own-part readouts (J1, O1)? | rules written 8 Dec about 09:35; step 1 submitted 09:38 (`burden-s157-bank1mm`, CPU), read 10:38: replica holds, R1 no gain; steps 2 and 3 not proposed; the user chose them anyway, autoencoder at 20 units; step 2 submitted 13:27 (`burden-s157-ae`); step 3 needs about 62 GiB, Run:ai has 40 GB cards, so step 3 runs on CREATE's 80 GB A100s; bank copied, smoke submitted 15:15 (job 39155731); step 2 done, C holds; smoke read 18:25: stop (73.6 of 80 GiB; torch allocated 50.7); the user chose a rerun with the allocator setting (job 39159152), read 20:07: passes (57.4 of 80 GiB, 38.4 h per seed); seeds submitted 23:26 (jobs 39163180–39163190); 10 Dec: seeds 1 and 2 done (09:40, 11:19), seed 42 never ran (its three links failed 8 Dec 23:28–23:38: no visible GPU on arc-hpc-comp202), resubmitted 12:04 (jobs 39205266–39205268, comp202 excluded); step 4 amended 12:31 (seeds 1 and 2, provisional until seed 42) and submitted 12:31 (`burden-s157-step4`, `-step4d`) | – |
| 156 | on ADNI at 2 mm, do anatomical (and geometric) crops separate FreeSurfer measure groups (A156), does the read map pass its ceiling on the measures, and do the contrastive codes carry the pieces (B156), unlike the autoencoder (R156)? | read 8 Dec 14:00 | A156: ANAT 1 piece (VENT), GEO8 2 (GLOBAL, VENT): the regions do not separate the measure groups; GEO16 1 (described); gate, codes, step C, D-ADNI not run. Part D-synthetic: D1 improves (+.29), D2 adds; D3 (described): burden's slot holds its part, temporal's does not |
| 155 | do the method's 7- and 8-unit charts carry step A's four pieces (H7, H8), where their 10-unit parents carried two (stage 149's B2)? | H7 2 of 4 carried, "it does not" (brain 7, burden 5 of 10); H8 2 of 4, "it does not" (brain 4, burden 1); the 7-unit charts' crop ranks equal step A's, and the curve ceiling (d) reproduces M10's brain miss: the spare directions explain brain, not burden; the region line waits until after 22 Jan | – |
| 154 | does stage 141's gap survive when each autoencoder sees both scans (P2 synthetic, V), and what is the autoencoders' own left-over: named (D, N), specific to its scan (X)? | rules written 7 Dec about 22:45; built 22:57 (19 tests pass); `run_a0.sh` (PID 3437769) waits for S16's grid, then A0 (about 30 minutes); submitted 8 Dec 00:27, read 08:15 | P2 sees it; V partly (64³ .062, 16³ .005); D concentrated; N geometry (nuisance); X scan-specific |
| 153 | does a map built from which code directions each crop's image depends on (given the whole code) pass its ceiling (E1), and do the trained codes then carry step A's pieces (E2; E2p on stage 151's parcels)? | rules written 7 Dec about 20:30; not built | – |
| 152 | does a read map conditioned on the crops outside each signature pass its ceiling (D1), and do the trained codes then carry step A's pieces (D2; D2p on stage 151's parcels)? | rules written 7 Dec about 18:20; read about 19:00: D1 fails, 3 of 5 in (a) and (b) against stage 149's 4 (ventricle fixed, coverage .81–.83; brain empty, thickness + lr + sulcal short): "beyond the crops outside" also counts factors a crop shows more clearly, so the narrower pieces fill the code and peeling empties brain; no code read, part B not run | – |
| 151 | do crops placed without the factors (16 geometric parcels) separate pieces (A151), and does a trained code carry them (B151)? | rules written 7 Dec about 17:55; read about 18:50: A151 5 pieces, "as many as the hand-drawn crops" (32 parcels: all 7 factors apart); the gate fails (2 of 5 in (a), 0 in (b)): no direction common to all 16 parcels for brain + lr; no code read | – |
| 150 | what dimensionality does TwoNN estimate from 2 mm ADNI codes at matched widths? | 18 jobs submitted 7 Dec at 16–17 UTC; 3 mm references reused through 512; 1024 is 2 mm only; scores pending | – |
| 64 | 8, 9, 10 units at five seeds | about half hold at 8 and 9 units | 51 |
| 65 | compressed 10-unit start; 10,000 more steps | no more holds | 52 |
| 66, 67 | label-free signals to choose runs (top-1; measured anchors) | top-1 passes narrowly; anchors choose well | 53, 55 |
| 68, 73 | the recipe on ADNI; why its evaluated code dipped | the gauge's stored statistics | archive §10 |
| 60, 70, 71, 71a | harmonic penalty; temperature; projector head | none helps; two hurt | 54, 56, 58 |
| 72 | a suggested local loss | would not target the lost factor | 57 |
| 74 | width sweep, fixed bank | spare units are curves; the loss's elbow overshoots | 63, 64 |
| 75, 76 | ρ1 as a detector; merging runs | ρ1 works at 8 units, not at 9–10; merging fails | 59–61 |
| 77 | a sufficiency term | 0 of 10, worse | 67 |
| 78 | stored versus recomputed gauge on synthetic codes | one verdict of 55 moves | archive §9 |
| 80 | a fresh head on a frozen failing backbone | 0 of 3 | 65 |
| 81 | 40,000 more steps on two failures | one repaired, slowly | 70 |
| 82 | identify wide, chart narrow | works (8 of 8; 7 units 4 of 4) | 66 |
| 83 | a 16-output projector | 2 of 10 | 69 |
| 84 | label-free completeness; chart width | both work | 68 |
| 85 | the method on fresh seeds, a second bank, without code batches | E1 fails (7-unit chart 3 of 5; 8 units 5 of 5), E2 fails (no complete wide code), needs code batches | 71 |
| 86 | 120,000 steps on two failures | unresolved: one stays repaired; the other creeps to .10 | 72 |
| 86b | seed 4 to 180,000 steps | still creeping: last .09 / .10 → .19 / .16, never holds; about .005–.01 per 10,000 steps since 130,000 | 74 |
| 87 | the lesion in one of four sections: the method and matched width | S1 fails (0 of 120: 4 of 10 wide codes complete; every 8-unit chart fails, every 9-unit one holds), S2: the position crowds (0 of 5) | 73 |
| 88 | do alignment and entropy tell a complete 8-unit code from an incomplete one? | entropy is blind to the lost direction; alignment sits at its floor; the loss prefers complete codes weakly (47 of 59 pairs) | – |
| 89 | label-free width checks | A unresolved (7 in 4 of 5), B mixed, C only TwoNN with its own offset passes, D fails on both banks (post hoc: jump at 8 on the fixed bank) | – |
| 90 | the label-free width on ADNI | A works (7 in 12 of 12 at ADNI's size); B and B′: k0 17 (seeds 14, 17), all 24 directions shared on unseen subjects, no sharp width; C: the pick reads 13 (seeds 13, 13, 10), rule 2 works (a step at 13); C2 at 16 units reads 10 (seeds 10, 10, 9): rule 1 fails, the width follows the trained width | – |
| 91 | where is the quarter bank's section lost (code, head, pooling)? | mostly a probe effect: code .94 nonlinear (.87 linear), backbone .98; not the pooling; burden lost after it | – |
| 92 | the quarter bank at 11 units (|C| + 3); the backbone's shared part charted | A1 fails (5 of 10 complete, every holder; the cross-seed pick is complete, 25/25 pairs), A2 fails (2 of 5: the width reads 7, one under |C|; 9-unit charts 5 of 5, post hoc); B fails (0 of 10 backbone charts hold) | – |
| 93 | does a higher learning rate speed seed 4's repair (1e-4, 3e-4, 1e-3 from 180,000 steps)? | unresolved by the letter: no arm holds; 3e-4 is .020 / .030 above the control (not faster, no cost); 1e-3 drops the last value to .08 / .11 and costs brain .06; the route is dropped | 77 |
| 116 | are the harder banks' codes complete when read non-linearly (stage 96's kernel readout, existing codes)? | references 15 of 15; quarter 10u 8 of 10 (linear 4) and 11u 7 of 10 (linear 5); drawn 0 of 19 at 12–16u; no code batches 0 of 5; quarter 8u 0 of 5; main 8u recipe 6 of 10, AnInfoNCE and Euclidean E 7 of 10, plain batches 0 of 20. The quarter bank's linear failures were mostly non-linear encoding; the drawn bank's and matched width's are real | – |
| S14 | do 115b's kernel and linear block tests disagree on NfL from power or from a spurious link? | spurious only: the kernel test finds real links as often as the linear one; with non-linear age effects and no link, the linear test links in 30% of draws and the kernel test in none; ADNI's NfL link is not claimed | – |
| 115b | the same graph with the image as one block node (kernel and linear block tests, 50 subsamples of 80%) | kernel (primary): B2 fails (Δ −0.06 to +0.22): the image links age, sex and MMSE for codes and twins alike, never NfL; linear: unresolved (Δ +0.58 to +1.32), stage 115's NfL and GFAP pattern | – |
| 117 | does the code's GFAP link survive age entered non-linearly, and does p-tau217 relate to the image at all? | replica = 115b; A1: GFAP partly (keeps .28), NfL survives (.83); B1: p-tau217 relates to the code beyond age and sex (4 of 4, kernel p ≤ 1e-3), to the twin only through age (0 of 4); held out, the linear test still sees p-tau217 and NfL (3 of 4), the kernel test nothing | – |
| 117b | complete graphs with age as a spline; PC and FCI consensus over picks, views and tests | replica = 115b on every edge; FCI's adjacencies within PC's (32 of 32). Consensus image node: code age, sex, MMSE (majority), no plasma marker; twin sex and MMSE, age unstable. FCI reads MMSE–image as a hidden common cause (↔ in most subsamples), education o→ MMSE; marker arrows stay directed (knowledge plus FCI's propagation) and flip in held-out subjects | – |
| 121 | where the linear and kernel tests disagree (image–NfL, 64-unit image–MMSE), do the linear links survive with every conditioning node entered flexibly? | yes: synthetic check works (planted artefact .70 → .00, real link .95 → .95); ADNI NfL–image shares unchanged at all four widths (F1 survives), 64-unit MMSE–image 5 → 5 of 6 (F2 survives): the kernel test misses them. APOE4–p-tau217 becomes kernel-only | – |
| 124 | does stage 120's 64³ autoencoder look like the contrastive codes in stages 117–121's analyses, and what separates p-tau217 from the image? | P: the autoencoder carries p-tau217 too (p 6.7e-4 / 4.5e-5 beyond age and sex; NfL too); F survives (.82 → .81); S jointly (NfL alone .61, MMSE alone .61, both .94 of 18 keys). The marker results are not specific to contrastive training | – |
| 126 | with 32 shared directions instead of 14, do the 64- and 256-unit codes carry marker information or image links the 14-unit autoencoder does not? | No. M: nothing new at either width (p-tau217 6/6 as before; Aβ42/40 0 and 1 of 6; the kernel test loses NfL, 2 and 0 of 6, while the linear test keeps it 6/6). D: no marker adjacent to the image under both tests; NfL–image shares fall (.50 → .14, .22 → .08), MMSE–image rise | – |
| 129 | charted with the method's chart (after the 32-component reduction) at 14 and 17 units, do the 64- and 256-unit codes show marker information or image links the autoencoder does not? | No. M not shown (Aβ42/40 at most 3 of 6); K: the kernel test's NfL restored at 64 units (5, 6 of 6), partly at 256 (4 of 6), so stage 126's loss was power; D none. Charts lossy (worst rebuild .37–.74) | – |
| 127 | does ADNI's calibrated width stop growing between 256 and 512 units? | Rule Y levels off: T_512 17.01 against T_256 16.78 (+0.24; by seed +0.09, +0.49, +0.65); raw median 18.53 against 18.07. The gain per doubling falls from 1.1 to 0.2: a plateau at about 17 | – |
| 132 | do the wide ADNI codes (64, 256, 512 units) remove simulated anatomical confounding as well as the narrow ones? | W: the same at every width (32 directions .38 / .36 / .33 against .37; 14 directions about .06 less); T: training matters (twins .14, .19). Replica exact (396 of 396) | – |
| 133 | why does the synthetic autoencoder's causal disadvantage not transfer to ADNI? | Z: z-scoring removes the synthetic gain, not bias or noise. V: ADNI's autoencoder is as view-specific as the synthetic one (.64 against .70). P: the benchmark sees a missing factor (−.11). The objectives differ on shared low-variance factors; ADNI's weak factors are missed by both | – |
| 149 | read the other way (each crop reading the code), does a region map find step A's pieces, first from the true factors (gate), then in trained codes (B2) and crop codes (C3)? | rules written 7 Dec about 14:20; gate passes 14:35 (4 of 5, ventricle missed); B2 read 15:10: 2 of 4 carried, "it does not" (thickness + lr + sulcal 10, temporal 9, burden 7, brain 1 of 10 M10); C3 read about 18:05: 2 of 4 carried, "it does not" (thickness + lr + sulcal and temporal 5 of 5 crop codes, brain and burden 0) | – |
| 145 | which groups of factors can region crops separate (A), does a trained whole-view code already carry them (B), and does crop training give each crop's sub-combination as a block (C1) and the pieces (C2)? | rules written 7 Dec about 11:10; A read about 11:16: 5 pieces, rule A works; B read as written about 13:15: 0 of 5, from the rule's 1% component cut; revision 1 (every component, the user's OK) read about 14:00: still 0 of 5, and the map fails its ceiling (the true factors as the code: 0 of 5), so B says nothing about the codes; C submitted 13:03 as burden-s145-crops; C1 read about 17:45: 0 of 5 runs, "it does not" (V and L blocks barely train); C2 read about 18:05: 0 of 5 both ways (the failed map) | – |
| 148 | does stage 147's association survive a strong base (S), and is it specific to the contrastive objective, against the swapped autoencoder arm with seed partners (W)? Two new 64³ autoencoder seeds | rules written 7 Dec about 13:35 (W amended 13:38); ready about 13:39 (5 tests pass); submitted 13:42 as `burden-s148`; amended 17:45 (Cox under acquisition); read 8 Dec 00:25 | S survives (12 of 19; 11 of 18 without conversion); W partly (C1 16, A1 13); leak .42 / .20 / .05 (C147 / C1 / A1): an upper bound; markers lost in C147 |
| 147 | tested directly (the content's own directions, linear partial R², permutations, FDR) and with power measured by spike-in, does the contrastive-only content carry any clinical label (L, Z)? Cox and weighted slopes for prognosis | rules written 7 Dec about 13:13; submitted 13:18; read about 13:26 | Z: carries label information (19 of 29 at q < .05: cognition, diagnosis, CSF tau/p-tau/Aβ42, tau PET, conversion; partial R² .01–.06); caveat: the base is 10 linear components, and stage 146's flexible base found nothing. A strong-base check is needed. Replicas exact |
| 146 | does the contrastive-only content add prognosis, tau PET and CSF, finer cognition or person traits to both autoencoders (rule A per family, 98.75% intervals)? | rules written 7 Dec about 12:49; submitted 12:56; read about 13:03 | A: no family adds (all partly; means −.097, −.060, −.015, −.031); the autoencoders add +.117 on "not White". Replica exact |
| 144 | at 2 mm, does the autoencoder miss more of the contrastive content (G2), fall behind on own parts (O2), or miss clinical information (J2)? A 2 mm autoencoder first; the FLAIR protocols counted | rules written 7 Dec about 10:24; submitted 10:38; read about 11:01 | G2 the gap shrinks (+.140 → +.069; the ceiling falls, the autoencoder holds as much; C4's share .16 at both); O2 no difference; J2 partly (points near 0); all FLAIR 3D; gate: no 1 mm. Replicas exact |
| 143 | what is stage 141's contrastive-only content: concentrated (D)? named by anatomy, clinical, acquisition, scan statistics or geometry (N)? where in the image? | rules written 7 Dec about 10:08 (amended 10:09); submitted 10:23; read about 10:29 | D partly (top three .39/.42); N unnamed (anatomy reads the first direction at .18/.14; acquisition, scan statistics and geometry ≤ .03 beyond anatomy); maps in deep white matter (T1) and midline (FLAIR). Replica exact |
| 142 | does the chart predict what the autoencoder's prediction of a clinical target (MMSE, plasma, diagnosis, age) leaves, and the reverse (J)? Synthetic control Q first | rules written 7 Dec about 09:00; part A read about 09:25: Q sees it (the contrastive code adds +.25 on burden at 10 and 16 units; the autoencoder adds at most +.01 anywhere); part B read about 10:02 | J partly: the chart adds +.008 and −.001 on average (intervals past ±.02); hints on diagnosis and MMSE (+.04 to the 64³) |
| 141 | does the contrastive code hold content the autoencoder's code cannot predict, against another seed's yardstick (M)? Synthetic control P first | rules written 7 Dec about 09:00; part A read about 09:21: P sees it (gap +.066 at 10 units, +.150 at 16; own parts close 73–77%); part B read about 10:02 | M misses some: G +.140 [+.125, +.154] (64³) and +.103 [+.092, +.114] (16³); what the content is remains open |
| 140 | does 2 mm training make wmh's own part readable from T1, i.e. shared (W), and do the 2 mm codes read the table's own parts better (R)? A gate for a 2 mm autoencoder | rules written 7 Dec about 08:30; submitted 08:55; read about 09:05 | W unresolved (wmh's own part from T1 .048, Δ +.050 [−.009, +.107]); R unresolved (D2 +.024 [+.011, +.037], seeds apart); gate: neither a 2 mm autoencoder nor 1 mm. Replicas exact |
| 139 | do ADNI's codes read the own parts of FreeSurfer's measures (the residual on the table's top 5 components), and does the autoencoder fall behind there (O)? | rules written 7 Dec about 00:52; submitted 07:46; read about 08:00 | O partly, on the autoencoders' side: +.022 (64³) and +.030 (16³) over the 14-unit chart on 38 own parts, inside the contrastive codes' spread; FLAIR's wmh own part (image .29) is missed by the chart and the 64³ alike. Replicas exact |
| 138 | across FreeSurfer's whole table, does each ADNI code read anatomy equally from either scan (S), and does the autoencoder fall behind on small structures (G)? | rules written 6 Dec about 20:20; ready about 20:26 (6 tests pass); UCSFFSX7 copied to the cluster and `burden-s138` submitted 6 Dec about 23:34, with the user's OK; read 23:45 | replica exact; 254 measures, 192 readable. **S unreadable** (the scans differ too little across structures; slopes described: contrastive −.03 to +.07, autoencoders +.21 / +.36). **G partly, with no small-structure deficit** (−.004). Family medians: autoencoders within .02 of the chart. Transfer: contrastive .90–1.07 with no adaptation; autoencoders need a map (.78–.93) |
| 137 | do region-crop views (S13's design) make an image code complete at \|C\|? Step A: does each crop show only its factors? | Gate fails twice, so the stage stops before training. C and T (kept outside .32) are fine. L leaks brain .53 because the lesion's "fixed" position follows the white matter; V leaks brain .16 at its outer shell. Closed 6 Dec as a limit, at the user's OK; no new bank | – |
| 136 | does a 16-unit autoencoder close stage 123's gap (seeds 76–80, against stage 99's c16)? | submitted 5 Dec 17:54. Preempted at 19:30 by Run:ai's bin packing, with runs at steps 10,000–14,000. The restart stopped on the first attempt's run folders, so no run finished and nothing was scored. The restart-safe rerun `burden-s136-ae16-r1` was submitted 6 Dec about 23:33 and read 7 Dec 01:50 | **W: width does not close it** (+.090 / +.111 against C16); **K: still loses three** (median 3; C16 0). The objective, not the width. Burden's own part is never read (−.08 / −.03); AE16 is complete in 0 of 5; style .86 |
| 135 | how much of stage 123's synthetic adjustment gap comes from lesion burden (true factors or noise added to each code; per-factor readout; spectra)? | B partly: burden closes .55–.59 of the gap (own part .32–.42); the six other factors close all of it. Every autoencoder code has three weak own parts (burden, thickness, and sulcal in T1 or ventricle in FLAIR). Style costs nothing once the factors are given. Collapse diagnostics cannot see failures. Replicas exact. The one-factor reading of 133–134 is withdrawn | – |
| 134 | does the autoencoder keep ADNI's large anatomy as the contrastive codes do, and lose the weak factors? | L partly (icv, ventricle within .03; brain −.07 in T1); W unresolved (wmh +.02 / −.09; 16³ autoencoder better). The autoencoder holds the same anatomy as the codes; no ADNI factor is dropped by one objective and kept by the other. Replica exact | – |
| 119 | does making MMSE a sink (no outgoing edges) change the consensus graphs (charts, 16 + 20 top 14, 64, 256)? | No adjacency changes in any of 320 graphs (PC or FCI); MMSE–image becomes image → MMSE in every consensus, FCI's education o-> MMSE becomes education → MMSE, and at 64 units FCI's one-test NfL–image turns to image → NfL. 318 of 320 earlier graphs reproduce (2 untrained-twin FCI kernel graphs at 64 units differ at APOE4–p-tau217) | – |
| 118 | do the wide ADNI codes (64 and 256 units, three seeds, top 14 shared directions) carry the narrow codes' plasma-marker information, and is the consensus graph the same? | W1 keeps at both: p-tau217 and NfL beyond age and sex in 6/6 and 6/6 (64 units), 6/6 and 5/6 (256); twins at most 1/6. The narrow codes through the same construction 2/4, their charts 4/4. W2: the same at 256 (age, sex, MMSE); loses MMSE at 64 (kernel test only). No plasma marker is adjacent to the image at any width; wider twins link MMSE more often | – |
| S15 | is the kernel test calibrated as stages 115b–117b run it (KCI, median widths, gamma null)? | calibrated: under the null it rejects 1.3–2.0% at α .01 (4.7–6.3% at .05) at 570, 456 and 163 rows, marginal and given age and sex; its p-values match 1,000 permutations (98% same decision) and causal-learn's slow spectral null (100%) | – |
| 114 | does ADNI's calibrated width stop growing between 128 and 256 units? | rule X levels off (16.78 against 15.65, +1.13); per doubling 3.10, 1.41, 1.13; all three seeds rise about 2.5 from 64 to 256, so slow growth, not a stop | – |
| 168 | what limits stage 166's parcel blocks: training time, where content sits, the bar, or the views' shared signal? | training unfinished (loss falling faster late; sulcal, ventricle, burden still rising; lr, brain flat); 0 of 57 entries missing from the code (block 19, elsewhere 38); 8-component bar: 28–32 held; lr spread over blocks (.97 together, .36 alone), whole-code batches hold it constant (E6 partly); blocks 97% factor content, ~3.5 of 8 dims; g09 fewest shared directions (34) | – |
| 131 | does training the recipe at 2 mm (`bank_n4_96`, 20 units, seeds 42, 1, 2) read FreeSurfer's fine anatomy better than at 3 mm? | T unresolved (thickness +.015 / +.010; hippocampus −.012 / −.054, FLAIR apart below; nothing gains), K keeps (every Δ > −.05); replica of 105 exact; described: WMH +.06 / +.08 (apart above) | – |
| 130 | does a 2 mm ADNI image carry FreeSurfer anatomy that the 3 mm image does not (whole-image linear readout; the gate for training at 2 mm)? | no gain: thickness .15 → .16 / .19 → .19, hippocampus .45 → .45 / .46 → .46, every difference under .02; step 2 not proposed; bank_n4_96 built (same 1,121 / 275 / 156 subjects) | – |
| 123 | on the synthetic main bank, is a reconstruction code (the recipe's encoder, one decoder per view) as complete, as free of style and as good an adjustment set as the contrastive code at 8 and 10 units? | I: contrastive identifies more (complete 0 vs 6 at 8 units, 0 vs 10 at 10); S: reconstruction keeps style (median excess .84 vs .01–.02); E: contrastive the better adjustment set (bias .19–.21 vs .07–.09); discovery F1 .59–.62 vs .92–.95 | – |
| 128 | when treatment also depends on the T1 protocol (an instrument), does adjusting for the 64³ autoencoder cost more than adjusting for the chart? | design failure: the calibration fails (W+P's bias 0.95 × W's, needs ≥ 1.10), so rule P is unreadable; described Δ +.16 / +.07, in the predicted direction but within the noise (the twin swings −.12 → 1.05) | – |
| 125 | on ADNI, does a reconstruction code carry more acquisition nuisance than the method's chart (stage 106's scanner audit; each scan's own statistics)? | exact replica of 106 (24 accuracies); N unresolved (T1 protocol +.19 / +.17, ADNI4 +.10 / +.06, site +.06 / +.02); S unresolved (+.07 / +.11); described: autoencoder reads protocol family .22 / .20 and phase .20 / .16, chart .03 / .03 and .09 / .09; scan statistics carry anatomy (the chart reads FLAIR spread .65) | – |
| 122 | on ADNI, is the method's 14-unit chart a better adjustment set than a 14-unit reconstruction code (stage 112b's confounding benchmark, both autoencoders added)? | exact replica of 112b (396 shares, difference 0.0000); A unresolved (G held-out: chart .25 / .49, 64³ autoencoder .47 / .44, d −.22 / +.05); B fails (2 of 10); all subjects: every trained code removes G .33–.37, PCA as much or more; the benchmark does not separate the objectives | – |
| 120 | does a full-resolution (64³) 14-unit autoencoder, trained until its validation loss stops falling, link the biomarkers in stage 115b's graph as the method's chart does? | C holds (best epochs 33 and 32); M unresolved (MMSE, kernel: d = −.36 / .82, split by view; in FLAIR the chart's untrained control matches it); L stands (NfL, linear: .64 / 1.00 against the chart's .18 / .02); R² .69 / .62 at 64³, .76 / .71 averaged to 16³, below the 16³ baseline's .86 / .82 | – |
| 115 | in a PC graph with age, sex, education, APOE4, plasma p-tau217, Aβ42/40, NfL, GFAP and MMSE, do the method's ADNI charts (11, 14 units) link to them where their untrained twins (same width) do not? plain and with background knowledge | B1 unresolved in both (Δ +0.60, +0.17, +1.08, +0.69; 570 subjects): charts link NfL (.50–.74 vs .10–.32) and GFAP (.15–.48 vs .06–.14) far more often, MMSE slightly more; neither links p-tau217 or Aβ42/40 directly; background knowledge only fixes the direction at age and sex | – |
| 113 | does ADNI's shared width level off at 96 or 128 units (three seeds each, with a TwoNN calibration at those widths)? | rule V levels off, at the edge: calibrated widths 14.24 / 15.11 / 15.65 at 64 / 96 / 128 units (+1.41 against the limit of 1.5); by seed (post hoc) +0.54, +1.60, +1.81; raw medians 15.82 and 16.63; growth slows from about 3 to 0.5–1 per 32 units (expectation, leaning levels off, held) | – |
| 112 | does adjusting for ADNI's codes remove simulated anatomical confounding (plan item E8d; no training)? | 112b (after a design failure): E1 works (codes remove .38–.63 of general confounding, twins −.12 to .11); E2 unresolved (11 of 20; ventricles .77–1.05, little for brain, hippocampus and thickness); E3 fails by the letter on 226 held-out subjects (worst −.36; within .05 on all 826); the image's 64 PCA components do as well | – |
| 111 | does check S10's Euclidean loss (no sphere, τ .2) hold at 8 units, with the recipe (E) and with plain batches (EP)? | rule L, the loss does not help, in both arms: E 3 of 10 (the recipe 5 of 10 at the same seeds; gains s14, loses s6, s10, s13; read non-linearly 7 against 6); EP 0 of 10 (plain InfoNCE 0 of 10); expectation (E 6–8, EP 2–5) wrong | – |
| 110 | does plain InfoNCE, the theorem's own objective, hold at the matched width (8 units, seeds 6–15, against stage 76 B's recipe)? | rule P, the recipe is stronger: plain InfoNCE holds in 0 of 10 and is complete non-linearly in 0 of 10; the recipe 5 of 10 and 6 of 10 at the same seeds (expectation 0–2 of 10, right) | 88 |
| 109 | does ADNI's TwoNN level off in wider codes (48 and 64 units, stage 90's recipe, three seeds each)? | rule W keeps growing: medians 13.75 at 48 and 14.65 at 64 against 11.08 at 32; calibrated (post hoc) about 14 against 11; subsets do not fall; no levelling off by 64 units (expectation, unresolved, wrong) | 87 |
| 108 | can TwoNN see a width of 12 to 16 at ADNI's sample size? (synthetic codes, no ADNI data; on the PC) | R1 unresolved, close to sees (a true rise from 12 to 16 moves TwoNN by 2.1–4.8 in the 14 bank-like conditions; none under 1.5); R2 unresolved (the code's width alone, 32 → 64 units, adds −0.01 to +1.10 at D = 12 and +1.10 to +2.23 at D = 16); ADNI's medians correspond to true widths 7.6 / 9.7 / 9.5 / 10.8 (32 units: 9.6–13.2); sample size barely matters; only folded content rises on subsets, soft edges fall. Wider ADNI codes: the user's call. | 85 |
| 107 | a width estimate that does not follow the code's width (banks first) | R1: TwoNN trusted (medians 6.6–7.4 on the main bank at 8–32 units, |C| = 7); E1 bottleneck fails (8–20, follows the width); E2 local PCA fails (8–10); Levina–Bickel unresolved (5.5–6.3). R2: TwoNN tracks (9.2 on the drawn bank, |C| = 10). P0 ambiguous. R3 (ADNI) unresolved: TwoNN 8.3 / 10.0 / 9.8 / 11.1 at 16 / 20 / 24 / 32 units, not noise-inflated, near the anchor width; about 10 (stage 108: true widths 7.6–10.8) at these widths; for wider codes see stages 109, 113, 114 and 127. | 84 |
| 106 | how wide is ADNI's shared content, and how much of it is the scanner? (agreement curve with intervals; main-bank control; scanner audit) | A0 fails (on the main bank, |C| = 7, d.8 follows the trained width: 13–16 at 16 units, 16–20 at 32); A1 continuum; A2 fails (removing site, protocol and phase moves d.8 by 1, 0, 0; scanner share ≤ .08 per direction); B1 unresolved (site .04–.08, chance .02; protocol era .58–.63). The count gives no width, and the shared content is not the scanner. | 82 |
| 105 | do ADNI's codes hold FreeSurfer anatomy, and does the method's chart keep it? (no training; run on the PC) | H1 works (5–6 of 6 adjusted anchors ≥ .10 above the untrained twin in every pick and view; asymmetry's passes are an artefact of negative R²); H2 unresolved (27 of 28 drops ≤ .05; thickness in T1 .055, from the 20-unit pick's chart at 14); anchors need 8–9 / 9–12 / 12–15 units at 16 / 20 / 32 (readings 9–10 / 10–13 / 19–23); 64 image PCA scores read as much; site .03–.09 (chance .024) | 83 |
| 103 | does seed 4 repair if trained much longer (200,000 → 400,000 steps at the recipe's rate)? | plateau, does not repair: last .20 / .22 → .22 / .22 (+.0013 / +.0004 per 10,000), fails at 250k–400k; the creep stopped (expectation, still creeping, wrong) | 86 |
| 102 | on independent factors (`bank_nofield_fixedpos`), do codes and charts fitted on the main bank still hold the factors, and do frozen readouts transfer? | K1 works (8 of 8 holders), K2 works (10 of 10 10-unit codes), K3 works (10 of 10 7-unit charts read non-linearly); K4 fails (median worst drop .22: caused factors lose .1–.2, root factors nothing). Completeness carries over; frozen readouts do not | 81 |
| 101 | does a worst-direction prediction gap (Codex's proposed term) point at what failing 8-unit codes lose? | neither fixed reference qualifies: both fail G1 (they do not hold the weak own parts); image summaries G2 .75, G3 1 of 7; untrained network G2 .39. The control (a complete 10-unit code) works: AUC 1.00, 6 of 7 point. The gap exists only against a complete wide code | 80 |
| 99 | too wide: do the causal estimates get worse at 16–32 units, and does charting down to 7–8 bring them back? | V1 fails (24 and 32 units .079 / .074 against 10 units .080 / .073: too wide costs nothing); V2 fails (their 8-unit charts .121 / .109, worse); V3 unresolved (+.029 / +.029). Charts cost more the wider the parent; all 15 codes complete | 79 |
| 98 | the hold rule at thresholds .20–.60, both readouts (described; values already seen) | every conclusion stands from .35 to .45; below .35 the kernel readout stops discriminating, above .45 complete codes start to fail | – |
| 97 | the method end to end on fresh seeds 66–75 (10 units; pick; width; charts at 7 and 8 read both ways; causal answers) | F1 works (10 of 10 complete), F2 works (not a test: every code complete), F3 works (7 in 10 of 10), F4 works (10 of 10 charts at \|C\| complete read non-linearly); F5 unresolved (8 of 10 charts at \|C\| + 1 linearly readable), F6 unresolved (78% of triples), F7 unresolved (7 of 10 keep the causal estimates; the rest .021–.026 over) | 78 |
| 96 | charts at exactly |C| read non-linearly; discovery with a non-linear decoder | A1 works (18 of 18 charts at \|C\| complete read non-linearly; 8 of 18 linearly), A2 works (1 of 7 trained failures, the near miss s15), A3 works (0 of 4 6-unit charts); B1 works (with a non-linear decoder the charts match the 8-unit holders on discovery within .004) | 76 |
| 95 | what matched width costs the causal estimates; do 10 → 8 charts keep them? | R1 works (8 of 9 charts keep their parent's estimates); R2 supported (failures: bias .115 against .067, F1 −.09 to −.11); R3 unresolved by .0002 (charts .077: 79–83% of the gap closed; the rest is the 10-unit parents') | 75 |

## 9. Tried and dropped (do not retry without a new reason)

- For burden's precision on the drawn bank (items 1–32): more negatives (`--queue`), a running gauge, a Barlow Twins
  term on the code, group dropout, hard-negative weighting, the patch loss under jitter, wider heads, remainder units,
  critic weights, tail or pooled-vector prediction targets, a sharper 32-component residual for narrow codes.
- Lesion-specific tools (a lesion-blind third view, lesion filters): rejected by the user, who wants generic levers.
- More subjects: not available on ADNI.
- Two views as proxies for each other (proximal two-stage least squares, item 37); own parts by variance
  heterogeneity across age or sex (item 38); the theory's bridge (stage 46b, item 38): none removes the gap.
- At 8 units: every lever in finding 3.
- A higher learning rate for a slowly repairing matched-width failure (stage 93, item 77): three times the rate adds
  .02–.03 over 20,000 steps, within the checkpoint scatter; ten times damages the code.
- Codex's worst-direction prediction term against fixed references (image summaries, an untrained network; stage
  101): the references do not hold the weak own parts, and the gap neither marks failing codes nor points at the
  lost direction. It works only against a complete wide code, which is the method itself.
