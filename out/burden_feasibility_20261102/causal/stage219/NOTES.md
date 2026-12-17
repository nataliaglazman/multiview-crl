### Stage 219: does the reconstruction code R keep the contrastive code's content, and is its extra seed agreement in what T1 and FLAIR share or in what is specific to each scan? (no training; rules written 15 Dec, before this stage's code exists or any of its results; the user said "letr's do 1 and 2" to the two follow-ups of stage 206, multiview-crl-b9)

- **Why.**
  - Stage 206: R (stage 131's 2 mm 20-unit recipe plus a term in which each view's code rebuilds its own scan) reads
    "a remedy": its seeds agree more (a .775 against C's .724), anatomy is level and it memorises less.
  - Two described numbers suggest part of the gain is the code turning into an autoencoder's. R's T1 and FLAIR codes
    match each other less than C's (new subjects .70–.72 against .81–.82), and stage 175's 64-unit autoencoders
    predict R better than C (a .81 against .74).
  - Two readings fit:
    - **G:** reconstruction makes the seeds settle on the same shared content;
    - **S:** each view's code also carries what is specific to its scan (the largest variation in each image), which
      every seed learns the same way. That raises agreement, but it is not the shared content the theory identifies.
  - Stage 206's rules named, as described, how much of R the 20-unit autoencoders predict and how much of C R
    predicts. Its scorer did not compute them.
  - **Known before these rules:** stages 184, 188, 192, 205 and 206's results (stage 205's `rules.txt`, read 15 Dec
    13:30).
- **Codes** (on the cluster, unchanged):
  - **C:** stage 131's codes, seeds 42, 1, 2.
  - **R:** stage 206's codes, seeds 42, 1, 2.
  - **AE:** stage 157's 20-unit 2 mm autoencoders (`ae96_u20`), seeds 42, 1, 2: the width-matched autoencoder of
    stages 157, 181 and 192.
- **Measure.** Stage 184's a through stage 205's copy of `seed_stability.py` (daf32adad324), settings unchanged:
  - the K′ kernel readout, cross-fitted over five folds;
  - every whitened direction of the target counted once;
  - views read separately and averaged;
  - 1,000 subject resamples for the intervals.
- **Two pairings.**
  - **Same view (all 1,552 subjects):** code i's T1 code predicts code j's T1 code, and FLAIR predicts FLAIR.
  - **Across views (the 431 new subjects only):** code i's T1 code predicts code j's FLAIR code, and i's FLAIR
    predicts j's T1, averaged. New subjects only, because memorised parts match across views for training subjects
    only (stage 188) and would count as shared there.
    - With j another seed of the same arm this is **s**: the share of j's code that is both shared between the
      scans and reproduced by another seed.
    - Same-view a on the new subjects (**a_new**) is computed alongside. a_new − s is the share reproduced by another
      seed but specific to one scan.
- **Gates.**
  - **R (replication):** C's and R's median same-view a over all subjects equal stage 205's (C .723885, R .774543)
    within .002.
  - **T:** all nine codes load, with the same subjects in the same order.
  - If either fails, nothing is read.
- **Rule K (does R keep C's content?).**
  - D_K = the median a of R seed → C seed (nine pairs) minus the median a of C seed → another C seed (six pairs);
    all subjects, same view; the interval from the shared resamples; margin .03 (stage 184's null).
  - **Keeps:** D_K > −.03 (R predicts each C seed at least about as well as another C seed does).
  - **Loses part:** D_K ≤ −.03, with the interval below 0.
  - **Unresolved** otherwise.
  - **Naming it the contrastive-only content needs G:** G = the median a of C → another C minus the median a of AE →
    C, at least .03 with its interval above 0 (stage 192 found this gap at 2 mm). If G holds, "keeps" means R keeps
    what the 20-unit autoencoder misses. If not, rule K says only whether R holds C's content.
- **Rule H (where R's extra agreement lies).**
  - On the new subjects: Δ_s = the median s of R minus C's (six ordered pairs each); Δ_new = the median a_new of R
    minus C's. Intervals from shared resamples of the new subjects.
  - **Margin m_H** = the larger of .03 and the 95th percentile of |Δ_s| between two arms drawn alike in this stage's
    simulation (below), set before any ADNI result.
  - **In the shared content:** Δ_s ≥ m_H, with the interval above 0.
  - **Specific to each scan:** Δ_new ≥ m_H with its interval above 0, and Δ_s < m_H.
  - **Shared content displaced:** Δ_s ≤ −m_H with the interval below 0, whatever Δ_new reads.
  - **Unresolved** otherwise. This includes Δ_new < m_H, where R's gain does not show on new subjects.
- **Simulation (PC, before the ADNI job; no ADNI data).**
  - Three seeds, two views, 431 subjects, 20 units. Each seed's view is a random rotation of scaled sources, plus
    stage 184's curved terms and noise (its contrastive level: curve .3, noise .3).
  - Sources:
    - content, shared by every seed and both views;
    - scan-specific sources, shared by every seed but not between the views;
    - each seed's own sources, independent between its views (memorised identity on new subjects).
  - **Null:** two arms drawn alike (13 content, 2 scan-specific, 5 own).
  - **Checks:** an arm with 2 own sources moved to scan-specific must read "specific to each scan", and one with 2 moved
    to content must read "in the shared content", each in at least 80% of draws. Otherwise the rule is redesigned
    before ADNI is read.
- **Reading (fixed before results).**
  - **K keeps, H in the shared content:** R's gain is genuine. It holds C's content, and its seeds agree more on the
    content the scans share.
  - **K keeps, H specific to each scan:** R holds C's content, but its extra agreement is scan-specific content added
    beside it.
  - **K loses part:** R trades part of C's content for agreement (H described).
  - Anything else is described as it comes.
- **Described:**
  - G;
  - R's kept share κ = (a(R → C) − a(AE → C)) / (a(C → C) − a(AE → C)), when G holds;
  - a(AE → R), a(C → R), a(AE → AE);
  - for C, R and AE: a_new, s, a_new − s, and w (a seed's T1 code predicting its own FLAIR code, new subjects).
- **Expectation (before results), low confidence:** K keeps (D_K about −.01; G about .10); H specific to each scan
  (Δ_new about +.04, Δ_s about −.01). Reason: R's lower T1–FLAIR match and the autoencoders' better prediction of R.
- **Runs as** one CPU Run:ai job reading the codes where they are. Only aggregates come back. Needs the user's OK.
- **Restored 15 Dec, about 13:52 (multiview-crl-b9).** Session 774476b4 (multiview-crl-62) overwrote this file by
  mistake at 13:46 and told this session. The text above is restored unchanged from the writing session's context. It
  was first written at about 13:36, before this stage's code or any of its results. Nothing had run on ADNI.
- **Built (15 Dec, multiview-crl-b9; no ADNI result seen).**
  - `recon_check.py` (f96c11f2fbc5): `simulate` (PC), `score` (cluster), `rules` (PC), through stage 205's unchanged
    copies of `seed_stability.py` (daf32adad324), `batches.py` (101e156ede24) and `memorisation.py` (ae0cecd5ed06).
    Across-view pairs pair a code with another code's views swapped.
  - `test_recon_check.py`: 9 tests pass. They cover the verdicts on made-up values; the pair plans; planted simulated
    arms (extra shared content raises s; extra scan-specific content raises a_new only); and score plus rules end to
    end on stand-in exports with made-up subject labels (gate R fails there, as it should).
  - **Simulation read 15 Dec 14:05 (`sim.json`, seed 219; 200 null draws, 50 per check):**
    - Between two arms drawn alike, Δ_s has SD .015 and the 95th percentile of |Δ_s| is .027, so **m_H = .03** (the
      floor).
    - Planted scan-specific arm: Δ_new +.081, Δ_s −.001; it reads "specific to each scan" in 94% of draws.
    - Planted shared-content arm: Δ_s +.078; it reads "in the shared content" in 100%.
    - Both checks pass (80% needed). The null reads something other than "unresolved" in 6% of draws.
  - `job_s219.sh`, `submit_s219.sh` (submits `burden-s219`, CPU only, waits, copies back aggregates checked for subject
    IDs, reads the rules). The dry run passes: the nine codes are on the cluster, no stage 219 folder or job exists,
    and Run:ai is logged in. Not submitted: needs the user's OK.
- **Scored 15 Dec 14:33–14:35 (`burden-s219`), read 14:36 (multiview-crl-b9).** `rules.txt`, `score.json` (0
  ID-shaped lines in each copied file).
  - **Gates T and R pass.** C's and R's median same-view a reproduce stage 205's exactly (.723885 and .774543).
  - **RULE K: LOSES PART.** R predicts a C seed less well than another C seed does: D_K −.092 [−.099, −.086] (R → C
    .632, C → C .724).
    - **G holds:** +.139 [+.134, +.145]. The 20-unit autoencoder predicts C at .584, so the C seeds share content
      the autoencoder misses.
    - **R keeps only about a third of it:** kept share κ .34 [.30, .38].
  - **RULE H: SHARED CONTENT DISPLACED** (new subjects, m_H .03).
    - The share of the code that both scans share and another seed reproduces is lower in R: s .505 against C's
      .566, Δ_s −.060 [−.075, −.049].
    - R's same-view gain on new subjects is small: Δ_new +.027 [+.018, +.037].
  - **Reading: R trades part of C's content for agreement.**
    - Its extra seed agreement is in scan-specific content that every seed learns the same way: a_new − s is .180
      against C's .093, and the autoencoder's is .329.
    - That content takes the place of part of the content the two scans share.
    - Expectation (K keeps; H specific to each scan) wrong on K; on H the direction was right but the result is
      stronger (shared content displaced, not merely added beside it).
  - **Described:**
    - The autoencoders predict R better than C (a .738 against .584); C predicts R at only .554.
    - Within a seed, R's T1 code predicts its own FLAIR code less well than C's does (w .589 against .737; the
      autoencoder .522).
    - The autoencoder's s (.513) is below C's (Δ −.053): what the contrastive seeds reproduce across the scans is the
      content the autoencoder lacks.
    - Stage 206 found R's FreeSurfer anatomy level with C's, so what R gives up is mostly content the table does not
      name (as stages 181 and 192 found for the contrastive-only content).
- **Described, read further 15 Dec about 14:50** (the user asked: "is the cross-seed agreement in the autoencoder mostly
  driven by the style/contrast information?"). These are described values, not a rule.
  - **New subjects, a (every direction once):**
    - The autoencoder's seeds agree .842. Of that, .513 is shared between the scans and .329 is specific to one scan
      (39%; weighted by variance, P: 30%).
    - C's seeds agree .658: .566 shared, .093 scan-specific (14%; P: 10%).
  - **The autoencoder's lead over C (+.184) is all scan-specific:** +.236 scan-specific, −.053 shared. On the content
    T1 and FLAIR share, C's seeds reproduce slightly more of their code than the autoencoder's.
  - **C still has a seed problem inside the shared content.** Of what one seed's T1 and FLAIR codes share (w), another
    seed reproduces 77% for C (.566 of .737), 86% for R and 98% for the autoencoder (.513 of .522). That is about .17
    of C's code, on new subjects, so it is not memorisation: each seed keeps real shared content the others lack.
  - "Specific to one scan" is the theory's style (not predictable from the other scan's code). Whether it is contrast
    and intensity, or anatomy that only one sequence shows, is not named.
