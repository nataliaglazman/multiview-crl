# Stage 106: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 4439–4592 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 106: how wide is ADNI's shared content, and how much of it is the scanner? (no training; rules written 1 Dec about 22:30, before any of its results; the user asked for it)

- **Why.** Stage 90 found no stable width on ADNI: every unit of every code carries content that both views share on
  unseen subjects. Those were point counts, with no control where the width is known. And a session's two views
  share their scanner as well as their anatomy. The user asked whether any trustworthy count exists.
- **Terms.**
  - **Agreement curve.** Each view's code is standardized on the fitting subjects, and CCA between the T1 and FLAIR
    codes (chart_check's, ridge 1e-3) is fitted on them. Each canonical direction is read on the reading subjects as
    the correlation between its T1 and FLAIR variates. It gets a 95% interval by bootstrap over those subjects (1,000
    draws) and a shuffled-pairing null (200 draws, 95th percentile).
  - **d.9, d.8, d.5:** the number of directions whose lower bound is above .9, .8 and .5.
  - **Largest drop:** the largest step between neighbours in the curve sorted from high to low.
  - **Scanner labels:**
    - site: the subject ID's first three digits; sites with at least 15 subjects;
    - T1 and FLAIR protocol families: the series description in each scan's file name, lower case; the six
      commonest of each;
    - ADNI4 protocol: MSV or ADNI4 in either name;
    - phase and field strength: from the FreeSurfer row that stage 105's table matched (by image ID, or a scan up
      to 90 days away).
- **Parts.**
  - **A0, the control on the main bank** (|C| = 7; PC): the curve on stage 99's 16-, 24- and 32-unit codes
    (s76–80). Each bundle's 1,000 test subjects are split at random (seed 0): 600 fit, 400 read. Described: the
    eight 8-unit holders and stage 97's ten 10-unit codes.
  - **A, ADNI's curve** (cluster): stage 90's eleven codes (16, 20 and 32 units at seeds 42, 1 and 2, code batches;
    24 units at seeds 42 and 1, uniform batches).
    - Subjects: the kept bank subjects whose table row names the same two scans as the manifest (stage 105's check)
      and whose two views were acquired within 30 days of each other (same visit).
    - Fitting: those in the training split. Reading: those in validation and test.
  - **A′, the scanner removed:** each view's code minus its ridge fit on the one-hot scanner labels (rare values
    pooled; fitted on the fitting subjects), then the curve again.
  - **A3, views from different visits** (described): the same directions read on held-out subjects whose two views
    are more than a year apart.
  - **B, the scanner audit:** per code and view, on every same-visit subject.
    - Balanced accuracy of 5-fold logistic regression (C = 1, stratified folds) for site, both protocol families,
      the ADNI4 protocol, phase, field strength and diagnosis (CN / MCI / AD). Each is set against 100 label
      shuffles (95th percentile).
    - Each canonical direction's scanner share: the 5-fold ridge R2 of its variate (the mean of the two views') from
      the one-hot scanner labels.
- **Rules.**
  - **A0, can the curve find |C| where it is known?**
    - Works if d.8 is 6–8 in at least 4 of 5 codes at each of 16, 24 and 32 units.
    - Fails if the median d.8 at 32 units is at least 12.
    - Otherwise unresolved.
  - **A1, does ADNI's curve have a gap?** On the three 32-unit codes.
    - Gap if in at least 2 of 3 the largest drop is at least .20 and every direction after it is below .5.
    - Continuum if in at least 2 of 3 the largest drop is under .10.
    - Otherwise unresolved.
  - **A2, is part of ADNI's shared content the scanner?** On the three 20-unit codes, d.8 before and after A′.
    - Works if d.8 falls by at least 3 in at least 2 of 3.
    - Fails if it falls by at most 1 in at least 2 of 3.
    - Otherwise unresolved.
  - **B1, do the codes read the scanner?** On the three 20-unit codes. A label's margin is its balanced accuracy
    minus its null.
    - Works if in at least 2 of 3, site, the T1 protocol or the ADNI4 protocol has a margin of at least .10 in both
      views.
    - Fails if in at least 2 of 3, all three have margins under .05 in both views.
    - Otherwise unresolved.
  - **Described:** every code in every part; d.9 and d.5; the counts above the null; each direction's scanner share;
    T1 against FLAIR; diagnosis.
- **Seen before these rules:** stage 90's point counts on all held-out pairs (no intervals, visits not separated).
  - At 32 units: 32 of 32 directions above .5, 20–24 above .8, 7–12 above .9.
  - At 24 units: 24 of 24 above .5, 20 above .8.
  - A1's expectation leans on them. Nothing from A0, A′, A3 or B has been seen.
- **Expectation** (confidence moderate for A0, high for A1 and B1, low for A2 and for every number):
  - **A0 fails.** A wide code fills its extra units with curves of the seven factors, and the views share those too
    (stage 92: the backbone shares 39–48 directions built from eight latents). d.8 follows the trained width: at
    least 11 at 16 units, 16 at 24 and 20 at 32.
  - **A1: continuum,** with largest drops of .03–.08.
  - **A2 unresolved or works:** d.8 falls by 2–4. The scanner is a few of the shared directions, not most of them.
  - **B1 works.**
    - Site reads .15–.40 (chance about .03), and the ADNI4 protocol .80–.95 (chance .5).
    - T1 and FLAIR are within .05 of each other.
    - Diagnosis reads .45–.55 (chance .33).
  - **A3:** the first five directions keep their agreement to within .05; later ones lose .10–.20.
- **What the stage can and cannot say.**
  - If A0 fails, the curve is a lower bound on how many linear directions the views share, not a width.
  - A width then needs a non-linear count. Two candidates: stage 90's chart within the range stage 99's control
    validates (9–13, under its scaling assumption), and stage 105's anchor width.
  - Removing the scanner labels also removes anatomy that differs between sites, so A′ overstates the scanner's
    part.
- **Runs.**
  - A0 on the PC (`adni_audit.py bank`), a few minutes.
  - A, A′, A3 and B on the cluster in one CPU-only Run:ai job, `burden-s106` (no GPU, 8 cores: a timing on synthetic
    data of ADNI's size put B at about 2 minutes; the user approved the cluster route and the table's copy on 1 Dec
    about 22:15).
    - It is submitted only after stage 105's table is on the cluster, checked against the sha256 that session
      reports.
    - It reads stage 90's exports, the bank's manifest and the table in place.
    - It writes `adni/stage106/audit.json` and `summary.txt`: curves, intervals, accuracies and counts, nothing per
      subject. Only those two come back to `causal/stage106/`.
- **Files** (in `causal/stage106/`): `adni_audit.py` (subcommands `bank`, `audit` and `read`; 8 tests in
  `test_adni_audit.py` on synthetic codes in ADNI's layout, fake IDs), `bank.sh`, `submit_s106.sh`, `job_s106.sh`
  and `wait_s106.sh`.
- **A0 read 2 Dec about 07:15** (`causal/stage106/bank.json`, `bank_summary.txt`; ran 07:11–07:12). **A0 fails: the
  curve follows the trained width even where |C| = 7.** d.8 at 16 / 24 / 32 units: 13–16 / 16–18 / 16–20 (median 17
  at 32); none of the 15 is 6–8.

  | trained width (codes) | d.9 | d.8 | d.5 | 7th / 8th direction | lowest |
  |---|---|---|---|---|---|
  | 8, holders (8) | 6–7 | 8 | 8 | .91–.93 / .88–.91 | .88–.91 |
  | 10 (10) | 6–8 | 9–10 | 10 | .91–.95 / .89–.93 | .83–.89 |
  | 16 (5) | 8–10 | 13–16 | 16 | .94–.95 / .93–.95 | .75–.84 |
  | 24 (5) | 9–11 | 16–18 | 21–24 | .94–.96 / .92–.95 | .33–.62 |
  | 32 (5) | 9–13 | 16–20 | 24–29 | .94–.97 / .93–.95 | .15–.42 |

  - No curve steps down after its 7th direction: the 7th and 8th agree at .88–.97 at every width. The largest drops
    (.02–.28) fall anywhere from direction 2 to 31, mostly near the end.
  - Expectation: the verdict was right. The numbers were right at 16 and 24 units (at least 11 and 16) and a little
    high at 32 (expected at least 20; got 16–20).
  - **Reading.** Where the content is known to be 7 wide, a matched-width code's 8th unit is shared nearly as well as
    its seven factors, and wider codes fill their extra units with directions the views also share. The count of
    shared linear directions is a property of the code, not of the content, so on ADNI it cannot give the width,
    whatever A1 shows.
  - ADNI's point counts (stage 90) look like the bank's. Above .9 / .8 / .5 at 32 units: ADNI 7–12 / 20–24 / 32, the
    bank 12–14 / 18–22 / 25–30 (point counts). ADNI's strongest directions are a little weaker and its weakest a
    little stronger; ADNI's CCA was fitted on about 1,100 subjects against the bank's 600, which can lift the weakest.
- **A, A′, A3 and B read 2 Dec about 08:00 (item 82)** (`causal/stage106/audit.json`, `summary.txt`; aggregates only,
  checked for IDs before the copy). `burden-s106` ran 07:49–07:53 on `dgx1-a`. Run:ai showed it as Failed ("issues
  with your connection to the cluster") while it ran; its log is the reliable signal. The first submission, at
  07:39, was refused by Run:ai's admission webhook and never started.
  - **Subjects.** All 1,552 kept bank subjects pass the table check (same two scans). 1,412 are same visit (fit 1,016,
    read 396), 137 have views more than a year apart (34 held out), 3 are in between.
  - **Labels kept:** 41 sites (1,221 subjects); six families each for T1 (1,158) and FLAIR (1,340); phase ADNI3 /
    ADNI4. Field strength is 3T for everyone, so B skips it. The scanner design has 61 columns.
  - **A1: continuum.** Largest drops .11 / .04 / .07 (32 units, s42 / s1 / s2).
  - **A2 fails.** d.8 falls by 1, 0 and 0 at 20 units when the scanner labels are removed. Every curve is unchanged
    to within about .02, and no canonical direction's scanner share exceeds .08 (any code).
  - **B1 unresolved** (works in 0, fails in 0). Margins over the null at 20 units, T1 / FLAIR:
    - site .01–.03 (balanced accuracy .04–.06; chance .02);
    - T1 protocol .03–.05;
    - ADNI4 protocol .08–.11 (s2: .108 / .098, so it misses "both views" by .002);
    - phase .08–.11; diagnosis .07–.08 (accuracy .41–.43; chance .33).
    - Every code reads the same within about .05: site .04–.08, protocol era .58–.63, diagnosis .38–.44. T1 and FLAIR
      agree within .02.
  - **A3 (described; 34 subjects).** The first five directions keep their agreement to within .02–.04 when the views
    are more than a year apart. The later half loses .03–.18 on average (point estimates; d.8 by lower bounds is not
    comparable at this sample size).
  - **Expectation.** A1 right. A2 wrong (expected falls of 2–4). B1 wrong in size: site was expected at .15–.40 and
    the ADNI4 protocol at .80–.95; they read .04–.08 and .58–.63. Diagnosis expected .45–.55, read .38–.44. A3
    right for the first five; the later directions lose a little less than the .10–.20 expected in most codes.
  - **Reading.**
    - ADNI's shared content is not the scanner. Site, protocol family and phase explain at most 8% of any shared
      direction, and removing them leaves the curve where it was. The codes read site at two to three times chance
      and the protocol era a little above it.
    - The strongest shared directions survive a year between scans; the weaker ones are partly tied to the visit.
      Slow anatomical change, position or acquisition that differs between visits would all do this; 34 subjects
      cannot tell them apart.
    - With A0: the continuum is what a contrastive code shows even when the content is 7 wide, and here it is not
      made of scanner labels. So stage 106 removes the scanner as an explanation but gives no width. The candidates
      for a width stay the chart within its validated range (9–13, under its scaling assumption) and stage 105's
      anchor width.
    - For later causal work on ADNI: the codes carry little site, so site confounding is a small concern, but site
      and protocol era still belong in any model as covariates.

