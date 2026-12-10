# Stage 126: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6850–6919 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 126: with 32 shared directions instead of 14, do the 64- and 256-unit contrastive codes carry plasma-marker information or image links that the 14-unit autoencoder does not? (no training; rules written 4 Dec about 15:10, before its code ran and before any result; the user asked "can we run the contrastive model at more units", then chose "first use more directions, and then also train wider than 256")

- **Why.** Stages 118–124 cut the wide codes to their top 14 shared directions, the autoencoder's width. Stage 124
  found the 14-unit autoencoder matches them on every marker result. The wide codes share more than 14 directions
  (stage 114: a calibrated width of about 16–17 at 256 units), so the cut may hide what a 14-unit code cannot hold.
- **Representations.** Stage 118's construction with one change, the width: each 64- and 256-unit code (seeds 42, 1
  and 2) and its untrained twin, each view reduced to 32 components, and all 32 canonical directions kept instead
  of the top 14. The autoencoder stays at its 14 units (stage 124's results).
- **Analyses** (all and held-out subjects; stage 124's, which reuse stages 117–121's code):
  - stage 117's marker tests, full sample and 50 subsamples;
  - stage 121's graphs: PC and FCI, the linear test with age as a spline and with every conditioning node flexible,
    50 subsamples;
  - stage 119's full-sample graphs: PC and FCI, linear and kernel test, with and without MMSE as a sink, and their
    consensus;
  - part S: p-tau217 against the image given age, sex and each other node.
- **Replica:** the first 14 directions' training canonical correlations must equal stage 118's for every code and
  twin (to 4 decimals). If they do not, nothing is read.
- **Rule M, more marker information.** Per width (64, 256) and marker (p-tau217, Aβ42/40, NfL, GFAP): the trained
  seed-views (of 6) with kernel p < .01 given age and sex.
  - A marker is **added** at a width if it reaches 5 or more of 6 at 32 directions, had 3 or fewer at 14 (stage
    118), and its twins stay at 1 or fewer.
  - An added marker is **one the autoencoder lacks** if stage 124's autoencoder has kernel p ≥ .01 in both views. Of
    the four, only Aβ42/40 qualifies (.093 / .015).
  - Verdict per width: the added markers, or nothing new.
- **Rule D, a new direct link.** In the trained code's consensus (PC, all subjects, MMSE as a sink): a plasma marker
  adjacent to the image under both tests (solid or majority) and not adjacent in its twin's. At 14 directions none
  is (NfL is one test at 64 units, inconsistent at 256). Verdict per width: the marker, or none.
- **Described:**
  - every marker's p and subsample share at 32 directions, beside 14;
  - the NfL–image and MMSE–image shares (both linear versions) and full-sample counts;
  - the consensus graphs, beside 14 directions' and the autoencoder's;
  - part S's shares (NfL, MMSE, both, all six);
  - the held-out agreement of directions 15–32.
- **Expectation** (confidence low):
  - M: nothing new at 64 units; at 256, Aβ42/40 reaches at most 4 of 6, so nothing new there either.
  - D: none.
  - The linear test loses power with 32-column blocks, so the NfL–image shares fall.
  - Part S reads as at 14 directions: NfL and MMSE together.
- **Run:** one CPU-only Run:ai job, `burden-s126`, about 20–30 minutes. Only aggregates come back.
- **Submitted 4 Dec 15:13** as `burden-s126` (`test_wide32.py` passed, 2 tests; `DRY=1 submit_s126.sh` passed every
  check). Files `wide32.py` aa838f288188, `job_s126.sh` 25a54f776a72; `wait_s126.sh` copies the reports back.
- **Read 4 Dec 15:27** (`causal/stage126/rules.txt`, `s126.txt`; the job ran 15:13–15:24). **M: nothing new at
  either width. D: none.**
  - **Replica:** the first 14 directions' training correlations equal stage 118's for all 12 codes and twins.
  - **Rule M** (trained seed-views with kernel p < .01 given age and sex, 32 directions against 14; twins at 32):
    - 64 units: p-tau217 6 (6), Aβ42/40 0 (0), NfL 2 (6), GFAP 1 (1); twins 0 for all four.
    - 256 units: p-tau217 6 (6), Aβ42/40 1 (3), NfL 0 (5), GFAP 1 (4); twins 0 for all four (linear test: p-tau217
      1).
    - The linear test still finds NfL and GFAP in 6 of 6 at both widths, and p-tau217 in 6 of 6.
    - Adding directions cannot remove information, so the kernel test's lost NfL and GFAP are lost power. Its
      median-width kernel on a 32-column block is less sensitive to the few directions that carry them.
  - **Rule D:** no plasma marker is adjacent to the image under both tests.
    - NfL–image at 64 units falls from one test to inconsistent (1 of 6 linear graphs, 0 kernel), and at 256 units
      disappears.
    - Shares of subsamples (PC, linear, age as a spline), 32 against 14 directions: NfL .14 against .50 (64 units),
      .08 against .22 (256).
    - MMSE rises: .95 against .48 (64 units), .99 against .94 (256). At 256 units image → MMSE is majority.
  - **Directions 15–32:** the trained codes' held-out agreement stays high (64 units .68–.97, would keep 32 of 32;
    256 units .18–.96, 30–32 of 32). The twins keep 2–3 of 32. As stage 106 found, this count follows the code's
    width and is no width estimate.
  - **Part S** (trained keys where p-tau217 is linked given age and sex): 64 units NfL .50, MMSE .50, both 1.00;
    256 units NfL .00, MMSE .50, both .67, all six .17.
  - **Expectation:** M right, D right, the NfL shares' fall right. Part S only partly (both together explain 1.00 at
    64 units, .67 at 256).
  - **Reading.** More directions do not show anything the 14-unit autoencoder lacks.
    - p-tau217 is carried as before.
    - Aβ42/40 stays absent.
    - NfL weakens under the kernel test and in the graph, while MMSE becomes the image's firm neighbour.
    - On the plasma markers the wide contrastive codes and the reconstruction code remain indistinguishable.

