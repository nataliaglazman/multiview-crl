# Stage 132: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7291–7349 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 132: do the wide ADNI codes (64, 256 and 512 units) remove simulated anatomical confounding as well as the narrow ones? (no training; rules written 5 Dec about 10:38, before its code ran and before any result; the user asked "Have we tested the causal tasks on the 256 unit model?", then said "Sure" to running stage 112b's benchmark on the wide codes)

- **Why.** Stage 112b's benchmark is ADNI's only causal task with a known answer: confounding is simulated through
  measured anatomy, and the score is the share of the effect estimate's bias removed by adjusting for a
  representation. It has run on the 16-, 20- and 32-unit codes, their charts and twins, the autoencoders and the
  image's PCA components (stages 112b, 122, 128), never on the wide codes.
- **Benchmark:** stage 112b's, unchanged (`adni_confounding.py` as committed in 9f8a919, `adni_anchors.py` as
  committed in 0965ed0, copied beside the wrapper and pinned by checksum, as stage 122 did). The same subjects,
  covariates, anatomy, tasks (G and the five O tasks), 20 seeds, AIPW with 5 folds, rbf and linear learners.
- **Added sets** (stage 122's wrapper pattern; only `adjustment_sets` is wrapped):
  - per 64-, 256- and 512-unit code (seeds 42, 1, 2) and view: its top 32 and top 14 shared directions (stage 118's
    construction: standardized on the fitting subjects, 32 principal components, CCA);
  - the 64- and 256-unit codes' twins (stage 118's) through the same construction. The 512-unit codes have no twins
    (building them needs a GPU job), so that width has no twin.
  - Adjusting for a raw 256- or 512-unit block with about 800 subjects would mostly measure overfitting, so the raw
    codes are not sets.
- **Replica:** every stage 112b set's share must equal stage 122's (all and held-out subjects, both learners).
  Otherwise nothing is read.
- **Calibration** as 112b: a task where the anchors remove less than .80 is reported and left out.
- **Rule W** (task G, all 826 subjects, rbf; held-out described, since stage 122 found its differences within noise):
  per width, d = the median share over seeds and views of the 32-direction sets minus the median of the narrow
  codes' six sets (16-, 20- and 32-unit codes, two views). **Wider removes more** if d ≥ .10, **the same** if
  |d| ≤ .05, **wider removes less** if d ≤ −.10, otherwise unresolved.
- **Rule T** (task G, all subjects, rbf): at 64 and 256 units, the 32-direction codes' median minus their twins'.
  **Training matters** if it is at least .10 (112b's gain); otherwise not.
- **Described:** held-out subjects, both learners; the O tasks; 14 against 32 directions; against stage 122's
  autoencoders and the image's PCA components.
- **Expectation** (confidence low): W "the same" at every width (shares about .35–.40, against the narrow codes'
  .35–.36); T holds at 64 and 256 (twins about .1–.2).
- **Run:** one CPU-only Run:ai job, `burden-s132`, about 10 minutes. Only `score.json` comes back.
- **Submitted 5 Dec 10:41** as `burden-s132`.
  - `test_confounding_wide.py` passed (2 tests) on stage 122's toy subjects:
    - the directions equal stage 118's `shared_directions` to 1e-10;
    - the wide sets enter per width and view, and a code without a twin gets none;
    - stage 112b's sets keep their shares exactly (324 of 324).
  - `DRY=1 submit_s132.sh` passed every check (the pinned copies d63605f56b51 and da8b2c4ebbc8, stage 122's
    `score.json`, `adni_width.py` and `chart_check.py`).
  - Files: `confounding_wide.py` 1f250b898da1, `job_s132.sh` 424d1d9783ba.
- **Read 5 Dec 10:46** (`causal/stage132/rules.txt`, `score.json`; the job ran 10:41–10:44). **W: the same at every
  width. T: training matters at 64 and 256 units.**
  - **Replica:** stage 112b's sets reproduce stage 122's shares exactly (396 of 396).
  - **Calibrated tasks** (all subjects): G and O:hippocampus, O:thickness and O:wmh. O:brain and O:ventricle are
    below .80 (as in stage 122).
  - **Rule W** (task G, all subjects, rbf; median over seeds and views):
    - The narrow codes remove .366 (.35–.39).
    - The 32-direction sets remove .38 (64 units), .36 (256) and .33 (512); d = +.009, −.009, −.037.
    - The 14-direction sets remove less: .31, .29 and .28.
  - **Rule T:** the twins' 32-direction sets remove .14 (64 units) and .19 (256), so the gaps are +.24 and +.17.
  - **Described:**
    - Held-out G: narrow .41, wide .31 / .29 / .26 (stage 122: held-out differences within noise).
    - O:ventricle, all subjects: .54 narrow against .52 / .53 / .51.
    - The image's PCA components: .35 / .43.
  - **Expectation:** W and T right.
  - **Reading.** Training wider changes nothing in the one ADNI causal task with a known answer.
    - Up to 512 units the codes' shared directions remove the same share of simulated anatomical confounding as the
      16- to 32-unit codes, about .35, as stage 99 found on the synthetic bank.
    - Training still matters: the twins remove about half as much.
    - Cutting to 14 directions costs about .06, which fits the shared content's width of about 17 (stage 127).

