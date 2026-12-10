# Stage 135: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7510–7615 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 135: how much of stage 123's synthetic adjustment gap comes from lesion burden? (no training; rules written 5 Dec about 16:55, before its code ran and before any of its results; the user asked "can you also check the results above? I am not sure that everything is correct. Is all the synthetic gap really coming from the lesion??")

- **Why.**
  - Stages 133 and 134 read stage 123's gap (the autoencoder's effect bias .19–.21 against the contrastive code's
    .07–.09) as coming from one factor, lesion burden.
  - That rested on the kernel readout's two summary values: the worst own-part direction and the worst direction in
    the ventricle–burden plane. They show only the single worst direction.
  - Stage 123's discovery run also saved each whole factor's rbf-decoder R² (seen 5 Dec about 16:45, before these
    rules). The autoencoder reads burden at .49–.61 against .88, but also reads worse:
    - sulcal width in T1 (.40 against .78–.83);
    - ventricle in FLAIR (.70 against .92–.93);
    - thickness (.83 against .96);
    - temporal volume (.83 against .94).
- **Data:** stage 123's 40 codes (`ae8` and `c8` at seeds 6–15; `ae10` and `p10` at 66–75), loaded as its
  `score.sh` loads them (`tabular_benchmark.load_arms`, both views), on the 1,000 test subjects.
- **Effect task:** stage 123's, unchanged: `eval.causal.tabular_benchmark.benchmark` with the settings saved in
  `causal/stage123/tabular_rbf.json` (rbf learner, effects only, task seeds 0–9). Only the adjustment set changes.
  Per code and view, X is the code, and the sets are:
  - `code`: X, the replica;
  - `+noise1`, `+noise6`, `+noise7`: X plus 1, 6 or 7 columns of seeded Gaussian noise. These are placebos: any
    added column changes the learner's kernel width (1/d) and dimension;
  - `+burden`: X plus the true burden factor;
  - `+burden_own`: X plus burden's own part;
  - `+others`: X plus the six other true factors;
  - `+all`: X plus all seven.
  - Each added column is standardized, then scaled to the root-mean-square standard deviation of the code's units, so
    the learner's common image scale treats it as one more unit.
  - Price list: the true factors with one factor left out, for each of the seven. This is the cost of losing each
    factor when the rest are perfect.
- **Replica (gate):** every `code` arm's estimate in every task seed equals stage 123's within 1e-9. If not, stop and
  report.
- **The gap:** per width (8, 10) and view, G is the mean bias of the 10 autoencoder codes `+noise1` minus the mean bias
  of the 10 contrastive codes `+noise1`.
- **Rule B, the lesion's share:** per width and view, B = (mean bias of the autoencoder codes `+noise1` − mean bias of
  the autoencoder codes `+burden`) / G.
  - B ≥ .80 in all four: **the lesion accounts for the gap**; the reading of stages 133–134 stands.
  - B ≤ .50 in all four: **the lesion accounts for half or less**; that reading is withdrawn.
  - Otherwise: **partly**.
- **Described:**
  - B with burden's own part instead of the whole factor;
  - the other factors' share, R = (`+noise6` − `+others`) / G;
  - `+all` for both objectives, against the true factors: does the autoencoder still cost more once every factor is
    supplied?
  - the contrastive codes `+burden`;
  - the price list;
  - G and B without the placebo.
- **Discovery (described):** stage 123's discovery run (settings from `tabular_rbfdecoder.json`: rbf decoder) with
  `code`, `+noise1`, `+burden`, `+others` and `+all`. Replica: `code`'s image–tabular F1 equals stage 123's.
- **Per-factor readout (described):** each factor's own part read by stage 96's kernel readout (the same grid and
  folds), per factor rather than only the worst direction, plus the full own-parts spectrum. Replica: the last value
  and the ventricle–burden pair are within .005 of stage 123's `a.json`.
- **Collapse (described):** the 8-unit codes' covariance spectra (effective rank, the smallest eigenvalue's share),
  complete against incomplete contrastive codes. On 5 Dec this session said a failing code "still uses all its
  dimensions"; nothing had measured that.
- **Expectation** (written after seeing the whole-factor readouts above, before any of this stage's results;
  confidence moderate):
  - The lesion accounts for half or less: B about .25–.50 in each width and view.
  - In T1, R is above B (sulcal width).
  - `+all` closes most of the autoencoder's excess, to within .02 of the contrastive codes `+all`.
- **Run:** on the PC, about 15–30 minutes, 8 processes with one thread each. Outputs in `causal/stage135/`:
  `effects.json`, `discovery.json`, `readout.json`, `spectra.json`, `rules.txt` and `rules.json`.
- **Ran 5 Dec 16:54–16:58** (`lesion_share.py run`; `test_lesion_share.py` passed first).
- **Read 5 Dec 17:00** (`causal/stage135/rules.txt`). **Rule B: partly. The lesion is the largest single loss, but it
  does not account for the gap.**
  - **Replicas exact:** every plain code's estimate in every task seed (largest gap 0.0), the discovery F1, and stage
    96's last value and pair (gap 1e-12).
  - **B (whole burden factor):** .58 / .59 at 8 units, .55 / .59 at 10 (T1 / FLAIR).
    - With burden's own part only: .42 / .32 and .41 / .33.
    - Burden's one parent is ventricle, so in FLAIR, where the autoencoder also loses ventricle's own part, the whole
      factor partly fills in ventricle as well. The lesion's own share is therefore about a third to two-fifths.
  - **The rest:** given the six other true factors, the autoencoder's bias falls to .043–.046, below the contrastive
    codes' .073–.090 (R 1.36–1.62).
  - **Everything given** (`+all`): autoencoder .002–.005, contrastive −.006 to .000. The style the autoencoder carries
    costs nothing once the factors are supplied; the whole gap is missing content.
  - **Per-factor own parts (kernel readout).** Every autoencoder code, at both widths and in both views, has exactly
    three own-part directions below .40; the contrastive codes have 0 or 1. The autoencoder against the contrastive
    codes:
    - burden −.08 to −.01 against .34–.69;
    - thickness .21–.47 against .75–.86;
    - sulcal width in T1 .11–.24 against .52–.81;
    - ventricle in FLAIR .07–.28 against .54–.85;
    - temporal .50–.71 against .88–.93;
    - brain and left–right asymmetry the same.
  - **Price list** (bias added by leaving one true factor out): asymmetry .137, sulcal .100, temporal .067, burden .041,
    brain .028, thickness .026, ventricle .019. Burden's own part is 29% of its variance (ventricle explains the
    rest), so losing it costs less than losing sulcal width's (66%) or temporal's (64%).
  - **Discovery** (image–tabular F1, rbf decoder): autoencoder .59–.62.
    - Adding burden raises it to .74–.80, adding the others to .77–.79, adding all seven to .97.
    - The contrastive codes read .92–.95. The lesion is about half of the discovery gap.
  - **Collapse:** complete and incomplete 8-unit contrastive codes have the same covariance spectra.
    - Effective rank 1.87–2.89 (complete) against 1.69–2.56 (incomplete); smallest eigenvalue share .006–.011
      against .004–.012.
    - No unit collapses in either, so covariance diagnostics cannot flag a failing code. The claim that a failing
      code "still uses all its dimensions" holds in this linear sense and is now measured.
    - The autoencoders' effective rank is higher (3.2–4.2): style takes variance.
  - **Expectation** (B .25–.50; R above B in T1; `+all` within .02): B wrong (.55–.59 whole, .32–.42 own part);
    R right; `+all` right.
  - **Reading.**
    - The reconstruction code under-reads several fine-grained shared factors' own parts: burden, thickness, sulcal
      width in T1, and ventricle and temporal in FLAIR. Only the lesion is lost outright.
    - The line in stages 133–134's readings that the synthetic gap "comes from one factor, lesion burden" is
      withdrawn. The lesion is about a third to three-fifths of the bias gap and half of the discovery gap.
    - The proposed FLAIR-only lesion bank would therefore test only part of the gap.
    - The autoencoder spends units on style (R² .84). Whether a wider synthetic autoencoder closes the gap, so that
      the difference is one of width at |C|, is untested (GPU training; not proposed to the user yet).

