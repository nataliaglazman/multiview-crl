### Stage 336: does a reader trained on one scan type still work on the other, and does the contrastive code lose less than its matching autoencoder? (saved 1 mm codes, no training; claimed 24 Dec 2026, project thread "Design tests of contrastive model's strengths")

The user (24 Dec, 08:41 GMT): "is there any way to improve the evaluations to show the contrastive model's capabilities?" On 24 Dec, 08:58, shown the rules
below in a document, they chose "Approve; run test 1 (scan swap)". That covers this stage, the practice run and one CPU job on Run:ai. A second test in the
same document (new scanners) was not chosen and is not part of this stage.

#### Known before these rules

- **Stage 138 tried this swap** at 3 mm with 11 to 32 units, described only. With a linear mapping the contrastive codes kept 1.00 to 1.06 (T1 to FLAIR) and .92 to
  .98 (FLAIR to T1) of their same-scan score; the autoencoders .91 to .93 and .78 to .84. So the direction is not a surprise, and any text must say so.
- **Stage 315:** from one scan the 1 mm contrastive code reads .303 / .302 (T1 / FLAIR) of the 192 measures, the autoencoder trained as long .247 / .256.
- Contrastive codes memorise their training people (stage 313: .28 to .30); the autoencoder's do not (about 0).

#### What is compared (rules as approved, before any code of this stage)

- **Models:** R1, the 1 mm 512-unit contrastive model, and P1t, its matching autoencoder read at the same step as its contrastive partner. They differ only in the
  loss. Three runs each. P1 (the autoencoder at its own best step) is reported beside it.
- **What is read:** the 192 FreeSurfer measures of stage 315. **Reader:** the one stages 313 and 315 used, the same settings for every model.
- **People:** readers and mappings are fitted on people the models trained on. Scores come only from the 272 new people with FreeSurfer measures.
- **The swap:** (1) fit the reader on one scan type's codes; (2) fit a linear mapping from the other scan type's codes to the first, on the same people, for BOTH models;
  (3) score new people from the other scan type's mapped codes. Both directions, averaged.
- **Swapped score gap:** contrastive minus autoencoder, after the swap.
- **Loss gap (the real test):** how much the autoencoder drops from its same-scan score, minus how much contrastive drops. Contrastive already leads from one scan, so it
  could win the swapped score without the swap showing anything new.
- **Uncertainty:** 1,000 resamples of the new people, the same for every model, 95% intervals. The result is the middle of the three runs.
- **A gap counts** if it is at least .02, its interval is above zero, and all nine pairs of runs agree on the direction. For the autoencoder: the mirror image.

| Loss gap | Swapped score gap | What we say |
|---|---|---|
| Counts for contrastive | Counts for contrastive | Contrastive carries over between scan types better, and ends up better |
| Counts for contrastive | Does not count | Contrastive loses less, but does not end up better |
| Does not count | Counts for contrastive | Contrastive reads better, but the swap is not shown to be a strength |
| Counts for the autoencoder | Any | The autoencoder carries over better |
| Any other case | | No difference if both intervals lie within .02 of zero, otherwise unresolved |

- **Gate:** the job must first repeat stage 315's one-scan scores within .002. If not, nothing is read.
- **Practice run first,** on made-up data: a planted gap of .04 is found in at least 80% of tries, and a false gap is reported in at most 5%. If this fails, the rules are
  redrawn before any real score is seen.
- **Described, no rule:** each direction alone; no mapping; a mapping learned from only 25, 50, 100 or 200 people; the narrower pairs (256, 128, 64 units); the scans' main
  patterns (PCA); everything again with reader and mapping fitted only on new people, because of the memorising.
- **Expected:** the swapped score gap counts. The loss gap is about .03 if stage 138's shares hold at 1 mm: likely but not certain to count.
- **Every outcome is reported.** The same 272 people have been used in every ADNI test so far.

#### Details fixed while writing the code (24 Dec, before the practice run and before any real score)

- **People who fit the reader and mapping:** the 710 training people with FreeSurfer measures. Stages 313 and 315 cross-fitted over all 982 people, new ones included. The
  approved text says "people the models trained on", so the rules fit on the 710 alone; the 982-person way is run once, for the gate.
- **The mapping:** ridge regression, one penalty per unit chosen by leave-one-out from the reader's own 17 penalties (.001 to 100,000), on codes standardized on the 710.
- **"Drop"** of one run: the mean of its T1 and FLAIR same-scan scores minus the mean of its two swapped scores.
- **Few people for the mapping:** the reader still uses all 710; the mapping uses the first 25, 50, 100 or 200 of one fixed random order (seed 336).
- **Fitted only on new people:** five folds of the 272.
- **PCA:** the 64 stored main patterns of each 2 mm scan (stage 304's), not 1 mm. Computing 1 mm patterns would be new work for a line that carries no rule.
- **The practice run's made-up data** (`sim336.py`, `worlds336.json`; 24 Dec, written before the practice run was read): real sizes (710 + 272 people, 512 units, 192
  measures, three runs). A first version gave intervals of about .004 either way, far narrower than real ones. It was changed so that a few contents carry most measures,
  measures share what the scans do not show, and 70% of a model's error is the same in every run. Intervals are now about .010 either way (real ones: .013 to .015), so
  the practice run is a little easier than the real data. Three worlds: "equal" (no gap; 60 tries), "lead" (contrastive reads better, the drops are equal; 60 tries),
  "planted" (loss gap of about .04; 40 tries). Two tries per world were looked at while setting these up (seeds 9000 and 9001, not counted).
- **Where it ran:** in the chat's own cloud container, not on the PC, which was busy. No ADNI data left the PC or the cluster.
- **Trial of the whole job** on made-up codes (`trial336.sh`): the first one failed for P1t (stage 315's list of units leaves it out; fixed in `score336.py`), the second
  ran to the end, and the gate repeated stage 313's own reader exactly. The PCA part cannot be tried there; if it fails on the cluster, only that described line is lost.

#### Practice run: PASSES (24 Dec, 09:30, before any real score)

- The planted loss gap was found in 37 of 40 tries (bar: 80%). A false loss gap was reported in 0 of 120 tries and a false swapped gap in 0 of 60 (bar: 5%).
- The planted gap came out at .031 on average, not the .04 aimed for, so the practice was harder than the rule asked.
- The one CPU job (`submit_s336.sh`, job `burden-s336`) is submitted next, as approved.

#### Result (24 Dec, 09:33; `score.json`, `rules.txt`, job `burden-s336`)

- **Gate passes:** stage 315's one-scan scores repeat exactly (largest miss .000000, 192 measures).
- **Verdict by the rules: contrastive reads better, but the swap is not shown to be a strength.**
  - Loss gap +.010 [+.004, +.016], all nine pairs above zero, but under the .02 bar: it does not count. Contrastive drops .001 (.296 to .293), the autoencoder .011
    (.248 to .236). The expected .03 was too high.
  - Swapped score gap +.056 [+.042, +.068]: counts, but contrastive already led by .048 on the same scan type.
- **Described, no rule:**
  - **With no mapping** contrastive keeps .286 and the autoencoder falls to -.047 (-.428 at its own best step). Part of this is by design: only the contrastive loss
    makes a person's two codes agree. The rules did not name this as a test, so it is a lead for a new one, not a result to claim as tested.
  - A mapping learned from 25 or 50 people hurts contrastive more (.077 and .153, autoencoder .099 and .148). Contrastive does better with none.
  - Narrower pairs: loss gap .013 to .018, also under the bar. PCA .194 to .168.
  - Fitted only on new people: loss gap +.007 [+.001, +.013], swapped gap +.027 [+.012, +.038].
- **Disclosure:** the direction was known before from stage 138 (3 mm), and the same 272 people have been used in every ADNI test.
