# Stage 118: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 6130–6253 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 118: do the wide ADNI codes (64 and 256 units) carry what the 16- and 20-unit codes carry about the plasma markers, and is their consensus graph the same? (rules written 4 Dec about 00:30, before its code ran; the user asked "can we run it on the wider unit models also to compare" and chose the top 14 shared directions, 64 and 256 units with three seeds, and every analysis)

- **Why.** The biomarker graphs so far use the 16- and 20-unit codes' charts (11 and 14 units). ADNI's calibrated
  width levels off at about 14–17 by 64–256 units (stages 109–114). Does training wider change what the code holds
  about the plasma markers and MMSE, against an untrained twin of the same architecture? Session multiview-crl-e0.
- **Codes:**
  - 64 units (stage 109) and 256 units (stage 114), seeds 42, 1 and 2;
  - **references:** the 16-unit (seed 2) and 20-unit (seed 42) picks through the same construction, not their charts,
    so that construction and width are not confounded.
- **Twins:** each wide run's architecture at its own initialization, built with stage 112's `adni_anchors.py floor`
  (da8b2c4ebbc8, the copy that built stage 112's twins), on one A100. The references reuse stage 112's twins.
- **The image node:** per code and twin, the top 14 shared T1–FLAIR directions.
  - Each view standardized on the fitting subjects (as stage 115's twins), reduced to 32 principal components fitted
    on those subjects, then CCA and the top 14 variates.
  - **Why the reduction** (decided before any code): CCA on 256 units per view with 897 fitting subjects fits noise.
    Pure noise reaches canonical correlations near .9 there; after the reduction, about .37; at 20 units, about .29.
    Codes of 32 units or fewer are unchanged, so the references' twins equal stage 115's.
  - Described per direction: the training correlation, the held-out agreement and its permutation null (the stage 90
    keep test's statistics, not applied), and the variance the reduction keeps.
- **Data and tests:** stages 117 and 117b's, unchanged.
  - 570 subjects (163 held out), α .01, background knowledge on, 50 subsamples of 80%.
  - Part B: the marker tests, kernel and linear, marginal and given age (spline) and sex.
  - PC and FCI with the linear test (age as a spline) and the kernel test (age as one column); every edge saved.
- **Consensus:** stage 117b's rule in shares, per width (64, 256, references) and representation.
  - Graphs: 3 seeds (or the 2 reference picks) × 2 views × 2 tests.
  - Tiers: solid in every graph; majority at least 75% under each test; one test at least 75% under one and at most
    25% under the other.
  - An end's mark is shown at 75% agreement.
- **Rule W1, markers beyond age and sex** (all subjects, kernel test given age as a spline and sex):
  - per width and marker (p-tau217, NfL, GFAP), the code relates if p < .01 in at least two thirds of its
    seed-views (4 of 6; the references 3 of 4); the twin likewise;
  - a width **keeps the narrow codes' marker information** if, for p-tau217 and NfL, its code relates and its twin
    does not.
- **Rule W2, the consensus image node:** per algorithm, the nodes adjacent to the code's image (solid or majority) at
  each width, against the references' set under the same construction: **the same**, **adds markers** (a plasma
  marker joins), or **loses nodes**.
- **Described:**
  - part B for every marker;
  - held-out subjects;
  - FCI's marks at the image;
  - the image's adjacency frequencies over subsamples;
  - the references under this construction against their charts (stages 117 and 117b).
- **Expectation** (confidence low):
  - W1 keeps at both widths;
  - W2 is the same set (age, sex, MMSE);
  - the 256-unit twins relate to more than the narrow twins, since a wider random network keeps more of the image.
- **Route:**
  - one A100 job for the six twins (`burden-s118-twins`);
  - then three CPU-only jobs (`burden-s118-c64`, `-c256`, `-refs`), about an hour each in parallel.
  - The user's choices (about 00:05) named this cost ("about 1 h of A100 for the twins, then about 1–1.5 h of
    cluster CPU"). Only aggregates come back.
- **Files** (`causal/stage118/`): `wide_graph.py`, `compare.py`, their tests, `job_s118_twins.sh`, `job_s118.sh`,
  `submit_s118.sh`, `wait_s118.sh`.
  - `test_wide_graph.py`, 6 synthetic tests:
    - a 16-unit code's directions equal stage 115's twin construction exactly;
    - on pure noise at 256 units the top canonical correlation is above .8 without the reduction, below .5 with it,
      and the keep test keeps at most 1;
    - a planted 8-dimensional shared signal survives the reduction (7 or more kept);
    - an end-to-end score and comparison;
    - rules W1 and W2 on fixed inputs.
  - `submit_s118_twins.sh` pins the cluster's `warm.py` at 69506dc92387 (commit 1bf7c96, there since 25 Nov). It
    trained every ADNI code and built stage 112's twins. The PC's 27 Nov update never went to the cluster.
- **Twins built 4 Dec 00:12–00:15** (`burden-s118-twins`, one A100, 3.5 minutes):
  - six twins, each with 1,121 training and 431 held-out subjects;
  - Run:ai labelled the finished job Failed;
  - the 256-unit twins built with stage 112's `adni_anchors.py` (da8b2c4ebbc8). That supports the other session's
    candidate cause for its crashing chart jobs (stage 105's older copy).
- **Submitted 4 Dec 00:16** as `burden-s118-refs`, `-c64` and `-c256` (CPU only), after the read-only checks.
  `wait_s118.sh` copies back each `graphs.json`, `s118.txt` and job log after the subject-ID check.
- **Ran 4 Dec 00:16–02:31:** references 1 h 38 min, 64 units 2 h 10 min, 256 units 2 h 14 min. The kernel graphs
  took about 230,000 CPU-seconds per wide group, not the hour expected.
  - The first watcher on the 256-unit job stopped at 01:18 on its 60-minute quiet limit, because the job's logs stay
    silent between progress lines. Restarted with 150 minutes, it copied the reports at 02:33.
  - Every report passed the subject-ID check (`refs/`, `c64/`, `c256/`).
- **`compare.py`'s described tables were added after the references' and 64-unit reports had been read:**
  - part B per marker, test and condition;
  - how often each node links to the image across subsamples, also for the charts (from 117b's and 115b's
    aggregates);
  - the charts' part B (stage 117's `age_check.json`).
  - Rules W1 and W2 are unchanged. 8 tests pass. Outputs: `compare.json`, `compare.txt`.
- **The directions:**
  - Every trained code keeps all 14 directions under the keep test (held-out agreement .95–1.00); every twin keeps 1–3.
  - The reduction keeps 91–92% of each view's variance at 64 units (twins 90–93%) and 74–76% at 256 (twins 77–81%).
- **Rule W1: keeps at both widths.** Kernel test given age (spline) and sex, all subjects, code-views with p < .01:
  - 64 units: p-tau217 6 of 6 and NfL 6 of 6 (twins 0 of 6 each); GFAP 1 of 6.
  - 256 units: p-tau217 6 of 6 (twins 1 of 6) and NfL 5 of 6 (twins 0 of 6); GFAP 4 of 6; Aβ42/40 3 of 6.
  - The references through the same construction: 2 of 4 for each marker (the 16-unit pick only; the 20-unit pick's
    p .02–.1), so by the letter they do not keep.
  - Their charts (stage 117): 4 of 4 for p-tau217, NfL and GFAP. At 16–20 units the chart shows the marker
    information more clearly than the top 14 CCA directions do.
  - MMSE relates for every code and twin at every width.
- **Rule W2:** at 256 units **the same** (age, sex, MMSE) under PC and FCI; at 64 units it **loses MMSE** under both
  (age and sex only).
  - **MMSE–image at 64 units:** kept under the linear test (5 of 6 graphs), dropped under the kernel test (0 of 6).
  - Subsample shares for MMSE–image (linear | kernel): 64 units .48 | .20; references .73 | .41; charts .89 | .58;
    256 units .94 | .60.
  - **No plasma marker joins the consensus at any width.** NfL–image appears under the linear test only:
    - 64 units: in .50 of subsamples (references .17, charts .27, 256 units .22);
    - under the kernel test: .03 or less at every width.
- **The twins:** wider twins link MMSE to the image more often.
  - Subsample shares for MMSE–image: .84 | .80 at 64 units, .83 | .67 at 256, against .41 | .54 for the references'
    twins.
  - Beyond age and sex they relate to no plasma marker, except p-tau217 in 1 of 6 at 256 units.
- **FCI's marks:** the image's edges keep an arrowhead at the image.
  - MMSE–image's direction is not stable across widths:
    - references: image → MMSE under PC (8 of 8), ↔ under FCI (8 of 8);
    - 256 units: mostly MMSE → image (PC 8 of 11, FCI 7 of 11).
  - So only the adjacency is read.
- **Held out (163):**
  - Kernel test given age and sex: no plasma marker at any width, except p-tau217 in 1 of 6 at 256 units.
  - Linear test: p-tau217 1 of 6 (64 units) and 3 of 6 (256); NfL 4 of 6 (64) and 0 of 6 (256). The charts had
    3 of 4 each (stage 117).
- **Expectation:**
  - W1 keeps at both widths: right.
  - W2 the same at both: right at 256 units, wrong at 64.
  - Wider twins relate to more: for MMSE only.
- **Read:**
  - Training wider keeps the code's information about p-tau217 and NfL beyond age and sex, in every seed and view.
    The same construction at 16–20 units does not show it consistently; their charts do.
  - Width does not change the graph. No plasma marker is adjacent to the image at any width, and the image's
    neighbours stay age, sex and MMSE (at 64 units MMSE only under the linear test).
  - The marker associations are adjusted for age and sex only. In the graphs, PC and FCI find sets of other nodes that
    separate each plasma marker from the image.

