# Stage 87: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 2295–2381 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 87: the lesion in one of four sections (rules written 27 Nov before the bank, its code or any run)

- **Why.** On the drawn bank the lesion's exact position is a near-unique fingerprint that crowds the weak factors out
  of a narrow code (item 39). Does a coarse position, which of four sections of the white matter holds the lesion,
  still crowd them out at matched width, and does the method handle it? The user asked for it (4 sections, both
  arms) and agreed to the Run:ai jobs.
- **The bank** `bank_causal_nofield_sections4` (`bank.py --lesion-position sections`): the drawn bank's subjects,
  anatomy, lesion sizes, style and noise draws. Each lesion's section is the nearest of four centres to the position
  the renderer drew for it (its own draw, so no new randomness); the lesion goes to the admissible white-matter voxel
  nearest that centre, which moves only with the anatomy, as on the fixed bank. The four centres: k-means (k = 4,
  seed 0) of the drawn lesion positions of the drawn bank's 2,000 training subjects (each the load-weighted centre of
  its `train_cells`). Shared content: the seven factors and a four-level section.
- **Checks before any training:** on a small bank (`--sizes 208 32 160`), every array equals the drawn bank's except
  where the lesion is (cells, volume, and the images near it), and `zc` is identical; each section holds 15–35% of
  subjects; the spread of lesion centres within each section is reported.
- **Arms** (Run:ai, five seeds side by side per A100 job, the checkout's tracked `warm.py`, the frozen recipe):
  - S10cb: 10 units, seeds 56–65 (two jobs), labels `c10_scb_sN`;
  - S8cb: 8 units, seeds 56–60 (one job), labels `c8_scb_sN`.
- **Scoring** as stage 85: holds; cross-seed scores within each arm; the 10-unit codes charted at 6, 7, 8 and 9 units
  with certificates; the pipeline per triple (the top cross-seed score among three, charted at its rule width: the
  smallest of the four widths whose worst-direction bound is at most .10, else the widest). Plus the section read from
  each code (5-fold logistic regression on test subjects, against 25% chance) and a style audit of the 10-unit codes.
- **Rules (fixed before any run):**
  - S1, the method (S10cb): works if the pipeline succeeds in at least 80% of the 120 triples; fails at 50% or fewer;
    otherwise unresolved.
  - S2, crowding at matched width (S8cb): five seeds only show a large gap, so 0–1 of 5 holding reads "the coarse
    position crowds out the weak factors" (the fixed bank: 5 of 10), and 2 or more reads "no clear crowding".
  - Described: the hold counts; the rule widths (7, or 8 if the section takes a dimension); the section's accuracy from
    the 8- and 10-unit codes; the pick's accuracy; ρ1 by hold at 8 units.
- **Expectation, written before:** S1 works and the rule width is 8 in most codes (the section takes one dimension);
  S8cb holds in 0–2 of 5; the codes read the section at above 90%.
- **Built 27 Nov** (`bank.py --lesion-position sections`: `drawn_voxel`, `section_of`, `SECTION_CENTRES` (23, 27, 32),
  (24, 37, 31), (40, 32, 37), (40, 31, 27), which split the white matter left/right and then front/back; 5 tests in
  `tests/test_bank_sections.py`; `section_check.py`; `panel_check.py pipeline --stage 87`, 2 more tests).
  - The k-means sections held 23–27% of the drawn bank's training subjects.
  - Small-bank check (208 / 32 / 160 subjects, both banks rendered fresh): `zc` identical in every split; section
    shares .19–.34; lesion-centre spread within a section 1.0–1.6 voxels (SD). Not bit for bit outside the lesion,
    as the check was worded: lesion volumes differ only at float rounding (under .0005 voxels on a mean of 87), and
    1–5% of image voxels away from the lesion differ by at most .001 (image SD .18–.42), float16 rounding of each
    scan's normalization, which moves slightly with the lesion. Read as passing.
  - The full bank: `bank_causal_nofield_sections4` → `/data/natalia/synthetic_banks/bank_causal_nofield_sections4`
    (rendered with 14 workers, then `residual_bank.py ... t1_04 flair`).
  - Scripts: `causal/stage87/` (`job.sh UNITS SEED...`, `submit_stage87.sh`, which also copies and checks the bank on
    the cluster, `score_stage87.sh`, `wait_and_score.sh`, which waits for stages 85 and 86 to be scored first).
  - The full bank (12:22): sections .23–.27 of training subjects (.19–.30 in validation and test), `zc` identical to
    the drawn bank's in every split, 6.8 GB. A 40-step smoke run of the 10-unit arm trained and evaluated.
- **Submitted 27 Nov 12:25** as `burden-s87-s10a` (10 units, seeds 56–60), `-s10b` (61–65) and `-s8` (8 units, 56–60);
  the bank was copied to the cluster and checked (every file's size, and the sha256 of four arrays). The watcher
  (`causal/stage87/wait.log`) scores them after stages 85 and 86.
- **Early look (27 Nov 14:55; the 2 of 15 runs then finished; not the verdict).** S10cb s57 and s58 both fail
  narrowly, last .37 / .40. In s57 the weak direction mixes ventricle, thickness and sulcal (worst .49 / .49); in s58
  it is burden (own part .43 / .47; worst .39 / .42). They read the section at .89 / .90 and .86 / .83 (chance .25).
  The scoring path (bundle, detect, `section_check.py`) ran cleanly on this bank.
- **Run:ai's login had expired by 14:48.** The watchers still count finished runs from the logs, but no longer see a
  failed job; `runai login` on `aicheadnode` restores that.
- **Read 28 Nov 00:50 (item 73): S1 fails; S2 reads crowding.** All fifteen runs finished. Outputs in
  `causal/stage87/` (`pipeline.txt`, `detect.txt`, `panel.txt`, `chart_c10_scb_u{6,7,8,9}.txt`, `sections.txt`,
  `style_audit.txt`).

  | rule | result | verdict | expectation |
  |---|---|---|---|
  | S1, S10cb: 80% of 120 triples | 0 of 120 | fails | works: wrong |
  | S2, S8cb: 0–1 of 5 holding | 0 of 5 | the coarse position crowds out the weak factors | 0–2 of 5: right |

  - **S10cb: 4 of 10 wide codes hold** (seeds 56, 60, 61, 63; last .42–.50). Four of the six failures miss narrowly
    (last .37–.43), two clearly (.16–.24). On the main bank 9 of 10 10-unit codes held (stages 82 and 85); on the
    drawn bank 0 of 19 at 12–16 units.
  - **The pick is weaker here.** The top cross-seed score holds in 62 of the 100 triples that contain a holder (a
    random pick: 48); the complete code scores higher in 16 of 24 pairs. The top-scoring code (seed 65, .90) misses
    narrowly (last .38 / .40). ρ1 at 10 units: AUC .82, 16 of 24 pairs.
  - **The width rule reads 8 in 9 of 10 codes** (7 in seed 59, a failure), as expected if the section takes one
    dimension. Bounds by width: 6 units .18–.34, 7 .03–.13, 8 .005–.043, 9 .001–.002.
  - **The 8-unit chart fails in all four complete codes** (last .14–.39), though its bound is .010–.029. Burden's own
    part falls in all four (by .05–.20), sulcal's in one (.64 / .67 → .34 / .34). Every 9-unit chart of a complete
    code holds. Post hoc, not the rule: charting at the rule's width + 1 would have succeeded in 62 of 120 triples
    (52%), limited by the four complete codes.
  - **S8cb: 0 of 5 hold** (last −.02 to .10). The weakest own part is burden's in three (.17–.35) and sulcal's in two
    (.23–.42), as on the drawn bank. ρ1 .57–.71 (no holder to compare).
  - **The section** is read at .79–.92 from the 10-unit codes (mean .86 / .87; complete codes .79–.87, the rest
    .83–.92) and .64–.89 from the 8-unit codes (mean .79 / .79), against chance .25. Expected above .90: wrong.
  - **No code carries style** (gain, bias and noise R² at most .05; the untrained twins' gain .19–.45).
  - **Reading.** A coarse position (one of four sections) still crowds the weak factors out at matched width, and
    complete wide codes become rarer (4 of 10). The method fails at its last step, as in stage 85 but every time: the
    rule counts the section as one dimension, and the chart at the rule's width drops part of burden in every
    complete code, while one unit wider holds. Across stages 82, 85 and 87 the chart at |C| (the section counted as
    one) holds in 7 of 13 complete codes, and at |C| + 1 in 17 of 17.

