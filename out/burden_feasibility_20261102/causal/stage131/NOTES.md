# Stage 131: rules and readings

Moved verbatim from section 6 of `HANDOFF.md` on 10 Dec 2026 (lines 7202–7290 of `HANDOFF_archive_20261210.md`).
Rules are written here before results, as before. A correction is added with its date, the sentence it withdraws is
marked where it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 131: does the recipe trained at 2 mm read thickness or the hippocampus better than at 3 mm? (rules written 4 Dec about 17:29, before its code ran and before any result; stage 130's gate said no gain, and the user chose to train anyway: "let's do training at 2mm")

- **Why.** Stage 130 found the 2 mm image carries no more FreeSurfer thickness or hippocampus than the 3 mm one, by a
  whole-image linear readout. A trained network could still use fine structure that a linear readout of voxels does
  not, so this trains the recipe at 2 mm and asks the codes directly.
- **The runs.** Stage 90 C's recipe (`warm.py` with C's flags, 20 units, 20,000 steps), seeds 42, 1 and 2, on
  `adni/bank_n4_96`: runs `adni_n4_96_codebatch_predict1_c20_20k_j3_s{42,1,2}`.
  - **The one change besides the bank:** `--jitter 3` instead of 2, so the random shift stays at most 6 mm. The
    rotation stays 3 degrees per axis.
  - **What changes with the bank, unavoidably:** the same architecture sees a field 1.5 times smaller in mm, and
    TailCode's 24³ map has 2,320 interior cells of 8 mm, against 624 of 12 mm.
  - The cluster's tracked `warm.py`, the one that trained the 3 mm runs (sha256 69506dc9…, as stage 123 checked).
  - Smoke test on the PC (fake 96³ bank, 60 steps): it runs. On the 3090 it takes 3.34 s per step against 0.77 at
    64³, with 6.5 GB peak GPU memory.
- **The comparison:** stage 90 C's `adni_codebatch_predict1_c20_20k_s{42,1,2}`, the same recipe at 3 mm.
  - Both are exported with the cluster's `stage90/adni_width.py` (as stage 114).
  - Both are scored by stage 105's `adni_anchors.score`, from the copy pinned in stage 130 (0965ed0), with the same
    anchors, manifest and subjects. The two banks hold the same subjects in the same order (stage 130's identity
    check).
  - The cluster has no `panel_check.py`. `score_codes.py` supplies its `LooKernel`, copied unchanged; a test checks it
    equals the PC's to 1e-10.
- **Replica check:** the 3 mm codes must reproduce stage 105's kernel R² (`causal/stage105/score.json`) within .005
  in every same-visit cell. Otherwise nothing is read.
- **Readout:** held-out (validation and test) same-visit subjects, kernel R² (the completeness criterion), per view
  and seed. Δ = the median over seeds at 2 mm − the median at 3 mm. "Apart" means every 2 mm seed is on the same side
  of every 3 mm seed.
- **Rule T, the fine anatomy** (thickness and the hippocampus, adjusted for icv):
  - **Gain:** for thickness or the hippocampus, Δ ≥ .05 in both views, apart (2 mm above) in both views.
  - **Loss:** for thickness or the hippocampus, Δ ≤ −.05 in both views, apart (2 mm below) in both views, and
    neither target gains.
  - **No gain:** for both targets, |Δ| < .03 in both views.
  - Otherwise unresolved.
- **Rule K, the rest** (icv, brain, ventricle, wmh, asymmetry, adjusted):
  - **Keeps:** Δ > −.05 in all ten cells.
  - **Loses:** for some target, Δ ≤ −.10 in both views, apart (2 mm below) in both views.
  - Otherwise unresolved.
- **The seeds:** a seed counts if its run logged DONE after 20,000 steps; the rules need at least 2 of 3 at 2 mm.
- **Described only:**
  - the linear readout;
  - the raw anchors;
  - all subjects;
  - each seed's R²;
  - the recalibrated cross-view top-1 at step 20,000;
  - training time.
  - No untrained twins: the cluster's tools for them need modules it lacks.
- **Expectation** (confidence moderate): rule T no gain, rule K keeps.
  - Stage 130 found no extra thickness or hippocampus in the 2 mm image.
  - Stage 105's 3 mm codes already read thickness at .09–.17 (T1, kernel), close to the whole-image linear .15–.19.
  - A loss on the hippocampus is possible: each unit sees 1.5 times less of the brain.
- **Run:** three Run:ai A100 jobs, one seed each: `burden-s131-s42`, `-s1`, `-s2`.
  - Each job trains its seed, then exports its 2 mm code and the same seed's 3 mm code.
  - The last job to finish (with at least 2 of 3 exported, the others finished or failed) scores all of them.
  - Expected about 10–15 hours per job, run side by side if the GPUs are free.
  - Exports stay on the cluster. Only `score.json` (aggregates) and the jobs' logs come back, checked for subject IDs.
- **Files** (`causal/stage131/`): `job.sh`, `score_codes.py`, `summary.py`, `submit.sh`, `fetch.sh` and tests, with
  `adni_anchors.py` pinned (0965ed0, da8b2c4ebbc8).
- **Ready, 4 Dec about 17:34; not submitted** (recorded 5 Dec 10:38). The rules' and the claim's times first read
  17:45 and 17:40; the files show the code was written from 17:30, so the rules were written about 17:29 (corrected 5 Dec
  10:40).
  - Files: `job.sh` 267c529f24c6, `score_codes.py` e70cf6334aaa, `summary.py` 2187f0d05af6, `submit.sh`
    a1b205ff0a95, `fetch.sh` 0a8f8836bf36.
  - `test_stage131.py` passes (5 tests):
    - the stand-in `LooKernel` equals `panel_check`'s to 1e-10, with the same chosen setting;
    - end to end on toy exports, with no `panel_check` on the path: no subject ID reaches the report, the replica
      check reads 0 against itself and refuses a reference off by .01, and rules T and K read a planted thickness
      gain;
    - the rules' thresholds behave as written;
    - with fakes for training, export and scoring, the jobs end in the order 42, 1 (fails), 2, and the last one
      scores seeds 42 and 2.
  - The smoke test's export ran too: `adni_width.py` (0965ed0) exported the fake 96³ run.
  - `submit.sh` checks the cluster read-only first (`DRY=1` makes only the checks). The user runs it.
- **Submitted by the user, 5 Dec about 15:00** (`fetch.sh`'s first line, 15:00: no phase or step yet). `fetch.sh`
  checks every 15 minutes, for up to 36 hours, and writes `out/summary.txt` once a job has scored.
- **Read 6 Dec 02:38 (`out/summary.txt`; recorded 6 Dec about 20:25). Rule T unresolved, rule K keeps.**
  - All three seeds trained, exported and were scored; training ran 1.15–1.55 s/step on the A100s (about 6–9 hours).
    Recalibrated cross-view top-1 at step 20,000: .978 / .953 / .964 (@32 .997 / .991 / .991).
  - Replica: the 3 mm codes reproduce stage 105 exactly (largest |ΔR²| .0000, kernel and linear).
  - Rule T (kernel, held-out same-visit, T1 | FLAIR): thickness Δ +.015 | +.010; hippocampus Δ −.012 | −.054 (FLAIR
    apart below). Not a gain (thickness moves under .02); not a loss (the hippocampus drops in FLAIR only); not "no
    gain" by the letter, because FLAIR's hippocampus moves more than .03. So unresolved. The expectation (no gain)
    was right in substance: nothing gains, and the one movement is a small FLAIR hippocampus loss
    (.40–.42 → .35–.38).
  - Rule K: keeps (every Δ above −.05; the lowest is FLAIR asymmetry −.015). The expectation (keeps) holds.
  - Described: WMH is the one anchor that rises, Δ +.059 | +.078 (kernel, apart above in both views; linear +.046 |
    +.076; all subjects +.053 | +.078). Raw brain rises +.026 | +.019 (apart above). Everything else moves under .035.
  - Reading: training at 2 mm does not read thickness or the hippocampus better, as stage 130's image check
    predicted. It reads white-matter hyperintensity volume somewhat better (+.06–.08), the one anchor made of small
    structures that 3 mm blurs. 2 mm costs 4× the compute for that.

