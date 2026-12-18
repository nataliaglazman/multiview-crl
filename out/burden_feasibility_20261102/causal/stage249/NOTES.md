# Stage 249: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 249: does stage 240's joined-seed gain exceed what seeds holding one content through differently curved maps would read? Rule J's margin re-derived under a re-encoding null calibrated to C, and stage 240's Δ_J re-read against it (no training, no ADNI data, simulation on the PC only; rules written 17 Dec about 10:43, before this stage's code exists or any of its results; desktop session 772b0187, which ran the 17 Dec audit of a Codex review (scratchpads 73590456, then b1d64926); the user: "write the rules for the new stage 240 check")

- **Why.**
  - Stage 240 read "each seed holds anatomy the others lack". On the 272 held-out subjects, the three C seeds' codes
    side by side (J) read +.030 R² more FreeSurfer anatomy than one seed's code (W), on both tables. That is three
    times rule J's margin (.01).
  - The margin is the 95th percentile of Δ_J under stage 240's null N0. N0's seeds carry the content through a linear
    map (stage 188's `mixing`: each latent on its own orthonormal direction, scaled .6–1.4) plus small curves (.3 times
    the same six squares and products of the leading content). So N0's seeds differ from each other almost linearly.
    N0 never asked what seeds holding the same content in differently curved codes would read.
  - The theory identifies the shared content only up to an invertible map, and that map need not be linear. Two seeds
    of one recipe differing by such a map is the case to expect. The kernel readout is fitted on 982 subjects, so it
    may read more from three differently curved copies of one content than from one copy, with no anatomy added.
  - A Codex review (17 Dec) said that such seeds reproduce C's agreement and pass rule J. The audit's pilot (below)
    agreed on both, but its seeds did not memorise as C's do, so it is not a fair null.
  - **What the answer decides.** Whether stage 240's reading stands. With it: whether joining seeds adds anatomy a
    single seed lacks, or only gives the readout more ways to see the same anatomy; and how to read the agreement
    stages (184–236, 246), whose agreement score counts how alike two seeds' codes are as well as what they share.
- **Known before these rules.**
  - Every stage read by 17 Dec about 10:43, including stage 247's result and stages 246 and 248's rules.
  - **Stage 240's real values**, which this stage re-reads and does not recompute (held-out subjects,
    `causal/stage240/run/score.json`):

    | table | Δ_J | Δ_K | M(W) |
    |---|---|---|---|
    | whole | +.0297 [+.0174, +.0423] | +.0022 [−.0029, +.0090] | .186 |
    | own parts | +.0298 [+.0191, +.0408] | −.0018 [−.0078, +.0038] | .094 |

    The CV replica (stage 220's V100 seeds): Δ_J +.0334 and +.0306, Δ_K −.0010 and −.0061.
  - **Stage 240's nulls** (`causal/stage240/sim/`): N0's Δ_J 95th percentile is .0064 (whole) and .0080 (own); its
    a_new is .549 and its whole_new .877, against C's .658 and .81. N1 at q = 6 averages Δ_J +.0146 and +.0255.
  - **The audit's pilot** (17 Dec 10:12–10:23, simulated data only; script and outputs copied unchanged into `pilot/`,
    see its `README.md`).
    - Its seeds carried the same 20 latent directions (the 8 leading and all 12 anatomy-free ones). Each seed passed
      them, standardized, through its own three-layer coupling flow of strength γ (the flow below, without the rotation
      back). There was no fingerprint and no unit noise.
    - Agreement with identical content, two draws per γ: a_new 1.00 at γ 0, then .99, .97, .95, .89, .74 and .56 at
      γ .25, .5, .75, 1, 1.5 and 2.
    - Four draws at γ 1.75: a_new .62–.67, cross-seed share .86–.88, whole_new .93. Whole table: M(W) .136–.148,
      Δ_J +.021 to +.025, intervals above 0. Own parts: M(W) .054–.079, Δ_J +.009 to +.016.
    - **But its own parts behaved nothing like C's.** A seed's own part (what the other seeds do not predict) agreed
      between its T1 and FLAIR codes as much on new subjects as on training subjects: .70–.72 on both, an own drop of
      −.015 to +.013. C's own parts agree .57–.72 on training subjects and only .13–.23 on new ones. With pure
      re-encoding, the part the other seeds miss is still a function of the content, so both scans show it. C's
      hardly agrees on new subjects, so most of it is not curved content.
    - A seed's code joined with two flows of itself read .010–.012 less than W (the 60 columns dilute the kernel).
- **Terms.** As stage 240: W, S (the part the other two seeds predict), O = W − S, J, J20, M, Δ_K = M(S) − M(W),
  Δ_J = M(J) − M(W), the K′ readout, the 272 held-out subjects, stage 181's 1,000 resamples, and the two tables
  (FreeSurfer's whole table and the measures' own parts at k = 5). Also:
  - **a_new** (stage 219): how much of one seed's code another seed's code predicts through K′, every whitened
    direction counted once, cross-fitted within the 431 new subjects, the two views averaged, the median over ordered
    seed pairs. C: .658.
  - **Cross-seed share** (stage 188): the share of a seed's code that the other two seeds' codes predict, weighted by
    variance, fitted on the 1,121 training subjects. C: .86–.88.
  - **Own-part agreement** (stage 188): how much a seed's T1 own part predicts its FLAIR own part, on the new subjects
    and on sets of training subjects of the same size. **Own drop** = training minus new. C: .57–.72 and .13–.23.
  - **A seed's flow:** a smooth invertible map of the carried directions.
    - The directions are divided by their SD over the training subjects.
    - Then three layers. Each layer applies a random rotation Q (QR of a Gaussian matrix); shifts the second half of
      the coordinates by γ · tanh(a W1 + b1) W2 of the first half a (W1 entries of variance 1 / half, b1 of SD .5, 16
      hidden units, W2 entries of variance 1 / 16); then applies Q's inverse.
    - The result is multiplied back by the SDs.
    - Each layer is undone by subtracting the same shift, so the map is one-to-one for every γ. At γ = 0 it is the
      identity. γ sets how curved the map is.
  - **N0R, the re-encoding null.** Stage 240's generator (`noise240.generate`) with two changes.
    - Every seed carries the same 14 directions: the 8 leading and 6 of the 12 anatomy-free ones, drawn once per draw.
      (N0 draws the 6 for each seed.)
    - Each view's carried directions pass through the seed's own flow before the seed's mixing.
    - Everything else is N0's: the curves, the memorised fingerprint (shared by the views on training subjects, fresh
      in each view on new subjects), unit noise, view noise, the 253 measures and the image. No seed holds anything
      the others lack except its fingerprint and its noise, so no seed-specific direction carries anatomy.
    - The flows and the shared directions come from their own random stream (seeded [249, draw, q]), and the main
      stream runs as N0's. So with γ = 0 and per-seed directions a draw equals N0's draw exactly (gate G1), and N0R's
      subjects, measures and image equal N0's draw for draw.
  - **N1R, seed-specific anatomy at N0R's setting:** stage 240's N1 at q = 6 (each seed's 6 further directions are 6
    of the 12 finer, anatomical ones, drawn for each seed) with N0R's flows and calibrated setting. Its main stream
    runs as N1's.
- **Calibration** (before any Δ_J is computed: the sweeps build W, S and the image only, never J).
  - **Targets**, from `noise240.REALISM` and stage 240's result, each with a tolerance:
    - a_new .658 (±.03) and cross-seed share .87 (±.03);
    - own-part agreement on training subjects in .54–.75 and on new subjects in .10–.26 (C's seeds' ranges widened by
      .03);
    - M(W) on the held-out subjects .186 (±.015) on the whole table and .0935 (±.01) on own parts;
    - readable measures 192 (±48) and 37 (±10);
    - Δ_K on the held-out subjects +.002 (±.01) on the whole table and −.002 (±.01) on own parts.
    - Described, not targets: whole_train, whole_new, s, w and s / w. Δ_J is read within each view, so these
      cross-view numbers do not enter it.
  - **Step 1, codes** (two draws per setting, draws 500 and 501). γ ∈ {0, .25, .5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5}
    × fingerprint scale ∈ {.09, .18, .27, .36} × unit noise ∈ {.05, .10, .15}: 120 settings. A setting passes when
    the mean of its two draws meets the four code targets.
  - **Step 2, measures** (two draws, 502 and 503). For the settings that pass step 1 (if more than six, the six with
    the largest γ, ties by the distance D below), the measures' noise SDs (`m_noise_lo`, `m_noise_hi`) are scaled by
    κ ∈ {1, .85, .7, .55, .4}. A (setting, κ) pair passes when its mean meets every target.
  - **N0R's setting is the passing pair with the largest γ** (ties: the smallest D). Of the nulls that reproduce C, it
    gives curved re-encoding the most room, so "stands" has to beat the hardest of them.
  - **Confirmation:** the chosen pair on four fresh draws (504–507). If it misses a target there, the next passing pair
    down is taken and confirmed the same way.
  - **If no pair passes:** the pair nearest by D = the sum over the targets of ((mean − target) / tolerance)², where a
    range counts its distance to the nearer end. The reading then carries "with an uncalibrated null" and names the
    targets it misses.
  - The calibration's numbers go in this file before any full draw runs.
- **The margin.** 200 draws of N0R at the chosen pair in full mode (stage 240's statistic, `core240.anatomy`, with W,
  S, J and J20), draws 0–199. **m_J′** is the 95th percentile of Δ_J on the held-out subjects, per table, and at
  least stage 240's .01. m_J20′ is the same for J20.
- **Checks** (recorded before rule J′ is read).
  - **Power:** N1R, 100 draws (0–99). Rule J at m_J′ must read "adds" in at least 80% of draws on a table. Below 80%,
    a "not shown" on that table reads as unresolved (below).
  - **Dilution (stage 240's gate S_J, described):** the share of N0R's draws with M(J) ≥ M(J20) − .02, per table. C
    passed and so did every N0 draw. Below 90% on a table, the reading there adds "the null's joined code dilutes
    where C's did not".
- **Gates** (if either fails, nothing is read).
  - **G1 (the generator):** with γ = 0 and per-seed directions, `noise249` reproduces `noise240`'s N0 draws 0–2
    exactly: the codes, the measures, the image, and the realism and anatomy numbers.
  - **G2 (the statistic):** `core240.py`, `memorisation.py`, `seed_stability.py` and `noise240.py` are imported from
    `causal/stage240/` unchanged, their hashes recorded, so the margin is computed as stage 240's was.
- **Rule J′ (does the real gain exceed what curved re-encoding of one content reads?)** Per table, stage 240's
  held-out Δ_J against m_J′.
  - **Stands:** Δ_J ≥ m_J′ and the interval's lower end above 0.
  - **Not shown:** Δ_J < m_J′.
  - The real Δ_J and its interval are already known (lower ends +.017 and +.019), so the rule turns on m_J′ alone.
    That is why the null's calibration is fixed here, and kept blind to Δ_J.
- **Reading, per table (fixed before results).**
  - **Stands:** stage 240's reading stands on that table. Three seeds read more than any null that reproduces C with no
    seed-specific anatomy, curved re-encoding included.
  - **Not shown, with power:** stage 240's reading is withdrawn on that table. It is replaced by: "the seeds joined
    read more, as differently curved copies of one content would; whether each seed holds anatomy the others lack is
    not shown". Stage 240's row and notes are marked where they stand, with the user's OK.
  - **Not shown, power below 80%:** unresolved. At C's levels the null leaves no room to see seed-specific anatomy of
    N1's size.
  - With an uncalibrated null, each reading names the targets it misses.
- **Expectation (low confidence, fixed before results): both tables stand.** C's own parts barely agree across the
  views on new subjects. So most of what the other seeds miss is noise on new subjects, not curved content, and that
  caps γ well below the pilot's 1.75; the pilot's +.02 should shrink. Against that, matching C's M(W), which is above
  the pilot's, raises Δ_J. The whole table should be the closer call.
- **Plain explanations, named before the results.**
  - **The flow family:** this is one family of smooth invertible maps. Another family could read a different Δ_J at
    the same targets. Named, not tested.
  - **Few calibration draws:** two draws per setting can let a setting pass by chance. The confirmation step guards
    the chosen one.
  - **Noise or curves:** fingerprints and unit noise lower a_new as curved maps do. The sweep lets either carry it;
    own-part agreement on new subjects tells them apart.
  - **Scale:** Δ_J grows with M(W) (the pilot read lower M(W) and lower Δ_J). Hence the M targets.
  - **A wider real interval:** the real interval (about ±.012) is wider than the null's (about ±.003–.006), because
    the real seeds were trained apart. As in stage 240, the rule turns on the point and the margin.
- **Described.**
  - N0R's and N1R's realism and anatomy numbers against C's, for every target, and Δ_K's 2.5–97.5 percentile range
    under N0R against the real values.
  - At N0R's chosen γ, a_new with no fingerprint and no unit noise (curved maps alone, four draws, codes only): how
    much of C's disagreement the curves can carry while the null still matches C.
  - After the reading: Δ_J at the other passing pairs (20 draws each), to show how the margin depends on the choice
    of pair.
  - s / w under N0R. If it is within .05 of C's .768, stage 219's "real shared content the others lack" (s / w .77)
    is also within what curved re-encoding reads (described; stage 219 is not re-read here).
- **Where it runs.** The PC only, on simulated data. No ADNI data, no cluster job, no Run:ai submission. At most 8
  workers with one thread each, fewer while other sessions' simulations run, pinned with `taskset` to free CPUs.
  About 6–7 hours: calibration about an hour, the 300 full draws about 4–5 hours, the described draws the rest.
- **Files.** This file, and `pilot/` (the audit's script and outputs, unchanged copies). Built after these rules:
  `noise249.py` (the flows, N0R and N1R, the sweeps and the margin, importing stage 240's modules),
  `run_noise249.sh` (phases calib, margin, rules, described; margin refuses to start until the calibration's numbers
  are in this file), and `test_noise249.py` (gates G1 and G2, each flow undone by its inverse, the shared directions,
  and N0R keeping N0's subjects, measures and image). Outputs go in `sim/`, gate results in `gates.json`.
- **Implementation notes (17 Dec 11:11, written with the code and before any calibration or margin result).** Choices
  the rules leave open, fixed here:
  - **The flow's scale:** each carried direction is divided by its SD in the noiseless latents over the training
    subjects. So a seed's flow is one map, applied to both views' readings.
  - **Common draws:** the flows' parameters are drawn at every γ (γ = 0 skips them), and every setting uses the same
    draw indices. So settings differ only in γ, the fingerprint, unit noise and κ, never in the subjects or the maps'
    directions.
  - **κ in step 2:** each draw's codes are generated once. The main random stream is restored before each κ's
    measures, so a draw's five κ cells share their subjects, codes, readout rows and measure loadings, and differ only
    in the measures' noise SDs.
  - **D on a range target:** the distance to the range's nearer end, in units of .03 (the amount each range was
    widened).
  - **If no setting passes step 1:** step 2 takes the six settings nearest by D on the four code targets.
  - **If every passing pair misses on its confirmation draws:** the null is uncalibrated. Of the pairs tried, the one
    with the smallest D on its confirmation draws is used.
  - **If no pair passes step 2:** the nearest pair by D is used, and it is described on the four confirmation draws.
  - **Rule J′ with Δ_J ≥ m_J′ but a lower end ≤ 0** reads "unresolved". It cannot happen with stage 240's intervals.
  - **The power check** reads Δ_J at m_J′ through `core240.verdict_j`, as rule J′ does, without stage 240's switch to
    J20.
  - **Described as well:** the CV replica's held-out Δ_J against m_J′.
  - **Draw indices:** curves alone at the chosen γ use draws 508–511; the other passing pairs use draws 0–19.
  - **G1 in full:** stage 240's N0 draws 0–2, stored in `causal/stage240/sim/n0.json`, ~~must match with no difference
    at all, in every realism and anatomy number~~ (withdrawn by correction 1 below).
- **Correction 1 (17 Dec 11:17, after G1's result, before any calibration or margin result).** G1 in full failed as
  written, on round-off alone. The generated codes, measures and image are bitwise identical to `noise240`'s for N0
  draws 0–2, and for N1 at q = 6 (`test_g1_arrays`). But the realism and anatomy numbers, scored by stage 240's
  unchanged modules, differ from `n0.json`'s by at most 1.0e-15 (draw 0: s / w 1.0e-15, own Δ_K's upper end
  1.0e-15; draws 1–2: 6e-16 or less). That is last-bit floating-point round-off in the scorer; stage 240's own gates
  allowed about 1e-7. Zero difference was my wording in the implementation notes, not the rules', whose "exactly"
  is now read as: the arrays bitwise, the scores within 1e-12. G1 passes on that reading (`gates.json`, re-read from
  the recorded differences, no re-run). The chained start (`sim/after_g1.sh`) had refused the calibration at 11:16,
  as designed. Nothing else changes.
- **Calibration result (17 Dec, run 11:17–12:23 as written, `sim/calibration.json`; J never built; written 12:56,
  before any full draw).** No pair passed, so N0R takes the written fallback, the nearest pair by D on step 2: γ .75,
  fingerprint .18, unit noise .05, κ 1 (`g0.75_fp0.18_n0.05_k1`, D 7.4). **Every reading therefore carries "with an
  uncalibrated null".**
  - **Its misses.** On its step-2 draws: a_new .603 (target .628–.688) and M(W) on the whole table .163 (.171–.201).
    On its four confirmation draws it also misses own_new (.095, target ≥ .10) and M(W) on own parts (.077, target
    ≥ .0835). The confirmation means: a_new .584, cross-seed share .888, own-part agreement .580 on training subjects
    and .095 on new ones, M(W) .170 / .077, readable 158 / 39, Δ_K +.007 / +.006 (C: +.002 / −.002).
  - **Step 1: no setting met all four code targets.** Of 120 settings, a_new was met by 5, the cross-seed share by
    19, own_train by 39 and own_new by 38. Along γ (fingerprint .18, noise .05), a_new and own_new move apart:

    | γ | a_new (.628–.688) | own_new (.10–.26) |
    |---|---|---|
    | .25 | .658 | .017 |
    | .5 | .633 | .037 |
    | .75 | .601 | .088 |
    | 1 | .564 | .156 |

    Curving enough to give C's own-part agreement on new subjects makes the seeds agree less than C's do. A smaller
    fingerprint keeps a_new up but drops own_train below .54 (fingerprint .09, γ 1: a_new .63, own_new .25,
    own_train .44). More unit noise lowers everything.
  - **Step 2** took the six settings nearest by D, under the implementation note, since none passed. At κ 1 the
    curved codes read less anatomy than C's (M(W) whole .156–.175, C .186). κ .85 lifts M(W) whole to .181–.202,
    but the own table's readable count jumps from 42 to 78 (C 37). So relative to what the image reads, the curved
    codes read less anatomy than C's codes do.
  - **A declared probe, after the calibration, before any margin result** (codes only, `sim/probe_lownoise.*`).
    The written grid's unit noise started at stage 240's .05 and only went up, because the rules assumed the fit
    would need more noise; the misses point to less. Just below it (noise .025 and 0, fingerprint .135, γ .75 and
    1), a_new, own_train and own_new can be met together: at γ .75 and noise .025, .673, .725 and .207. But the
    cross-seed share then rises to .92–.94 (C .86–.88). Extending the grid moves the miss instead of removing it,
    so the written fallback stands and the grid is not extended.
  - **Described, not a rule:** within this family, no setting reproduces C's mix of seed agreement (a_new .658),
    the other seeds predicting about .87 of each code, and own parts that both scans show on new subjects (.13–.23).
    Stage 240's N0 does not either: its a_new is .549.
- **Described, added before any margin result: how much the reading depends on the calibration miss.** These replace
  "Δ_J at the other passing pairs", since none passed. 20 full draws (0–19) at each of three near-miss settings:
  - γ .5, fingerprint .18, noise .05, κ 1: meets a_new and the cross-seed share; own_new .04.
  - γ 1, fingerprint .18, noise .05, κ 1: meets own_new; a_new .56.
  - γ .75, fingerprint .135, noise .025, κ 1 (the probe's): meets every code target but the cross-seed share
    (.93); its anatomy numbers are not calibrated.

  For each, and for N0R's 200 draws: Δ_J's mean, largest value and 95th percentile per table, and whether stage
  240's real Δ_J lies above that 95th percentile (`sim/near.json`). If the real Δ_J lies on the same side of all
  four, the reading adds "at every near-miss setting"; if not, it names the settings that disagree. Twenty draws
  give only a rough 95th percentile, so this is described and never changes rule J′.
- **Reading (17 Dec, written 16:55; chain ran 12:56–16:51 as written, `sim/rules.json`, `sim/near.json`,
  `sim/curves_alone.json`, `sim/chain.log`; gates pass; N0R 200 draws, N1R 100).**
  - **Rule J′, whole table: stands.** Δ_J +.0297 [+.0174, +.0423] against m_J′ .0161 (N0R Δ_J mean .0131, 95th
    percentile .0161, largest .0180). Power: N1R reads "adds" at m_J′ in 100% of draws (N1R Δ_J mean .0224).
  - **Rule J′, own table: stands.** Δ_J +.0298 [+.0191, +.0408] against m_J′ .0143 (N0R mean .0097). Power 99% (N1R
    mean .0301).
  - **Reading (as fixed):** stage 240's reading stands on both tables. Three seeds read more than any null that
    reproduces C with no seed-specific anatomy, curved re-encoding included; **with an uncalibrated null** (misses
    a_new and M(W) whole on its step-2 draws; a_new, own_new, M(W) whole and M(W) own on its confirmation draws).
    The expectation (both stand) held. Dilution (described): every N0R draw passes stage 240's gate S_J.
  - **At every near-miss setting (described):** the real Δ_J lies above the 95th percentile at all four. Whole /
    own 95th percentiles: γ .5 .0116 / .0120; γ .75 (chosen) .0161 / .0143; probe setting .0136 / .0132; γ 1 .0221 /
    .0176. The margin rises with the curve. At γ 1 (a_new .548, below C's .658, so curved past C) the whole-table
    margin is three-quarters of the real point and above the real interval's lower end (.0174). So the whole
    table's verdict holds only while the null is no more curved than C's seed agreement allows; the own table has
    more room.
  - **Curves alone (described):** at γ .75 with no fingerprint and no unit noise, a_new .90–.93 and own parts agree
    .80–.82 across the views on new subjects (4 draws). The curves carry about a fifth of C's disagreement
    (1 − a_new .08 of C's .34); fingerprint and noise carry the rest.
  - **Realism (described):** N0R's own parts agree .11 across the views on new subjects (C .13–.23, at the low edge),
    a_new .59 (C .66), M(W) whole .174 (C .186), own .087 (C .094), readable 162 / 40 (C 192 / 37 to 40).
  - **Δ_K (described):** the real Δ_K (whole +.002, own −.002) lies below N0R's 2.5th percentile (+.0047, +.0013).
    C's shared part gains less over the whole code than the null's does.
  - **s / w (described):** N0R's .841 is more than .05 from C's .768, so stage 219's .77 is not within what this
    null's curved re-encoding reads (N1R .713). Stage 219 is not re-read here.
  - **What this does and does not say.** In this flow family, curved copies of one content read Δ_J up to about
    .016 at C's levels, about half the real +.030. The real gain is above that, so re-encoding alone, as modelled
    here, does not explain it. Still open:
    - the flow family (one family; named, not tested);
    - the null's misses (uncalibrated);
    - and what the extra content is. It may be anatomy, or it may be scan-specific content such as scanner or
      site. C's own parts agree only .13–.23 across the views on new subjects (stage 188), so they are mostly
      specific to each scan; and stage 240's FreeSurfer targets are adjusted for log ICV
      only, not for acquisition (corrected 17:10: first written as "adjusted outside the readout's folds"; that is
      stage 156's regional scorer, the audit's item 4), so a code that carries the scanner can read FreeSurfer's own
      scanner shifts as anatomy. Stage 255, a scanner-content check, asks this. (Stage 255, read 17 Dec 19:45: with the acquisition labels removed inside each fold, Δ_J reads +.023 (whole) and +.026 (own), still above this stage's margins.)
- **Status:** rules written 17 Dec about 10:43; code built 11:11; G1 passes after correction 1; calibration done
  12:23 (uncalibrated fallback); margin, power and described draws 12:56–16:51; read 16:55: rule J′ stands on both
  tables, with an uncalibrated null.
