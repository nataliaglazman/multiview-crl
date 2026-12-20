# Stage 271: rules and readings

Rules are written here before results. A correction is added with its date, the sentence it withdraws is marked where
it stands, and the stage's row in section 8 of `HANDOFF.md` changes with it.

### Stage 271: do small heads trained between two parcels' frozen codes recover what the two parcels share (Yao et al.'s intersection)? (no encoder training; heads and reads on the PC; claimed 19 Dec 14:53 by desktop session a2ff1eda; rules written 19 Dec 16:05, before any head was trained on a bank input and before any intersection was read on the bank; the user: "can you implement this from codex", on a pasted Codex recommendation)

- **Why.** Codex's recommendation (pasted by the user, 19 Dec) is to keep the regional approach but find sub-blocks as
  what pairs of regions share. Yao et al. (ICLR 2024) show that the intersection of two identified blocks is itself
  identified by contrastive learning between them, also when the latents are causally related. Taking one block's own
  part away (the complement) needs independence, which causally related anatomy lacks. Codex's immediate experiment:
  freeze the synthetic regional encoders (stage 171's) and train small contrastive heads between region pairs. Each
  learned intersection should keep every factor both regions share and leave out each region's own. It should also
  agree across seeds, work at ADNI's number of people and survive a non-linear remixing of the codes. The known
  intersection widths are the control.
- **Terms.** For a pair of parcels (i, j): **S**, the factors both parcels hold; **U**, the factors one holds and the
  other does not. **w_k** (k in S) = z_k minus its prediction from the other factors of S: the part of k the other
  shared factors do not explain. The exact intersection z_S reads it fully, and a code without k reads nothing.
  **r_k** (k in U) = z_k minus its prediction from all of S: the part of k the shared factors do not explain. Any
  function of z_S reads it at zero, so this accounts for the causal links. Predictions are kernel ridge
  (crop_gate's grid, cv=3) fitted on the 2,000 training subjects' true factors and applied to the test subjects.
- **Known before the rules** (19 Dec 14:55–16:01; files in `causal/stage271/known/`; no head was trained on a bank
  input):
  1. **Codex's 120-pair table is right for the scans.** It is stage 151's step A: each parcel's scan voxels, 64
     components, a factor's unique part at least .10 in both views. Global (brain, lr) 7 pairs, + thickness + sulcal 84,
     + temporal 7, + thickness + sulcal + temporal 21, + burden 1. 78 of the 120 pairs have a factor only one parcel
     shows. Ventricle shows in g09 alone, so no pair can share it.
  2. **Stage 171's blocks hold more than their parcels' scans show** (`code_reads.json`: all 16 blocks, 2 views, 5
     seeds, stage 145's C1 readout). Every block but g09's holds brain, thickness, temporal, lr and sulcal. The lower
     view, median over seeds, reads them at .24–.95, temporal at .48–.81, even in the eight parcels whose scans show
     none. g09 holds brain .44, ventricle .62, burden .50, thickness .31 and sulcal .17; g10 adds burden (.54).
     - **The cause** (`residual_leak.json`): the encoders see only their parcel's voxels. But their second input
       channel, the normative residual, is the scan minus 16 whole-brain principal components after whole-brain
       z-scoring, so each parcel's residual carries whole-brain scores. In g01, g04 and g13, 64 components of the scan
       read temporal's unique part at .00–.01, and of the residual at .43–.48 (thickness .18–.23 → .46–.51; burden
       stays 0).
     - **So on these codes** most pairs share the same five factors and have nothing to leave out: 92 of 120 in
       seeds 166, 168, 169, 170 and 79 in seed 167. The pairs with a one-parcel factor are those with g09 or g10.
  3. **The null at the real numbers** (`null.json`): the exact intersection z_S, read with this stage's targets,
     keeps every shared factor at .9993 or more. It reads the one-parcel factors at .009 or less (median −.013).
  4. **Leak power** (`leak.json`): one added unit carrying a one-parcel factor plus noise reads its target at .10 or
     more in 0% of the 78 pairs at signal-to-noise .25, 28% at .5, 99% at 1 and 100% at 2. So the exclusion line
     catches a leak of about half a factor's variance, not a trace.
  5. **The reader** `core271.kernel_r2_multi` equals `crop_gate.kernel_r2` to 4e-13 (g09's block) and 1e-14 (made-up
     data), about 8 times faster for 7 targets.
  6. **Gate E passes** (`inputs/gate_e.json`): the new export's test codes equal stage 171's exports exactly, in all
     five seeds.
  7. **The heads on a made-up causal model** (`toy*.json`; six factors, six regions, not the bank's):
     - **Heads trained with the recipe's InfoNCE alone recover 0–1 of 15 pairs.** They keep the shared factors but
       leak each region's own (worst leak, median over pairs, .44–.55; .22 with the causal links cut).
     - **It is not memorisation.** The loss on fresh subjects tracks the fitting loss up to the batch-size offset.
       Noise, weight decay, smaller heads and minibatches do not help, and the leak grows with training.
     - **An explicit alignment term recovers most pairs.** The term is λ × the mean squared difference of the two
       sides' standardized codes: Yao et al.'s alignment certificate, made explicit. With it the heads recover 12–13
       of 15 pairs at λ 10–100 on near-linear inputs (flow γ 1, linear R² .94) and 13–14 at λ 10 on curved ones
       (γ 3, linear R² .63). At λ 100 on curved inputs they recover 12, at λ 1,000 10–11.
     - **The width matters.** At |S| + 3 the heads leak again (1–5 of 15).
     - **Linear CCA** at |S| recovers 15 of 15 on near-linear inputs and 12 of 15 on curved ones. Barlow Twins at |S|
       recovers 11–12, missing factors.
  8. **Stage 160's gates failed.** It used learned gates over crop pairs, and every unit stayed on in every crop.
     Here there are no gates: one head pair per parcel pair, its width given.
- **Inputs** (per parcel, two views, the 2,000 training subjects for fitting and the 1,000 test subjects for reading):
  - **O, the oracle (the gate).** Each parcel's step A set of the bank's true factors (Codex's table), standardized,
    padded to 8 coordinates, a random rotation and stage 249's coupling flow at γ 2 (linear R² about .8). Then two
    views with independent noise .1 per unit, standardized per view on the training subjects. Draws are seeded 271
    (`noise271.oracle_inputs`).
  - **C, stage 171's codes.** Each parcel's 8-unit block per view (the untied runs at 40,000 steps, seeds 166–170;
    `inputs/codes_s{seed}.npz`), standardized per parcel, view and unit on the training subjects.
  - **P, the parcels' scan components.** Stage 151's step A features: each parcel's scan voxels, with no residual
    channel, on the training subjects' 64 principal components, per view. They are standardized per unit on the
    training subjects. These see only their parcel, so Codex's table holds for them. Gate F: the test components
    equal stage 151's `features.npz` to 1e-6.
- **Truth per pair** (labels only score):
  - O: step A's sets exactly. Every factor is in or out.
  - C: each block's own reads in that seed (`known/code_reads.json`). A factor is **in** when both views read its
    unique part at .13 or more, **out** when both read below .07, and **borderline** otherwise.
  - P: step A's reads (`step_a.json`, the same features and readout), with the same band.
  - S = in both parcels; U = in one and out of the other. Borderline factors are neither required nor forbidden. A
    pair with S empty is not readable; it is counted.
  - Known shapes: O is Codex's 84 / 21 / 7 / 7 / 1. P has g09's temporal borderline, so its 7 "+ temporal" pairs
    read as global (14). Both have 78 pairs with U. C has every pair readable, and 28 pairs with U (41 in seed 167).
- **Methods** (one per pair, i < j in parcel order; side A on parcel i, side B on parcel j; the two sides always see
  different modalities, drawn per subject and step, so nothing one scan adds is shared):
  - **H, the heads (primary).** Per side an MLP (in → 128 → 128 → d, SiLU), with d = |S| + 1 (matched width under
    the cosine, the study's rule).
    - The loss is the recipe's InfoNCE plus 10 × the mean squared difference of the two sides' per-batch-standardized
      codes. InfoNCE here means temperature .1, cosine on codes standardized per batch, both directions.
    - Training: full batch (every fitting subject every step), Adam at 1e-3, 3,000 steps, head seeds 0, 1 and 2
      (`heads271.py`). The settings are fixed from the toy (item 7) and not changed after.
  - **L, linear CCA at |S|** (the plain explanation: the intersection is linear in the inputs). It is fitted on the
    cross-modal fitting rows, both assignments stacked. Side A's projection is applied to parcel i's inputs, side B's
    to parcel j's.
  - **I, InfoNCE alone** (described). H without the alignment term, head seed 0.
- **Reads** (the 1,000 test subjects; stage 145's C1 readout, `core271.kernel_r2_multi`):
  - Each pair has four codes: side A on parcel i's T1 and FLAIR inputs, side B on parcel j's. Each code reads w_k for
    k in S and r_k for k in U.
  - **m_k**, the inputs' weakest read of w_k: parcels i and j, both views, as the method sees them.
  - **Kept:** all four codes read w_k at .70 m_k or more. **Excluded:** all four read r_k below .10, stage 151's line.
  - **Recovered in a head seed:** every k in S kept and every k in U excluded. For H, a pair is recovered when that
    holds in at least 2 of 3 head seeds; for L, directly.
- **Gate G271 (O, run first and alone), per method (H, L):** recovered in at least 96 of the 120 pairs (stage 151's
  ceiling share, 80%): **the method passes its ceiling**. Otherwise **it fails its ceiling**: it is not read on C or P,
  and the stage gives a diagnosis. No tuning, no second version.
- **Rule R271 (C, Codex's immediate experiment), per method that passes G271:**
  - Per encoder seed, two shares: **a_all**, recovered among the readable pairs, and **a_U**, recovered among the
    readable pairs with U not empty.
  - Both at least .80 in at least 4 of 5 seeds: **the method recovers the codes' intersections**.
  - Either at most .50 in at least 4 of 5 seeds: **it does not**.
  - Otherwise **unresolved**.
- **Rule R271p (P, Codex's table on the scans), per method that passes G271:** a_all and a_U, both at least .80:
  **the method recovers the scans' intersections**. Either at most .50: **it does not**. Otherwise **unresolved**.
- **Rule R271n (ADNI's number of people), per method that passes G271:** C with the method fitted on 1,121 training
  subjects (a fixed draw, seed 271; inputs standardized as in C), the same truth and reads.
  - Per seed, Δ_all and Δ_U are the shares at 1,121 minus those at 2,000.
  - Both at least −.10 in at least 4 of 5 seeds: **holds at ADNI's number of people**.
  - Either at most −.20 in at least 4 of 5 seeds: **does not**.
  - Otherwise unresolved.
- **Rule R271m (non-linear remixing), per method that passes G271:** each parcel's standardized C block is passed
  through its own stage 249 flow (γ 3, linear R² about .63; the same map for both views and splits; seeded 271 plus
  the parcel's number), then re-standardized and the method refitted. The truth is C's, and m_k is read on the
  remixed inputs. Δ as R271n: **survives remixing**, **does not**, or unresolved.
- R271n and R271m are quoted with R271's verdict: a small Δ from a low share means little.
- **Described:**
  - I (InfoNCE alone) on O and C;
  - the untrained heads (the floor) on O and C;
  - missed and leaking counts per pair kind and factor (O and P: Codex's kinds; C: pairs with g09, with g10, others);
  - the exclusion reads' spread, including how many pairs a .05 line would fail;
  - label-free agreement: head seed 1's code (side A, T1) read from head seed 0's, mean and worst unit, and the same
    pair across encoder seeds 166 and 167;
  - the losses.
- **Expectation** (before any result):
  - G271: H passes (confidence moderate: the toy's 13–14 of 15 is 87–93%, near the line). L passes narrowly at γ 2
    (low).
  - R271 (H): unresolved. a_all is high because most pairs need only completeness; a_U is lower, from burden near g10
    and the factors g09 lacks.
  - R271p: does not (64 scan components carry style and noise; low).
  - R271n: holds.
  - R271m: H survives; L does not.
- **Amendment 1 (19 Dec 16:06, before any result): gate F's tolerance.** Its 1e-6 was meant as rounding, but it was
  written as absolute, and the components are float32 products with values up to about 53. The largest difference is
  6.6e-6 absolute, 1.6e-7 relative (g13 T1; BLAS order), and reads of two parcels' components equal step A's to 1e-8.
  So gate F is read relative to the largest value, at 1e-6, and passes (`inputs/gate_f.json`).
- **Run:** on the PC: the heads on the GPU, the reads on 12 CPU workers with one thread each (`run271.py`), one stage
  at a time. Order: G271 first and alone, then C, P, n and m for the methods that pass. About 4–5 h of GPU in all.
  Synthetic only. Using pairwise intersections on ADNI codes would need its own rules and the user's OK.

## Readings

- **Gate G271 (19 Dec 16:48; `run/rules_gate.txt`, records `run/O_*.json`):**
  - **H passes its ceiling: 111 of 120 pairs recovered** in at least 2 of 3 head seeds (per seed 111, 110 and 108).
    - Eight of the nine failures pair parcel g02 with another parcel (g03, g05, g06, g07, g08, g10, g13, g15). Each
      keeps too little thickness: .25–.44 against the .38 it needs (.70 × .548, g02's own input read of thickness).
    - The ninth, g09 with g13, leaks thickness at .13–.15 in 2 of 3 head seeds.
    - Exclusion reads (the largest of the four codes, per one-parcel factor; head seed 0): median −.002, 90th
      percentile .027, largest .18. 6% are at .05 or more, 3% at .10 or more. With a .05 line H would recover 107
      of 120 (L 49).
  - **L fails its ceiling: 92 of 120.** By the rule it is not read on C, P, n or m.
    - **Diagnosis.** All 28 failed pairs share brain, thickness, lr and sulcal. 22 leak the factor one parcel holds
      alone, just over the line: temporal in 19 pairs, burden in 4, reads .10–.16. The other 6 miss thickness or
      brain (.13–.69 of m). L also keeps less than H: its weakest read over m has median .94 (H .99).
    - Each oracle input is a rotation and a curving flow of its parcel's factors, so the flow bends the shared
      factors together with the parcel's own. A linear map can undo the rotation but not the bend: what it takes
      from a parcel holding temporal brings some temporal with it. The heads' non-linear map does not.
    - So the plain explanation, that the intersection is linear in the inputs, does not hold on curved inputs
      (γ 2), and the heads earn their place over CCA. The expectation said L would pass narrowly: wrong.
  - Described: I (InfoNCE alone) recovers 72 of 120. It keeps the shared factors but leaks: exclusion reads have
    median .12, and 57% are at .10 or more, as on the toy. The untrained heads (the floor) recover 10 of 120.
  - Run: 38 minutes on the PC. Then C (H, I, F), P, n and m (H) were started at 16:52 as `run_rest.sh`.
- **R271, Codex's immediate experiment (19 Dec 19:45; records `run/C*_H_s*.json`): the heads do not recover the
  codes' intersections.**
  - a_all / a_U per encoder seed: 166 .575 / .071 (28 pairs have a one-parcel factor), 167 .592 / .585 (41), 168
    .550 / .250 (28), 169 .650 / .321 (28), 170 .550 / .500 (28).
    - a_all is between .50 and .80 in every seed. a_U is at most .50 in 4 of 5 seeds, so the rule reads "does not".
    - Seed 170's a_U is exactly on the line, 14 of 28 pairs. One more recovered pair there would make the verdict
      unresolved.
  - Where the heads fail (a pair counts as recovered in at least 2 of 3 head seeds):
    - **Pairs without g09 or g10** (91; nothing to leave out in four seeds): 51–68 recovered. The failures miss
      sulcal (25–39 pairs; temporal in up to 7).
      - Sulcal's part the other shared factors do not explain is weak in the blocks; most of sulcal is explained by
        temporal, its cause. The inputs' weakest read of it has median .43–.57 and goes down to .19.
      - The heads keep a median .76–.82 of that, under .70 in many pairs.
    - **Pairs with g09** (15): 0–3 recovered. The codes leak g09's ventricle (12–14 pairs) and burden (1–13).
      - Exclusion reads (head seed 0): median .08–.16, and 38–64% are at .10 or more. On the oracle the median was
        −.002 and 3% were at .10 or more.
    - **Pairs with g10** (14): 0, 14, 7, 9 and 13 recovered in seeds 166–170. The failures miss sulcal.
  - Post hoc, described (`posthoc/`; seed 166, head seed 0). The g09 leak is g09's own content, not something the
    truth mislabels:
    - **Not the borderline factors.** Only side A's T1 codes were saved; g09 is side A in its pairs with g11–g15.
      There the code reads ventricle and burden at .09–.12 given S. Given S plus the factors borderline in either
      parcel (temporal and lr), it reads .08–.11 (`diag_border_C166.json`).
    - **Not held by the other blocks.** Given the g09 pairs' S (brain, thickness, sulcal), every other parcel's own
      block reads those parts of ventricle and burden at .05 or less, in both views. g10 is the exception: ventricle
      .14–.16, burden .57–.60 (`input_r_reads_C166.json`).
  - Described:
    - InfoNCE alone: a_all .50–.67, a_U .00–.49. Its exclusion reads have median .17–.27.
    - The untrained heads: a_all .22–.38, a_U 0, exclusion reads' median .47–.51.
    - A .05 exclusion line would fail 0–9 more of the heads' pairs per seed (67, 62, 66, 78 and 63 recovered).
    - Losses (head seed 0, median over pairs): H 4.02–4.14, I 3.37–3.50.
  - **Label-free agreement** (`run/agree.json`; side A's T1 codes, median over the 120 pairs).
    - Head seed 1's code read from head seed 0's: mean unit R² .997; worst unit .996 (lowest .93).
    - The same pair on encoder seeds 166 and 167: .962; worst unit .944 (lowest .80).
    - The oracle's head seeds: .994 (.991).
    - So the heads find the same code each time, including what it misses and what it leaks.
  - The expectation said unresolved, with a_all high and a_U lower. a_U lower was right; a_all high was wrong, because
    of sulcal.
- **R271p, the parcels' scan components (19 Dec 20:08; `run/P_H_s*.json`): the heads do not recover the scans'
  intersections.** a_all .058 (7 of 120 pairs), a_U .064 (5 of 78); per head seed 9, 6 and 7 pairs.
  - They fail by missing, not by leaking (head seed 0). Thickness is missed in 88 pairs, sulcal in 91, brain in 55,
    lr in 24 and temporal in 16.
    - Of the inputs' weakest read, the codes keep a median .71 for brain, .81 for lr, .46 for thickness, .41 for
      sulcal and .50 for temporal.
    - Exclusion reads: median .002, 90th percentile .10; 11% are at .10 or more (ventricle in 11 pairs).
  - So at |S| + 1 units the heads keep the strongest shared directions (lr, brain) of 64 components that also carry
    each scan's own contrast and noise, and lose the weaker ones. This is the failure the expectation named.
- **R271n, 1,121 fitting subjects (19 Dec 21:58; `run/Cn*_H_s*.json`): holds at ADNI's number of people, quoted with
  R271's "does not".**
  - a_all / a_U per seed (Δ against 2,000 subjects): 166 .583 / .036 (+.008 / −.036), 167 .583 / .561 (−.008 /
    −.024), 168 .583 / .321 (+.033 / +.071), 169 .692 / .321 (+.042 / .000), 170 .575 / .429 (+.025 / −.071).
  - Every Δ is within ±.071, so fewer subjects change nothing. The heads do as badly at 1,121 subjects as at 2,000.
- **R271m, the codes remixed by a flow (19 Dec 23:57; `run/Cm*_H_s*.json`): does not survive remixing, quoted with
  R271's "does not".**
  - a_all / a_U per seed (Δ against C): 166 .158 / .036 (−.417 / −.036), 167 .425 / .317 (−.167 / −.268), 168
    .258 / .000 (−.292 / −.250), 169 .325 / .143 (−.325 / −.179), 170 .325 / .143 (−.225 / −.357). Every seed has a
    Δ at or below −.20.
  - Seed 166, head seed 0, against C: sulcal is missed in 78 pairs (35), temporal in 29 (3). Ventricle leaks in 14
    pairs (11), burden in 21 (7). The exclusion reads' median is .134 (.094), and 83% are at .10 or more (43%).
  - The remixed inputs also read less themselves: their weakest read of sulcal has median .27 (C .43), of temporal
    .53 (.70). m is read on them, so the Δ is the heads' loss beyond the inputs' own.
  - The expectation said H would survive: wrong.
- **In one line (20 Dec 00:00).** Trained between two parcels' frozen inputs, the heads (InfoNCE plus an alignment
  term) find Yao et al.'s intersection on clean curved inputs (the oracle gate). They do not find it on stage 171's
  codes, on the parcels' scan components or on remixed codes. They keep the strongest shared directions, lose weak
  shared parts (sulcal's own part) and keep about .1 of g09's own ventricle and burden, the same way in every seed.
  CCA fails the gate, and InfoNCE alone leaks. Stage 171's blocks carry whole-brain content through their residual
  channel, so most pairs share the same five factors and Codex's table holds for the scans, not the codes.
