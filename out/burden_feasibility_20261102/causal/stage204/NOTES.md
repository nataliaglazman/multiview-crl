### Stage 204: do the 2 mm contrastive seeds agree more earlier in training, before they memorise? (no training; rules written 14 Dec, before this stage's code exists or any of its results; the user said "can we test: 1, 5,6 and 7 please" to the memorisation options, multiview-crl-b9)

- **Why.**
  - Stage 184: on ADNI the contrastive seeds agree less than the autoencoder's (2 mm, 20 units: a .72 against .89).
  - Stage 188: the part of each seed that the other seeds do not predict is memorised: it matches between a subject's
    T1 and FLAIR codes among training subjects only.
  - Stage 193: memorisation starts by step 4,000 and grows to step 20,000, while anatomy keeps rising. It did not
    measure seed agreement at each step.
  - Stage 201: removing memorisation (i-Mix) did not make the seeds agree. So agreement and memorisation may move
    separately over training too.
  - If the seeds agree more early and drift apart as they memorise, keeping an earlier checkpoint is a cheap fix
    (`warm.py` keeps only the last step). If agreement is level or rising, when to stop does not matter for it.
  - **Known before these rules:** stages 184, 188, 189, 193, 196 and 201's results; stage 193's anatomy and
    memorisation curves. No seed-agreement value at any step before 20,000 has been computed.
- **Codes.** Stage 193's exports, unchanged (on the cluster under `adni/stage193/ckpt/`):
  - **U:** stage 189's uniform-batch runs, seeds 42, 1, 2, at steps 2,000, 4,000, …, 20,000 (30 codes).
  - **R (described):** stage 189's code-batch replica of seed 42, the same steps. One seed, so no agreement of its
    own; its a onto each U seed at the same step is described.
- **Measure.** Stage 184's a (K′ cross-fitted, every direction of the target counted once), through stage 202's
  `seed_stability.py` and `remedies.py` settings unchanged: five folds, 1,000 subject resamples shared across steps,
  stage 181's seed, views averaged. At each step, the median a over U's six ordered pairs.
- **Gates.**
  - **R:** U's median a at step 20,000, recomputed here, equals the value stage 189 scored for U within .005.
  - **T:** all 30 U exports load, with the same subjects in the same order at every step.
  - If either fails, nothing is read.
- **Rule E (earlier agreement).** s* is the step with the highest median a. Δ_E = a(s*) − a(20,000). s* is chosen
  again inside each resample, so the interval pays for picking the best of ten steps. Margin .03 (stage 184's null).
  - **Agreement falls late:** Δ_E ≥ .03, the interval above 0, and s* at or before 16,000.
  - **Level:** Δ_E < .03.
  - **Unresolved** otherwise.
- **Rule L (a label-free stopping point).** Each seed's s_L is the step with the lowest held-out InfoNCE in its own
  log (the evaluation lines every 2,000 steps; no labels). Δ_L = the median a with each seed's code at its own s_L,
  minus a(20,000), with the same resamples.
  - **Stopping on held-out loss helps agreement:** Δ_L ≥ .03, the interval above 0.
  - **No help:** |Δ_L| < .03.
  - **Unresolved** otherwise.
- **Reading (fixed before results).**
  - **E falls late, L helps:** keep the checkpoint at the held-out minimum. The next step is a rule for it in the
    method, and the anatomy at that step (stage 193's curve) must be level or better.
  - **E falls late, L no help:** an earlier code agrees more, but no label-free signal finds it.
  - **E level:** when training stops does not change the seeds' agreement. Memorisation and agreement move
    separately over training, as across stage 201's arms.
- **Described:** the a curve with stage 193's memorisation (rule M's own-part drop) and anatomy (M) curves, step by
  step; their rank correlation over steps; P (variance-weighted agreement); the number of directions shared at .5
  and .9 (stage 184's `shared_directions`) at each step; R's a onto U.
- **Expectation (before results), low confidence:** level. a rises over the first steps while the code forms, then
  stays about flat: Δ_E about +.01, s* late. Reason: stage 201 found agreement unmoved when memorisation was removed.
- **Runs as** one CPU Run:ai job reading the exports where they are; only aggregates come back. The job needs the
  user's OK.
