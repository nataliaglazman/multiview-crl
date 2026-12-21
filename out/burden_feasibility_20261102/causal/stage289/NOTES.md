### Stage 289: is R_stop's lead over ae512 the same content, bent? A bent-copy control (no training; claimed 21 Dec 11:11, rules written 21 Dec 11:11–11:30, before this stage's code or any of its results; desktop session 7cb2b6d1; the user, choosing among the follow-ups proposed after stage 287: "Bent-copy control")

- **Why.**
  - Stage 287 found content in R_stop's top 20 that ae512 does not predict. G_R = +.129: R_stop's other seeds predict
    its top 20 at a_new .963, ae512 at .834. The lead is spread over about 16 directions, and ae512 partly predicts
    each of them (R² about .7).
  - Its plain explanation 2 stayed open. A code that holds the same content through a different curved map reads
    lower with this reader at 1,121 people (stage 261). Stage 287's N_curve (simulated codes, tanh gain 3 against
    1.5) gave G of only ±.01, but the real codes may differ in curvature more than that world's codes.
  - So: **bend R_stop's own code by a known amount, keeping all of its information, and read it with stage 287's
    measure.** The bent copy holds exactly R_stop's information, so any lead R_stop has over it is the cost of the
    bend alone.
  - Any lead can be made by bending hard enough, so the lead alone cannot judge the bend. A bend leaves a trace: it
    makes the relation between the two codes curved. The curved reader (K′: ridge, then RBF kernel ridge on its
    residual) follows part of a curved relation; the straight reader (K′'s ridge stage alone, "linear") does not.
    Content the other code lacks leaves nothing for either reader. In stage 287 the straight reader's lead was +.132
    and the curved reader's +.129: the curved reader recovered only .003 more of R_stop's top 20 from ae512.
  - **The question:** take the bend that gives the curved reader R_stop's real lead (+.129). Does the straight reader
    then see a clearly larger lead than its real +.132?
- **Known before these rules:** every result in HANDOFF and the stage notes by 21 Dec 11:10, including all of stage
  287's (G both ways with both readers, the spectra, the maps, N_curve). Stage 249's audit pilot: two seeds holding
  the same 20 latent directions, each through its own coupling flow, agree at a_new .89 at γ 1, .74 at γ 1.5 and .56
  at γ 2 (simulated). No bent copy of a real code has been read.

#### Codes (exports on the cluster; nothing is trained)

- R_stop and ae512 exactly as stage 287: stage 272's exports at its stops (8,000 / 16,000 / 8,000 steps for seeds 42
  / 1 / 2) and stage 175's `ae96_u512_s{seed}/trained.npz`, seeds 42, 1, 2. The same 1,552 people in one order: 1,121
  the encoders trained on, 431 new (275 validation, 156 test).

#### The bent copy

- For each R_stop seed and view:
  - z = the 512-unit code standardized per unit on the 1,121 training people (as `seed_stability.reduce`);
  - V = its top 20 principal components on those people (512 × 20); the scores s = z V, each divided by its SD on
    those people: w = s / sd;
  - **w′ = F_γ(w)**, stage 249's flow (`noise249.make_flow`, unchanged): three layers, each rotating the 20
    coordinates, shifting the second 10 by γ · tanh(a W1 + b1) W2 of the first 10 (a hidden width of 16), and rotating
    back. Its parameters are drawn once per seed and view (random stream [289, seed index, view]) and kept at every
    γ, so the strengths differ only in γ;
  - **the bent copy B = z + ((w′ − w) · sd) Vᵀ:** the code with its top 20 components replaced by their bent
    version. The rest of the code is unchanged.
- B holds exactly the code's information at every γ. B V = w′ · sd; the flow is undone layer by layer, since each
  layer subtracts the shift it added; and the rest of the code is untouched. At γ = 0, B = z, which this reader reads
  exactly as the code itself (standardizing per unit undoes z's scaling).
- **Strengths:** γ ∈ {0, .5, 1, 1.5, 2, 2.5, 3}.

#### The measure (stage 287's, unchanged)

- Targets: each R_stop seed's top 20 (`seed_stability.reduce`, per view, fitted on the training people).
  Predictors: a whole 512-unit code or bent copy, in the same view. K′ and its ridge stage, cross-fitted over stage
  141's five folds of all 1,552 people. a = 1 − trace(C_y⁻¹ C_r) / 20, views averaged per pair. a_new is a on the 431
  new people.
- **The real leads (stage 287's, recomputed):** G_R = the median a_new of R_stop seed → another R_stop seed (6
  ordered pairs) minus the median a_new of ae512 seed → R_stop seed (9 pairs). With the curved reader +.1287, with
  the straight reader +.1321.
- **The bent copy's lead at strength γ:** G_b(γ) = the same own median minus the median a_new of the bent copy of
  seed j → R_stop seed i, i ≠ j (6 pairs). So each bent pair joins a bend to a seed difference, as each ae512 pair
  joins a model difference to a seed difference. It is read with both readers: G_b,K(γ) and G_b,L(γ).

#### Rule B

- **γ\*** = the smallest γ at which G_b,K, joined linearly between the grid's values, reaches the real curved lead
  (+.1287).
- **Δ** = G_b,L at γ\* (joined the same way) minus the real straight lead (+.1321). Since G_b,K(γ\*) equals the real
  curved lead, Δ is the bent copy's extra recovery by the curved reader (straight lead minus curved lead) minus the
  real codes' (.0034).
- **The margin m_B** = the larger of .01 and the 95th percentile of |Δ| over null check N's bend worlds.
- Readings:
  - **"Not a bend of this kind":** no strength up to γ 3 gives the lead (G_b,K(3) is below +.1287), or Δ ≥ m_B. A
    bend big enough to give R_stop's lead would have left a curved relation for the curved reader to follow, and the
    real codes show none.
  - **"Like a bend of this kind":** |Δ| < m_B. A bend this big leaves no more trace than the real codes show, so the
    lead could be such a bend.
  - **Unresolved:** Δ ≤ −m_B.

#### Described (no rule)

- The whole curves G_b,K(γ) and G_b,L(γ), on the new people and on all people.
- **What the bend alone costs:** the bent copy of seed j → seed j (3 pairs), at every γ.
- **What reads around the bend:** each seed's code outside its top 20 (z − s Vᵀ), and its top 20 alone (s), → the
  other seeds' top 20 (6 pairs each, both readers). Each code's share of variance in its top 20.
- **The bend's directions:** stage 287's rule D with the bent copies in ae512's place (the count of directions over
  θ = .05, and the leads of directions 1 and 10), at the two grid values either side of γ\*. R_stop's real ones: 16,
  .26–.33 and about .1.
- **The flows' draw:** a second set of flows (stream [289, seed index, view, 1]) at the two grid values either side
  of γ\*: G_b,K, G_b,L and Δ, for the spread that comes from drawing the flows.

#### Null check N (on the PC, before the job; simulated)

- **The worlds:** stage 287's generator (`sim287.world`: 1,552 people, 25 shared factors at input scales 1.5 to .3,
  25 per view, 512 tanh units at gain 1.5, unit noise .1), with the changes below. Each world is read exactly as the
  real codes: the real leads, the bent copies of R at the grid (each seed and view with its own flow), γ\* and Δ.
- **Bend worlds (N_B, 30 draws).**
  - R's codes as stage 287's N0.
  - A's codes also read 3 factors of their own (input scale 1.5, A only), so that A, like ae512, holds content R
    lacks.
  - Each A seed's top 20 components (per view) then pass through its own flow at strength γ_A, built exactly as the
    bent copy. So all of R's lead comes from a bend.
  - γ_A is set by a pilot before N_B: one draw at each of γ_A 1, 1.5, 2, 3 and 4, real leads only. It is the value
    whose curved lead G_R is nearest the real +.129. If none comes within .03 of +.129, A's flow acts on its top 64
    components instead and the pilot is repeated (recorded here).
  - **m_B** = the larger of .01 and the 95th percentile of |Δ| over the 30 draws.
- **Missing-content worlds (P, 20 draws).** Stage 287's P (2 more shared factors at input scale 1.5, in R's codes
  only), with A's 3 own factors as in N_B and no bend. R's lead comes from content A lacks. **P passes** if rule B
  reads "not a bend of this kind" in at least 16 of 20 draws.
- **N_B's false readings.** In a bend world, "not a bend of this kind" is always false. If more than 3 of N_B's 30
  draws read it (through either branch), rule B is not read on ADNI, as when P fails. Draws with no γ\* are left out
  of m_B's percentile and counted here.
- **If P fails,** the two readers cannot tell a bend from missing content at this n. The job may still run (with the
  user's OK), but rule B is not read: γ\* is only described, and the question stays open.
- Recorded for every draw: G_R with each reader, γ\* and Δ. Also how often N_B reads "like a bend".

#### Gates (if one fails, nothing is read)

- **R (replica):** R_stop's median top-20 a over all people is stage 272's .968716 within .002, and the recomputed
  real leads are stage 287's (+.1287, +.1321) within .002.
- **Z (no bend):** at γ = 0 the bent copy equals z within 1e-10, so it reads as the code itself.
- **F (one to one):** at every γ, undoing the flow on B gives back z within 1e-8 (the largest absolute difference
  over all rows and units).
- **N:** null check N ran, m_B is written here, and P's result is recorded before the job is submitted.
- **S:** no subject ID in anything copied back.

#### Plain explanations, named before the results

1. **The kind of bend.** The flows bend R_stop's top 20 smoothly (tanh units, three layers). A bend that is not
   smooth, or that tangles the shared content with what one code holds alone, could hide from the curved reader.
   Either reading speaks only for bends of this kind. A bend too tangled for any reader at 1,121 people looks exactly
   like missing content, and no test at this n can tell the two apart.
2. **Reading around the bend.** Only the top 20 components are bent. The rest of each code stays straight, and the
   reader can use it to predict another seed's top 20. That limits how large a lead a bend can give. Described: how
   much the rest reads.
3. **ae512's own content.** ae512 holds content R_stop lacks (G_A +.171). That content spreads the curved reader's
   distances and could hide a bend from it; the bent copy holds none. N_B's A holds 3 factors of its own for this
   reason, so m_B includes the effect at the generator's scale.
4. **Seeds.** Each bent pair joins a bend to a seed difference (i ≠ j), as each ae512 pair joins a model difference
   to a seed difference.
5. **The flows' draw.** One set of flows serves the rule; a second set is described at γ\*'s neighbours.
6. **The top 20 only,** as stage 287.

#### Expectation (before results, low confidence)

- G_b,K reaches +.129 at γ about 1.5 to 2: one bend per pair, where stage 249's pilot had one on each side.
- The curved reader follows part of a bend this size: Δ about +.01 to +.04, "not a bend of this kind".
- At γ\* the bend alone costs about .1 of a. The rest of each code reads a little of another seed's top 20 (a about
  .2 to .4).
- The bend's spectrum is flat: 12 or more directions over θ.

#### Runs as

- One CPU job on Run:ai (16 cores, h1–h3 excluded, as stage 287), reading only the codes. Only aggregates come back:
  a per pair, G, Δ, the spectra. No subject ID. It writes `stage289/` (the code) and `adni/stage289/` (the score) on
  the cluster.
- The submission needs the user's OK. Null check N runs on the PC first, on a few threads.

#### Scripts and implementation notes (21 Dec, 11:15–11:25, before any result but the pilot's)

- `core289.py` (the flow, copied from stage 249 and tested against it; the bent copy; the leads; rule B; the bend's
  directions), `sim289.py` (null check N), `score289.py` (`score` on the cluster; `rules` and the figure on the PC),
  `test_score289.py` (15 tests on stand-in and simulated data: the flow equals noise249's; the bent copy is one to one,
  leaves the rest of the code unchanged and is z at γ 0; the signs; z reads as the code; γ\*, Δ, the words, the margin
  and the neighbours; the worlds N0 and P0 equal stage 287's; N_B bends A only; small draws end to end; the summary;
  the scorer end to end on stand-in codes, with gates R and S). `job_s289.sh`, `submit_s289.sh` (`DRY=1` checks only),
  `wait_s289.sh`.
- Settled in the code, before any result:
  - **G_b(0) = 0 by definition.** The γ 0 copy is z (gate Z), which the reader reads as the code (a test checks the
    predictions agree within 1e-8), so the γ 0 pairs are R_stop's own pairs; they are not read again.
  - **The components' signs are fixed** (each component's largest loading positive), so the bend does not depend on
    the SVD's sign choice.
  - The real leads are recomputed in the job. Gate R compares them with stage 287's, and rule B uses the recomputed
    values.
  - The strengths either side of γ\* never include γ 0, which has no bent copy of its own: if γ\* is at most .5, the
    spectra and the second flows are read at .5 and 1.
  - Stage 287's loader (`score287.load`, the cluster's copy df5dea72d0c0, the version that ran stage 287) reads the
    codes. The job checks every module it pulls in, as stage 287's did.
  - The flows' random streams. Simulated worlds: R's bent copies [289, 0, world seed, seed index, view]; A's bend
    [289, 1, world seed, seed index, view]. ADNI: [289, seed index, view], and the second set [289, seed index, view, 1].

#### Null check N: pilot (21 Dec 11:18–11:25; `sim/pilot.json`, `sim/pilot.log`)

- One world (seed 289900) at each γ_A, real leads only. R_stop-like own agreement: median a_new .964 (the real
  .963).

  | γ_A | curved lead G_R | straight lead | straight − curved |
  |---|---|---|---|
  | 1 | +.036 | +.043 | +.007 |
  | 1.5 | +.070 | +.093 | +.023 |
  | 2 | +.112 | +.152 | +.040 |
  | 3 | +.196 | +.245 | +.049 |
  | 4 | +.262 | +.306 | +.044 |

- **γ_A = 2** (curved lead +.112, the nearest to the real +.129 and within .03 of it). A's flow stays on its top 20.
- Described: in these worlds, where all of R's lead over A is a bend, the straight reader's lead runs .023–.049 above
  the curved reader's from γ_A 1.5 on. The real codes' straight − curved is +.003. This is one world per value and the
  real leads only; rule B's Δ (which matches the bent copy's curved lead, not A's) comes from N_B and P.
- N_B (30 draws at γ_A 2) and P (20 draws) start 11:26: five processes of two threads (`sim/nb_a.json`,
  `sim/nb_b.json`, `sim/nb_c.json`, `sim/p_a.json`, `sim/p_b.json`).

#### Submission authorised (21 Dec, 11:52, before any ADNI result)

- Asked "Submit stage 289's CPU job once the simulation passes its checks?", the user answered "Yes, submit then". So
  the one CPU job is submitted without a further question once null check N has run, m_B is written here, N_B and P
  both pass, and the tests, the checks and the dry run pass. If N_B or P fails, the job waits for a new OK.
- Run:ai's login on the cluster had expired (seen 11:27 and 11:52: "the token has expired"). The submission needs the
  user to renew it (`runai login` on aicheadnode); the submit script refuses while it is expired.
- The user renewed the login (11:54: "Done"; `runai training standard list` answers again).

#### Null check N: result (21 Dec, 13:26; before any ADNI result)

- **Null check N result: m_B = 0.0153** (written with its leading zero because submit_s289.sh checks this line). That
  is the 95th percentile of |Δ| over the 30 N_B draws. It is above the .01 floor, so m_B = .0153.
- **N_B (bend worlds: A's top 20 bent at γ_A = 2, A holds 3 own factors): passes.** Every draw found a γ* (30 of 30;
  median 1.97, range 1.80 to 2.11). Δ median +.006 (range −.002 to +.016). 28 draws read "like a bend of this kind"
  and 2 read "not a bend of this kind" (Δ +.0154 and +.0164). 2 false readings is within the ≤ 3 allowed.
- **P (missing-content worlds: R holds 2 planted factors, A holds 3 own factors, no bend): passes.** 20 of 20 read
  "not a bend of this kind" (≥ 16 needed). γ* median 1.88 (range 1.78 to 1.99). Δ median +.040 (range +.030 to
  +.050), so every draw is at least twice m_B.
- So rule B is read on ADNI (sim.json: readable true).
- Described, written after this result (not a rule change): m_B is the 95th percentile of the same 30 draws, so about
  1 or 2 of them sit above it by construction. The 2 false readings are those 2 draws. What the N_B check adds is that
  no bend draw lacked a γ* and none fell below −m_B. A fresh set of bend draws would measure the false-reading rate
  without this overlap; none is run.
- Described: the two readers' leads in each world (medians, curved then straight, then straight − curved):
  N_B .116, .151, +.035; P .109, .105, −.004. Stage 287's ADNI values (known before these rules) are .129, .132,
  +.003. This is not rule B: rule B compares ADNI with ADNI's own bent copies, not with these simulated worlds.
- Cost: 659 s per draw, 10 draws per process, 5 processes, 11:26 to 13:25.

#### Submitted (21 Dec, 13:28)

- The dry run passed at 13:27 (tests, null check N recorded, checksums, inputs, no stage 289 folder or job, Run:ai
  logged in). burden-s289 was submitted at 13:28; its pod started on dgxa100-d at 13:29 and passed the module-origin
  check. wait_s289.sh (PID 386724) copies back score.json and the logs and reads the rules.

#### Result (21 Dec, 13:39): not a bend of this kind

- **The job.** burden-s289 ran 13:29 to 13:37 on dgxa100-d (481 s of scoring), one pod, exit 0, no retry.
  `runai describe` said "Failed" while its pod had succeeded (the known misreport). Copied back: `score.json`,
  `logs/` (no subject ID). The rules and the figure ran on the PC: `rules.txt`, `rules.json`, `bend.png`, `bend.csv`.
- **Gates: all pass.** R: R_stop's median top-20 a over all people .968716 (stage 272: .968716); the recomputed real
  leads are stage 287's (+.1287 curved, +.1321 straight). T: the exports are those at stage 272's stops (the
  scorer's check). Z: 0. F: 1.7e-13. N: null check N passed and was recorded before the job. S: no subject ID.
- **Rule B: γ\* = 1.854, Δ = +.0462 ≥ m_B (.0153), so "not a bend of this kind".**
  - A bend of R_stop's own top 20 that costs the curved reader the real lead (+.129) costs the straight reader
    +.178. The real straight lead is +.132.
  - Put the other way: from ae512 the curved reader gets back .003 more of R_stop's top 20 than the straight reader.
    From a bent copy with the same curved lead it gets back .050 more.
  - ADNI's Δ (+.046) lies among the missing-content worlds (P: +.030 to +.050) and far from the bend worlds (N_B:
    −.002 to +.016).
- **Described.**
  - The flows' draw: the second set of flows gives γ\* 1.836 and Δ +.0457. The curves move by at most .004.
  - The curves (new people; all people within .01): see `rules.txt` and `bend.png`. The straight lead exceeds the
    curved lead at every γ from .5 on (by .002 at .5, .011 at 1, .033 at 1.5, .056 at 2, .068 at 3).
  - What the bend alone costs at γ\*: a (seed j → j) about .857 with the curved reader and .787 with the straight
    reader. So the bend alone costs .14 of a, more than the .1 expected.
  - Around the bend: each seed's code outside its top 20 reads another seed's top 20 at a .171 (straight .152),
    below the .2 to .4 expected; its top 20 alone reads it at .792. The top 20 holds .57 to .67 of each code's
    variance.
  - The bend's directions: 11.5 over θ at γ 1.5 and 15.5 at γ 2 (R_stop's real lead: 16). Direction 1 leads +.22
    and +.36 (real +.26 to +.33); direction 10 +.07 and +.11 (real about +.1). **A bend this size spreads over as many
    directions as the real lead, with leads of the same size.** So stage 287's flat spectrum does not by itself tell
    new content from a bend; the two readers' difference does.
  - Against the expectation: γ\* (1.5 to 2) and the reading as expected; Δ a little above the expected +.01 to
    +.04; the bend's cost above it; the rest of the code reads less than expected.
- **What it means.** R_stop's lead over ae512 in its top 20 is not ae512's content seen through a smooth curve. It
  behaves like content ae512's code lacks, or holds in a form no reader here gets back at 1,121 people.
- **Limits** (the plain explanations named before the results):
  - 1: only bends of this kind are ruled out (smooth, one to one, on the top 20). A bend that is not smooth, or that
    tangles the shared content with ae512's own, could still hide from the curved reader. One too tangled for any
    reader at this n looks exactly like missing content.
  - 3: the bend worlds gave A three factors of its own so that m_B includes their effect. A's own lead in those
    worlds was not recorded, so whether they hold as much own content as ae512 (G_A +.171) is not known.
  - 2 (reading around the bend) limits how large a lead a bend can give; the rest reads a .171, so it did not stop
    the bent copy from reaching the real lead (γ\* 1.85, well inside the grid).
- **The figure, redrawn (21 Dec, 13:50; presentation only).** Two labels in `bend.png`'s left panel crossed the
  curves. The real-lead label now sits on two lines at the left, and the γ\* label sits left of its point.
  `rules.txt` and `bend.csv` are unchanged byte for byte; `rules.json` was restored as the watcher wrote it (the
  redraw changed only its figure path). So the PC's `score289.py` is now 355c15206e46. The cluster's copy, which
  ran `score`, stays 877a2ee0c9ab; only `figure` changed. The tests pass.
