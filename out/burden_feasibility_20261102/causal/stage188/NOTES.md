### Stage 188: is the part of each contrastive seed's code that the other seeds do not predict memorised? (no training; rules written 11 Dec about 15:55, while the null and power simulation on synthetic codes ran; d* changed about 16:00, after the simulation and before any ADNI result; the user said "Draft the check" after asking "fundamentally i think there is a problem with the training set up if the contrastive model has less agreement across seeds and the seeds dont share parts. can you find what this could be? is it feature suppression?")

- **Why.**
  - Seeds of the 2 mm contrastive code agree less than the autoencoder's: linear R² .74 against .93 (stage 182). A
    kernel readout does not close the gap: one seed predicts .71–.72 of another (stage 144, partners cut to 14
    components). So the seeds hold partly different content, not only a nonlinear remix of the same one.
  - Stage 184 measures how much each objective's seeds agree. This stage asks what the rest of a contrastive seed's
    code is.
  - Three readings make different predictions about the part of a seed's code that the other seeds do not predict
    (its **own part**):
    - **memorised identity:** features that tell this seed's training subjects apart without generalising. A
      subject's T1 and FLAIR own parts agree for training subjects only.
    - **real content that only this seed keeps** (feature suppression with seed-dependent winners): they agree for
      new subjects as well.
    - **noise:** they agree for neither.
  - Evidence for memorisation before this stage (none of it on the exported codes' own parts):
    - training makes about 570 passes over the same 1,121 subjects (20,000 steps × 32);
    - on the training-time gauge, cross-view top-1 at step 20,000 is .88 / 1.00 / 1.00 for training subjects against
      .65 / .88 / .93 for validation subjects (seeds 42 / 1 / 2; `causal/stage131/out/logs`);
    - check S16 (synthetic): on a fixed set of 2,000 subjects, batch-32 InfoNCE lost the weakest parts (complete in 1
      of 6 seeds); with fresh subjects every step, it kept them (6 of 6), and more negatives were not needed.
  - Against it: with the export's gauge, validation top-1 is .95–.98, so the code tells new subjects apart well. That
    can hold with a memorised own part, because the shared part alone separates 275 subjects.
- **Codes,** stage 182's exports:
  - contrastive 2 mm, 20 units, seeds 42, 1 and 2 (`adni/stage131/exports/…_j3_s{seed}.npz`): rule M;
  - autoencoder 2 mm, 20 units, the same seeds (`adni/stage157/ae96_u20_s{seed}/trained.npz`): gate A;
  - contrastive 1 mm, seeds 1 and 2 (`adni/stage157/exports/…_j6_s{1,2}.npz`): described. Seed 42's 1 mm export stays
    unread, so stage 157's confirmation stays blind.
  - Subjects: 1,121 training; new = the 275 validation and 156 test subjects (431).
- **Statistic** (`memorisation.py score`; per group, seed and view).
  - Each unit is standardized on the training subjects.
  - **Shared part:** what the other seeds' codes (same view, concatenated) predict, by RBF kernel ridge. Training
    subjects are predicted out of fold (5 folds); the scale and ridge are the grid point (3 × 3) with the least
    out-of-fold error. New subjects are predicted from a fit on all training subjects.
  - **Own part:** the code minus its shared part.
  - **Agreement** of a part between the views, within one set of subjects: the share of its variance in one view
    that a ridge map from the other view predicts, pooled over units, out of fold within the set (5 folds), both
    directions averaged. No map learned on one set is read on another, and each set is centred on itself.
  - **Training agreement:** the mean over 5 random sets of 431 training subjects, as large as the new set. **New
    agreement:** on the 431 new subjects.
  - **Drop** d = training agreement − new agreement. **Memorised share** m = 1 − max(new, 0) / training (not computed
    when the training agreement is below .05).
  - Kept for every part (whole code, shared part, own part), and the cross-seed share (the shared part's pooled R² on
    new subjects).
- **Rule M (contrastive 2 mm, the own part).** d* = .027: over the simulation's runs with real own content and no
  memorisation (48), the 95th percentile of each run's largest drop over its three seeds.
  - **Changed 11 Dec about 16:00, after the simulation and before any ADNI result.** d* was the 95th percentile of
    every seed's drop, pooled over the noise and real scenarios (.021). Rule M reads three seeds at once, so a single
    seed's noise read "partly" in 4 of 12 real runs. The noise scenario also pulled d* down: its own part has no
    agreement to lose. d* is now family-wise and taken from the real scenario alone, and 36 real runs were added to
    steady it (median of the largest drops .012, 95th percentile .027, largest .032).
  - **memorised:** in every seed, d ≥ d* and m ≥ .5: most of the own part's agreement among training subjects is
    absent among new ones.
  - **not memorised:** in every seed, d < d*.
  - **partly:** anything else.
- **Gate A (the autoencoder).** Its two views come from two networks with no cross-view objective, so its own part has
  nothing cross-view to memorise. If its own part drops by d* or more in two or more seeds, the drop is not the
  contrastive objective's (for example, the training and new subjects differ), and rule M reads "unresolved".
- **Described, not ruled:**
  - the whole code's drop (the plain memorisation signature with the export's gauge) and the shared part's drop
    (memorisation that every seed shares would sit there, not in the own part);
  - the own part's new agreement: well above the noise scenario's means real content that only this seed keeps;
  - the 1 mm pair (one partner per seed, so its shared part is narrower);
  - the cross-seed share against stage 144's.
- **Plain explanations, and how the design meets them:**
  - the kernel misses some of what the other seeds share, so the own part holds some shared content. This would
    raise the own part's new agreement, not its drop. The null scenarios include it, since their shared parts are
    nonlinear;
  - training and new subjects differ (phase, site, diagnosis mix): gate A;
  - set size: the training agreement is read on sets as large as the new set;
  - the folds' choice of scale and ridge is optimistic for training subjects only through the shared part. That
    lowers the own part's variance among training subjects, not its cross-view agreement. The null scenarios
    include it too.
- **What each verdict would mean for the training set-up** (described only):
  - memorised: the seeds disagree mostly because each memorises its training subjects differently. The levers are
    more subjects (the longitudinal visits), stronger augmentation, or stopping on held-out loss. Stage 187's
    retraining without shifts or rotations should then memorise more, not less.
  - not memorised, with the own part agreeing for new subjects: real anatomy each seed keeps differently. The lever
    is a term that keeps paying once a batch is told apart (`warm.py --decorrelate` or `--queue`).
  - not memorised, with the own part agreeing nowhere: noise. Averaging seeds is the lever.

#### The null and power simulation (11 Dec, on the PC, synthetic codes only; `sim.json`)

- **Set-up** (`memorisation.py simulate`; the same functions as `score`):
  - 1,121 training and 431 new subjects; three seeds; 20 units.
  - A shared content of 12 Gaussian sources, read by each view with noise .3. Each seed maps it through its own
    well-conditioned map (stage 182's) plus six curves (squares and products) at weight .3, and adds reading noise
    .3 per unit.
  - An own part: 6 sources through the seed's own map at scale .6. With this scale the cross-seed share is about
    .69, near ADNI's (.71–.74).
  - The own part per scenario:
    - noise: independent draws for the two views, for every subject;
    - real: extra content that only this seed holds, read by both views with noise .3;
    - memorised: one draw for both views for training subjects, independent draws for new subjects;
    - both: half the own part's directions memorised, half real.
  - 12 runs per scenario.
- **Results** (`sim.json`; d* = .027):

  | own part | runs | rule M: memorised / partly / not memorised | own part, training → new (drop) | memorised share | whole code, training → new | cross-seed |
  |---|---|---|---|---|---|---|
  | noise | 12 | 0 / 0 / 12 | −.005 → −.005 (.000) | – | .534 → .536 | .69 |
  | real | 48 | 0 / 3 / 45 | .279 → .280 (−.001) | .00 | .67 → .67 | .68 |
  | memorised | 12 | 12 / 0 / 0 | .326 → −.004 (+.330) | 1.00 | .687 → .533 | .68 |
  | both (half and half) | 12 | 7 / 5 / 0 | .297 → .115 (+.182) | .61 | .680 → .604 | .69 |

- **Reading.**
  - Without memorisation, the own part never reads "memorised" (0 of 48 real runs, 0 of 12 noise runs). Real own
    content reads "partly" in 3 of 48 runs. That rate is set by d* itself, the 95th percentile of these same runs, so
    it is not an independent check. Noise reads "not memorised" in 12 of 12.
  - Power: every memorised run reads "memorised". The half-and-half runs never read "not memorised" (their smallest
    drop, .099, is far above d*), and split between "memorised" and "partly", as a half-and-half mix should.
  - The shared part never drops, so a drop in the own part is not the shared predictor's doing.
  - The own part's new agreement separates real content (.28) from noise (−.005). It is described only.

- **Expectation** (written before any ADNI result; low confidence).
  - Gate A passes.
  - Rule M: partly. The own part's agreement drops among new subjects in at least one seed, but part of it is real.
    The whole code drops by less than its own part.
  - The 1 mm pair drops more than the 2 mm seeds.
- **Run.** One Run:ai CPU job (`burden-s188`, 4–8 cores, no training, minutes). It reads the exports where they are.
  Only `score.json` and the logs (aggregates over subjects) come back, each checked for anything shaped like a
  subject ID. No per-subject part is written. **Not submitted: it needs the user's OK.**
- **Built 11 Dec, about 16:05.** Files in `causal/stage188/`:
  - `memorisation.py` (ae0cecd5ed06): `simulate`, `score` (cluster), `rules` (PC, with gate A), `merge`;
  - `test_memorisation.py` (d787df74de65): 12 tests pass on the PC (8 s). They cover offset-free R², the folds,
    agreement within a set, set sizes, the three scenarios read as built, rule M, gate A, the family-wise d* and
    subject checks on loading;
  - `job_s188.sh`, `submit_s188.sh`, `wait_s188.sh`: stage 182's, with the names changed. The wait script has the
    three-in-a-row "not found" guard and its PID goes to `wait.pid`;
  - `sim.json` (5aebddb71682; parts and logs in `sim/`).
  - Smoke run on stand-in exports (synthetic codes in the real format and split sizes; IDs `sub0000`…; contrastive
    built half and half, autoencoder as noise, 1 mm as memorised): `score` (16 s) and `rules` run end to end. The
    stand-ins read as built ("partly", gate A passes, "memorised"), and no output holds anything shaped like a
    subject ID.
- **Submitted 11 Dec 17:52 by multiview-crl-e0 as `burden-s188`** (Run:ai CPU), after the user said "ok run 188" in that session. Nothing
  in this stage was changed. Before submitting, e0:
  - checked the files against the hashes above (memorisation.py ae0cecd5ed06, test_memorisation.py d787df74de65,
    sim.json 5aebddb71682);
  - read the three scripts;
  - confirmed that the simulation process had ended and that no `burden-s188` job or cluster folder existed;
  - ran `DRY=1`, whose checks passed (the tests pass on the PC; inputs present; seed 42's 1 mm export not read).
  - `wait_s188.sh` is watching (PID 2509170, log `causal/stage188/wait.log`) and reads the rules into `rules.txt`.
- **Read 11 Dec 17:54** (`rules.txt`, written by the stage's own `wait_s188.sh`; reading recorded by multiview-crl-e0,
  who submitted it).
  - **Rule M (contrastive 2 mm): memorised.** In every seed the own part's agreement between the views falls from
    training to new subjects:
    - seed 42: .720 → .230 (drop +.489, memorised share .68);
    - seed 1: .572 → .127 (+.445, .78);
    - seed 2: .622 → .162 (+.460, .74).
    - Each drop is about 17 times d* (.027).
  - **Gate A passes.** The autoencoders' own parts agree between the views in neither set (−.000 → −.001; .019 →
    .002; .002 → −.003), as their design implies.
  - **Described:**
    - The shared part (what the other seeds predict) also drops for the contrastive code: .95–.97 → .83–.87. So
      some memorisation is common to all seeds.
    - The whole code drops .96–.97 → .81–.82. The autoencoders' whole codes do not drop (.63–.65 → .64–.65).
    - Cross-seed share on new subjects: contrastive .86–.88; autoencoder .95–.97.
    - 1 mm (two seeds): memorised, and more so (own .81/.83 → .29/.27, drops +.51/+.56; whole → .77/.71;
      cross-seed .70–.74).
  - **Expectation against result:** "partly" was expected. The result is "memorised" in all three seeds, with
    margins far above d*. The 1 mm pair drops more than 2 mm, as expected.
  - **Reading (e0).** Most of what makes each contrastive seed's code its own is a match between a *training* subject's
    two scans that does not carry over to new subjects. The contrastive objective's generalisation gap is large; the
    autoencoder has none.
    - This fits the other symptoms: the seeds disagree; at 512 units the code's variance spreads over more
      directions than the autoencoder's (stage 185, PR 49.8 against 27.4) yet reads less anatomy; extra width buys
      little.
    - This stage's notes predicted that stage 187's retraining without shifts or rotations "should then memorise
      more, not less". That is a direct check once its exports exist.
