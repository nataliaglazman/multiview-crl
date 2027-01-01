# Stage 293: the lesion parcels with E's network (rules written 21 Dec 13:56, before any code or result)

Claimed 21 Dec 13:53 by desktop session a2ff1eda. The user, after stage 286's post hoc and its note on the network:
"Set up the pilot" (asked: "Set up a pilot that trains the lesion parcels' blocks with E's network?").

## Question

Is the regional code's low burden (stage 286) the network? The parcel encoders are C's network: the recipe's
convolutions, then a TailCode per parcel, which pools over the parcel's cells and so drops position. They train on
InfoNCE alone, and since stage 275 with no residual channel. On the whole brain that network loses burden's own part
without the residual (stage 50, item 41). E's network (four convolutions, flatten, one linear map) reads it from the
scan alone (stage 277). Does E's network, given only a lesion parcel's scan, read burden's own part where C's did
not?

## Known before these rules

- **The lesion** sits at a fixed site (`bank.py` `FIXED_CENTRE` (27, 22, 37)), in g10, 2.2 voxels from g09. A
  full-size lesion has 171 voxels in g10 and 32 in g09. Stage 151's step A: burden's own part shows in g09's scan
  (.56) and g10's (.36), nowhere else.
- **C's blocks**, burden's own part, lower view, seeds 166–170 (stage 145's reader):
  - Stage 275 (no residual, 31-neighbour batches): g09 −.00 −.01 −.03 −.01 −.01; g10 .10 −.02 .41 .14 .02.
  - Stage 171 (with the residual): g09 .50 .50 .52 .42 .49; g10 .51 .56 .55 .54 .52.
  - In stage 151's band (in at ≥ .13 in both views), stage 275's g10 has burden in 2 of 5 seeds, g09 in 0.
- **g09's block** under-trains with 31-neighbour batches; alone with random batches it trains (cross-view r .96 by
  5,000 steps; stage 275 post hoc). Stage 285 (C's network, random batches) is queued on CREATE.
- **E's network on the whole brain** (stage 277's E10): burden's own part .58–.68 in 10 of 10 seeds.

## Arms (E's network on one parcel's scan)

Stage 277's E10 command, run by stage 267's `warm.py` (sha256 cee2a4d38d02, unchanged), with three changes: the
bank, the width and, for g09, the batches.

- **The bank:** a copy of `bank_causal_nofield_fixedpos` in which every scan (train, validation and test; T1 and
  FLAIR) is zero outside the parcel and unchanged inside it (stage 151's `parcels.npz`, key `geometric`, label 9 or
  10). The latents and the causal graph are linked unchanged. The residual files are left out, so nothing can read
  them. The jitter moves the masked scan, as the parcel trainer cuts first and then jitters.
- **Eg10:** g10's bank, 8 units, E's own 31-neighbour code batches (C's g10 block had its own 31-neighbour batches
  too). Partner: stage 275's g10 block.
- **Eg09:** g09's bank, 8 units, random batches (`--code-neighbours 1999`, as in stage 285), because 31-neighbour
  batches stall a block on g09. Partner: stage 285's g09 block when it lands; stage 275's beside.
- Seeds 166–170, 20,000 steps (E's recipe), records every 2,000. Ten runs on the PC, five side by side, after stage
  286's G128 runs and scoring. Runs `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_g10_codebatch_predict0_c8_20k_s{seed}`
  and `ssl_aeenc_scanonly_t104_causal_nofield_fixedpos_g09_nb1999_codebatch_predict0_c8_20k_s{seed}`.
- Each run is bundled, trained and untrained, by stage 277's `bundle277.py`, unchanged; it reads the masked test
  scans through the run's own record of its bank.

## Reader

Stage 145's per-block reader, as stage 275's blocks were read (`core271.kernel_r2_multi` on each view's 8 units,
stage 151's targets, the 1,000 test subjects). So C's numbers are stage 275's `run/code_reads.json` (and stage
285's) as they stand.

## Rules

- **Rule B (per arm):** in a seed, burden is **in** the block when its own part reads at least .13 in both views
  (stage 151's line .10 plus its band .03, as R275a). k = the seeds with burden in.
  - k ≥ 4: **E's network reads burden's own part in the parcel**;
  - k ≤ 1: **it does not either**;
  - otherwise **unresolved**.
- **Rule N (E against C, per parcel):** burden's own part, each seed's lower view; Δ = E's median minus C's.
  - Δ ≥ .05 and every E seed above every C seed: **E's network reads more** (chance 1 in 252);
  - Δ ≤ −.05 and every C seed above every E seed: **C's network reads more**;
  - |Δ| < .05: **level**; otherwise **unresolved**.
  - g10 against stage 275's g10 block. g09 against stage 285's g09 block once all five are read; until then, N for
    g09 is not read (stage 275's g09 is described beside).
- **The answer, per parcel:**
  - **"The network is why"** if rule B says E reads it and rule N says E reads more;
  - **"The network is not why"** if rule B says it does not either;
  - otherwise the words as they stand.

## Gates (if one fails, nothing it covers is read)

- **M (the banks):** every masked scan equals the main bank's inside the parcel and is zero outside it, in every split
  and view; the linked latents are the main bank's files.
- **W (the code):** stage 267's `warm.py` and stage 277's `bundle277.py` unchanged (sha256); each run's recorded
  arguments equal stage 277's E10 command except bank, width, seed and, for Eg09, neighbours.
- **T and L (training):** every log ends in DONE after step 20,000 (a crash is run once more); training InfoNCE at
  step 20,000 is at most half its step-50 value (stage 222's L1, `summary277.log_gates`). A run failing L counts as
  burden not in, and is named.
- **X (rows):** each bundle's test rows match stage 151's targets.

## Described

- Each E block's reads of all seven own parts against C's block for the same parcel: what it keeps (g10's step-A
  factors brain, thickness, lr, sulcal; g09's brain, ventricle, lr) and any factor it reads that its scan does not
  show (stage 151's step A).
- Burden's value (not its own part) from each block, as in stage 286's post hoc.
- The untrained floors (`bundle277.py --untrained`).
- **The swapped regional code:** stage 275's 128 units with the g09 and g10 blocks replaced by Eg09's and Eg10's (seed
  by seed, the same seed numbers), read by stage 286's reader (stage 96's kernel readout): completeness and burden's
  own part, against stage 286's R and E10.

## Plain explanations, named first

1. **The network** (the question).
2. **Steps:** C's blocks trained 40,000 steps, E's 20,000. This favours C.
3. **Batches:** matched for g10; random for g09, matched to stage 285.
4. **Alone against together:** C's 16 parcels share one optimizer and one gradient clip; each E run trains alone.
5. **The view of the parcel:** C's network reads the parcel's box with the mask as a channel; E's reads the whole
   masked volume. The same voxels carry information.
6. **Hardware and seeds:** C on CREATE's A100s, E on the PC's 3090; five seeds each.

## Expectation (before any result)

- Eg10: E's network reads burden's own part (moderate): it keeps position, and on the whole brain it reads burden
  from the scan alone. Rule N for g10: E reads more (low to moderate: C's best seed, .41, makes the rank condition
  hard).
- Eg09: the block trains and reads ventricle (high); burden's own part in (moderate).
- The swapped regional code reads burden's own part closer to E10's (moderate), but not complete in 4 of 5 (low).

## Built (21 Dec 14:11)

- `mask293.py` (sha256 72cc9b5a460f) wrote `bank_causal_nofield_fixedpos_g09` and `_g10` (13:57–13:59). **Gate M
  passes:** in every split and view each scan equals the main bank's inside the parcel (largest difference 0) and is 0
  outside it; the latents, lesion cells and graph are links to the main bank's files; no residual or basis file is
  there.
- `read293.py` (1fe9874140ae), `rules293.py` (cee9dccd1f10), `run293.sh` (7d2bb74f754a), `test_rules293.py`
  (5f5d03d34a4b; 7 tests pass: rule B's cuts and a failed L counted as not in, rule N's words and its rank condition,
  the answer, partner reads, stage 275's g10 values, gate M on the written banks).
- **Smoke** (`smoke/`, not read as a result): 40 steps on each bank, seed 166, exit 0 and DONE; `bundle277.py`
  wrote trained and untrained bundles (1,000 rows, 8 units); `read293.py` read the blocks and the swapped code. The
  smoke runs' arguments differ from E10's only in bank, width, seed, steps and records, and for g09 neighbours. A dry
  run of `rules293.py` on the smoke reads, copied to five seeds, prints every line.
- The extra and missing entries described use stage 151's step A with its band, as stage 275's `score275.py` did
  (g09: brain, ventricle, burden, lr in; temporal borderline).
- **Started 14:11:** `run293.sh` (PID in `run.pid`, log `logs/run.log`) waits for stage 286's `run286.sh`
  (training until about 17:00, then its scoring), then trains Eg10's five runs side by side, then Eg09's five, and
  scores. At 0.3–0.8 s a step, each five takes 1.7–4.7 h, so results come about 21:30 to 03:30.

## Moved to Run:ai (21 Dec 15:30, before any run; no rule change)

- **Why:** the user asked, in another session, "why is 293 running on the PC? can we run it on runai?" and told that
  session to ask this one. On the PC the ten runs would end about 21:30 to 03:30.
- **Held on the PC:** `run293.sh` was stopped at 15:18, while it still waited for stage 286. Nothing had trained (no
  run or log under the pilot's names). Its `run.pid` is now `run.pid.stopped`.
- **What changes:** only where the runs train. Ten single-run jobs on Run:ai's V100s instead of the PC's 3090. The
  rules, the command, the seeds, the reader and the scoring on the PC stay the same. The GPU was already a plain
  explanation (item 6, hardware and seeds). C's blocks trained on CREATE's A100s, so the GPU differed before as well:
  3090 against A100 then, V100 against A100 now. The two E arms share one GPU type.
- **Files:** job293.sh c7476caf3b96 (one arm and seed; `run293.sh`'s train command, run from the cluster checkout's
  root with the PC's relative paths, so the recorded arguments match the PC's; a restarted run is moved aside with its
  log and trains again from step 0, as stage 288's job does), submit293.sh 845b352373e8, wait293.sh a4452c9e0900
  (copies the runs back when all ten are done, compares checksums, then runs `run293.sh score` on the PC).
- **Checks before submission:**
  - Stage 267's `warm.py` on the cluster is cee2a4d38d02. The 36 repo files it imports have the PC's checksums at the
    same paths.
  - The cluster's main bank has the PC's latents, lesion cells and graph. The masked banks go over by rsync, and every
    scan and manifest is compared by checksum with the PC's (gate M passed on the PC).
  - A 40-step mock of the cluster layout on the PC (scratch folder) ran the job for eg10 s166 and eg09 s167. It
    passed the done mark, a refused arm and a partial run moved aside. The mock runs' arguments differ from E10's only
    in bank, out, width, seed and neighbours, plus steps and records (40 and 20 there).
- **Submission:** waits for the user's OK. Ten V100 jobs, `burden-s293-eg10-s166` … `burden-s293-eg09-s170`, 8 CPU
  cores and 16 GB each (a trainer uses about 4.6 GB on the PC). The A100 nodes and h1–h3 are excluded, as in stage
  288. At 15:30 stage 288 held 19 of the 24 V100s until about 17:15, so about five start at once and five after that.
  At an estimated 1.5–2.5 h a run (not measured), results come about 19:30 to 21:00, plus about 40 minutes for the
  copy and the scoring.

## Approved (21 Dec 15:46)

The user, asked "Approve both moves: stage 293 on V100s, and stage 285's seeds 168–170 cancelled on CREATE and run
on A100s?", answered "Approve both". `submit293.sh` runs now (log `logs/submit.log`).
- **Submitted 15:48** (`logs/submit.log`, exit 0). Both masked banks were copied, and each scan, manifest and link
  matched the PC's. Ten jobs were created. Eg10 s166–168 and Eg09 s166–167 started at once on Tesla V100s, at
  0.26–0.29 s a step (about 1.5 h a run). The other five wait for V100s that stage 288 holds until about 17:00.
  `wait293.sh` (PID in `wait.pid`, log `logs/wait.log`) watches, copies back and scores. Expected about 19:30–20:00.
- **16:03, job states:** Run:ai's list and describe say `Failed` for all ten jobs, and for stage 285's three. The
  Phase Message is "There are issues with your connection to the cluster", and the state has not been updated since
  creation. Five jobs are training (steps 1,900–2,350 at 15:58). The other five each have a Pending pod with
  "Unschedulable … GPUs" events; eg10 s169 is pipelined to dgx1-a. They are waiting for V100s, not failed, so they
  are left as they are. `wait293.sh` only reports that column and waits for the ten DONE marks.
- **16:48:** all ten are training. Eg10 s169–170 and Eg09 s168 were at steps 3,000–3,250; Eg09 s169–170 had just
  started (step 100). The last runs should end about 18:20, with the scores about 19:00.

## Readings (21 Dec 18:36, against the rules above)

Scored 18:28 by `wait293.sh` (which ran `run293.sh score`): `run/rules.txt`, `run/rules.json`, `run/reads.json`. All
ten runs trained on Tesla V100s with no restart (`stage293/preempted/` on the cluster is empty). The runs and logs
came back with checksums matching the cluster's.

- **Gates:** M, W, T and L, X pass. InfoNCE fell from 10.2–10.8 to 3.6–4.5 (Eg10, 31-neighbour batches) and from
  7.6–8.0 to 1.4–1.6 (Eg09, random batches).
- **Rule B, Eg10:** burden in 5 of 5 (lower view .408–.435). **E's network reads burden's own part in g10.**
- **Rule N, Eg10:** E's median .415 against C's .103 (stage 275's g10 block), Δ +.311. Every E seed is above every C
  seed. **E's network reads more.** The rank condition holds by .0007: E's lowest seed (s169, .4079) against C's best
  (s168, .4072). The reader has fixed folds (seed 0) and both reads are in float64, so this order is not reader
  noise. But the verdict rests on that one C seed: .001 more there and rule N would say unresolved.
- **The answer for g10: the network is why.**
- **Rule B, Eg09:** burden in 5 of 5 (lower view .326–.367). **E's network reads burden's own part in g09.** Rule N
  for g09 waits for stage 285's five g09 blocks (four of its five runs were still training at 18:35). Beside:
  stage 275's g09 block read −.03 to −.00. Its 31-neighbour batches had stalled it, so that is not a fair partner.
- **Described, each block against C's for the same parcel** (lower view, medians over seeds 166–170):

  | parcel | brain | ventricle | burden | thickness | temporal | lr | sulcal |
  |---|---|---|---|---|---|---|---|
  | g10, C (stage 275) | .63 | .02 | .10 | .64 | −.02 | .93 | .56 |
  | g10, E | .46 | .04 | .42 | .32 | −.03 | .90 | .52 |
  | g09, C (stage 275, stalled) | −.01 | .32 | −.01 | −.02 | −.02 | −.02 | −.03 |
  | g09, E | .28 | .46 | .37 | −.00 | −.01 | .09 | −.02 |

  - In g10 E's network trades: it gains burden (+.31) but holds less thickness (−.33) and brain (−.17). Each E
    block still has every factor step A puts in its scan and none that step A leaves out (no extra or missing entry
    in any of the ten).
  - Burden's value: Eg10 .84–.86, Eg09 .80–.82.
  - Untrained floors, burden's own part: Eg10 −.02 to .01; Eg09 −.01 to .11.
  - **The swapped regional code** (stage 275's 128 units with Eg09's and Eg10's blocks put in; stage 96's readout):
    **complete in 5 of 5** (stage 286's R: 1 of 5; E10: 10 of 10). Burden's own part, weaker view, .644–.650 (R's
    median .24; E10's .64).
  - Also seen, not on the list above (weaker view, medians): against R, the swapped code holds ventricle .036 less
    (.826 against .861) and the same thickness (.942). The g10 trade costs nothing there, as other parcels carry
    thickness and brain. Against G128 it holds ventricle .10 less, sulcal .05 less, burden .04 less and thickness
    .06 more. Linear completeness: 1 of 5 (R 1 of 5, G128 5 of 5, E10 8 of 10).
  - The ventricle drop is odd, since E's g09 block holds more ventricle than C's (.46 against .32). A plain guess, not
    tested: the readout is one kernel over all 128 units, and 16 of them now carry burden, a direction that does not
    help it read ventricle. (Tested 22 Dec, stage 300's reader check: right about the reader. With a kernel per block
    the swapped code reads ventricle at .907 and R at .902, so the drop was the reader's.)
- **Expectations:**
  - Eg10 reads burden: right.
  - Rule N says E reads more: right, by the smallest margin.
  - Eg09 trains and reads ventricle: right. Burden in: right.
  - The swapped code reads burden nearer E10's: right. That it would not be complete in 4 of 5: wrong, it is
    complete in 5 of 5.
- **Plain explanations:**
  1. The network: the rule's answer for g10.
  2. Steps: C's blocks trained twice as long. That favours C, so it does not explain E's lead.
  3. Batches: the same for g10 (31 code neighbours each).
  4. Alone against together: still open. C's 16 blocks shared one gradient clip; each E run trained alone. Stage
     275's post hoc (C's g09 block alone, one seed) logged burden's value but not its own part, so it cannot settle
     this.
  5. The view of the parcel (a box with the mask as a channel, against the whole masked volume): not separated from
     the network here.
  6. Hardware (V100 against A100): not tested.

## Rule N for g09 (22 Dec 05:54; stage 285's five g09 blocks are read)

`rules293.py` unchanged, on the same `run/reads.json`, into `run/rules_g09.txt`; only g09's lines differ from `run/rules.txt`.

- **Rule N, g09: E's network reads more.** Burden's own part, lower view: E's median .365, C's .274 (stage 285, random
  batches in both), Δ +.091. Every seed is on one side: E's lowest .33, C's highest .29.
- **ANSWER g09: the network is why** (rule B 5 of 5 and rule N). The same answer as g10.
- The same limit as g10: C's 16 blocks trained together for 40,000 steps, each E block alone for 20,000.

## The PC copies of the two masked banks are deleted (22 Dec 09:17)

- The user, asked "Delete the PC copies of stage 293's two masked data sets (6.8 GB)?", answered "Delete them". /home had
  3.3 GB free before and 9.9 GB after.
- **Deleted on the PC only:** `bank_causal_nofield_fixedpos_g09` and `_g10`. Just before, all 14 files and 20 links were
  identical on the PC and the cluster (sha256), and no process, open file, link or newer stage used them. The main bank they
  link to was not touched.
- **They remain on the cluster:** `/nfs/home/nglazman/crl-2/multiview-crl/out/burden_feasibility_20261102/`, same names.
- **Kept here:** `banks/g09.manifest.json`, `banks/g10.manifest.json`, and `banks/files_sha256.txt` (every file's checksum and
  every link).
- **To restore:** copy the folder back from the cluster and compare it with `banks/files_sha256.txt`, or write it again with
  `mask293.py`. `run293.sh` and `submit293.sh` need the folders on the PC; the readers use only the bundles and codes.
