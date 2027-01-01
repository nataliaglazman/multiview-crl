# Stage 308: do region networks win back what the shortcut takes?

Rules written 22 December 2026 at 10:33 GMT, before any code or training of this stage. Desktop session b0feb7a8, a fork of session
43e31927. Asked "Want me to write the rules for training region codes on the simulated scans with the random lesion?", the user: "yes".
That covers the rules only. Nothing is built or submitted until the user says so.

## Question

Stage 307: an easy cue that both scans show (a lesion at a random place) makes a whole-brain contrastive code hold sulcal width,
cortical thickness and ventricle size less well. That doubles the bias of a treatment-effect estimate. Do networks that each see one
region of the brain win this back? If they do, is it because of the regions, or would any set of small networks do?

**Words used here.**
- *Shortcut scans:* `bank_causal_nofield`, each person's lesion at a random place. *Plain scans:* `bank_causal_nofield_fixedpos`, every
  lesion at the same place. The people and their factors are the same in both (checked).
- *Whole × 1:* one network that sees the whole brain, 128 units a scan.
- *Regions × 16:* 16 networks, 8 units each, side by side (128 units). Each sees one of stage 151's 16 regions. The rest of its scan is zero.
- *Whole × 16:* 16 networks, 8 units each, side by side (128 units). Each sees the whole brain. They differ only in their random start.
- *Own part:* what a factor carries beyond its causes in the graph, as R² on held-out people.
- *Study:* one simulated treatment study on the same 1,000 test people, true effect 1. *Bias* is the mean estimate minus 1. *One study's
  error* is the typical (root mean square) miss of a single study.
- *Unread share:* 1 − R² for what drives treatment and outcome in a study, read from the code. *Price:* the bias with nothing from the
  scans adjusted for (.62). *Cost rule:* bias left = price × unread share.
- *The loss:* the bias of whole × 1 on shortcut scans minus its bias on plain scans.

## Already known (before these rules)

Both scans, six factors other than lesion burden (stage 307's studies). Own parts:

| Code | Scans | Ventricle | Thickness | Sulcal width | Unread share | Bias | One study's error |
|---|---|---|---|---|---|---|---|
| One narrow network, 12–16 units (19 codes, stage 307) | shortcut | .71 | .64 | .41 | .161 | .114 | .149 |
| **Ten of those side by side (2 sets)** | shortcut | .89 | .83 | .81 | .063 | .030 | .186 |
| One narrow network, 10 units (15 codes, stage 307) | plain | .90 | .87 | .86 | .051 | .053 | .097 |
| Whole × 1 (stage 286's G128, 5 codes) | plain | .95 | .92 | .94 | .027 | .021 | .102 |
| Regions × 16 (stage 300's ER, 5 codes) | plain | .92 | .90 | .90 | .035 | .026 | .118 |

- **Joining networks already wins back most of what one lost** (second row, saved codes, computed today). So regions have to be compared
  with the same number of whole-brain networks. Without that, a gain could come from having many networks.
- How far the bias falls depends on the effect learner. With penalties tuned by cross-validation, ten networks leave .095 and one leaves
  .123 (60 studies).
- **Which learner to trust.** With the true factors given as well, the benchmark's learner (fixed penalties) leaves .010 or less at this
  width. The tuned one leaves .023 to .059 (60 studies). So the fixed one judges, and the tuned one is reported beside it.
- On plain scans regions cost nothing clear: +.005 [−.002, +.012] against whole × 1.
- **Where the cue is.** In one deep region (g09) 82–84% of people have a lesion. In each of the other 15 it is 6–25%. The ventricle is
  read from g09 only (stage 300). Sulcal width and thickness change every region.
- This network was never trained on the shortcut scans, whole or by region. Stage 307's narrow codes come from the main recipe's network.
- Rows 2, 4 and 5 give the bias over 400 studies, rows 1 and 3 over stage 307's 100. Scripts and outputs: `prior/`.

## Design

| | Plain scans | Shortcut scans |
|---|---|---|
| Whole × 1 | 5 codes exist (seeds 166–170) | 3 to train (seeds 166–168) |
| Regions × 16 | 5 codes exist (seeds 166–170) | 3 to train, 16 networks each (seeds 166–168) |
| Whole × 16 | not needed | 3 to train, 16 networks each (seeds 1001–1016, 1017–1032, 1033–1048) |

- **Network and training:** stage 300's command in every cell (E's network, the scan alone, contrastive loss only, 20,000 steps, batches of
  similar people). Region g09 keeps its random batches, as in stage 300, because the other kind stalls it. Only the bank, the seed and the
  width change.
- **Main measure:** bias over 400 studies (stage 307's 100, seeds 0–99, and seeds 100–399), both scans' codes plus the three non-image
  covariates, the benchmark's estimator unchanged. The six factors other than burden drive treatment and outcome.
- **Reading:** stage 300's reader, with one kernel for each block of 8 units. Whole × 1 is cut into 16 blocks of 8.
- **Intervals:** 95%, 10,000 draws over the codes within each group and over the studies together (`default_rng(308)`). The people stay
  fixed. On existing codes 400 studies give half-widths of .007 to .015, inside the .02 margins.

## Rules

1. **Is there a loss to fix?** The loss is .03 or more, with its interval above 0. If not, the stage stops here.
2. **Do regions win it back?** On shortcut scans the bias of regions × 16 is lower than that of whole × 1 by .02 or more, with the interval
   above 0, and by at least half of the loss.
3. **Is it the regions?** On shortcut scans, bias of whole × 16 minus bias of regions × 16. *Regions do better:* .02 or more, interval
   above 0. *Joining does better:* −.02 or less, interval below 0. *No clear difference:* anything else.

| Rule 1 | Rule 2 | Rule 3 | Verdict | What the paper may say |
|---|---|---|---|---|
| no | – | – | **Nothing to fix** | A whole-brain network with 128 units loses little to this shortcut. |
| yes | yes | regions do better | **Regions fix it** | Giving each region its own network wins back at least half of the loss, and more than the same number of whole-brain networks does. |
| yes | yes | no clear difference | **Many small networks fix it** | The same gain, but 16 whole-brain networks do it too. No claim that regions are special here. |
| yes | yes | joining does better | **Joining fixes it better** | Train several whole-brain networks and join them. |
| yes | no | not read | **Regions do not fix it** | Said plainly, with the table below. |

**Factor by factor** (reported beside the verdict, no part in it). *Lost:* whole × 1 reads the own part at least .10 lower on shortcut
scans than on plain ones, interval above 0. *Won back:* regions × 16 recover at least half of that, interval above 0.

**Always reported beside the verdict:** one study's error (if regions × 16 have more than whole × 1 by .02, the claim says so), the tuned
learner, the unread share and what the cost rule predicts, one scan at a time, lesion burden, and how well each code holds the lesion's place.

## Steps

Each step needs the user's own yes. The looks after steps 1 and 2 can stop the stage. They cannot give a verdict of "yes" early.

1. **Four runs:** whole × 1 on shortcut scans (three seeds) and the first network of whole × 16. Rule 1 is read. Stop if it fails.
2. **31 runs:** regions × 16 for one seed, and the other 15 networks of the first whole × 16 code. Stop with "regions do not fix it" if the
   regions win back less than a quarter of the loss.
3. **64 runs:** the other two codes of each kind. Then rules 2 and 3 are read once, on all three codes.

## Checks that must pass before anything is read

1. Each region's scans equal the whole scans inside the region and are zero outside it.
2. The trainer is stage 301's copy (sha 74919e5963e4), masking on the fly as in stage 305. It repeats the first 500 steps of a stage 300
   run (g00, seed 166, plain scans): the same loss lines. If not, it must match 500 steps on stage 293's masked copy in the same job.
3. Every run ends at step 20,000 with finite units, the right number of them, and the 1,000 test people in order.
4. The scorer repeats the saved bias and own parts of the existing codes (within 1e-6).
5. With the true factors given as well, each group's bias is within ±.03. A group that misses this gets no word from its bias.
6. Made-up codes with known losses get the right words from all three rules, before any real run is read.

## Expected, fixed now

- The loss is about +.04 (between .02 and .07). Rule 1 passes: two in three.
- Regions × 16 on shortcut scans: bias about .04. Sulcal width and thickness come within .05 of their plain-scan values. The ventricle
  stays about .10 lower, because its region is the one with the cue.
- Rule 2 passes, if rule 1 does: about even.
- Rule 3: "no clear difference" seven in ten, "regions do better" two in ten.
- So the full "regions fix it" has less than a one in ten chance. The likeliest good result is "many small networks fix it".

## Cost

- Four runs share one V100. My estimate is about two hours for the four, three and a half at most (stage 305's larger ADNI scans took .56
  to .58 s a step, four side by side). Step 1 gives the real time.
- Step 1 is one GPU job, step 2 is eight, step 3 is sixteen: 99 runs, about 50 GPU-hours if all of it runs.
- No masked copies are written. About 4 GB of checkpoints on the cluster, and less than 50 MB of codes on the PC. All data are simulated.

## Limits

- One simulator and one cue. Nothing here is about ADNI.
- A region still sees the cue in the people whose lesion falls in it.
- Region g09 trains with random batches, the other networks with batches of similar people.
- The plain-scan whole × 1 codes were trained on the PC's GPU, the rest on V100s.
- Three codes a group make the interval over codes rough. Each code's own value is reported.
- Left out: an autoencoder trained on the shortcut scans. Tools made for lesions are left out too (HANDOFF.md section 9).
