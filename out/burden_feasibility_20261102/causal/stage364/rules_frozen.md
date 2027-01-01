# Stage 364: stage 355's pilot again with three new training seeds: does the contrastive lead on planted spots hold?

**Status:** rules written 27 December 2026, before any of this stage's code, jobs or results. The words in "Rules" are the brief of the project's assistant (27 Dec 2026, 07:44 GMT), with N = 364.

**Approval.** On 27 December 2026, 07:43 GMT, the owner (Natalia) chose "Repeat both strengths" on the card "Repeat the planted-spot pilot to see if contrastive's lead holds?". The option read: "3 new runs per model at real contrast and at 4 times: 12 runs,
about 13 GPU hours, with new rules written first." Covered: at most 12 GPU runs of 20,000 steps and the CPU jobs to read them. **Not covered:** more seeds, longer runs, other strengths, commits, pushes. Other sessions' files and jobs are left alone.

**Both questions were fixed after the pilot suggested them** (stage 355, seed 42, read 27 Dec 02:18 GMT). Every report says so.

## Rules

**Runs.** 32 spots, stage 355's own banks at real contrast and at 4 times the contrast; contrastive (stage 333's set-up) and autoencoder (stage 353's choice, as in stage 355); seeds 1, 2 and 3; 20,000 steps. Only the seed differs from stage 355's
four runs. Seed 42 is not part of the test; it is shown beside, labelled as the pilot.

**Questions.**
- **A.** Real contrast, FLAIR: does contrastive read more of the planted amount than the autoencoder?
- **B.** 4 times the contrast, T1: the same.

Read exactly as in stage 355: own part given brain volume, the 431 people, step 20,000.

**Rule for each.** Gap = mean over the three seeds of contrastive minus autoencoder (paired by seed). Interval: squared standard error = that of the mean gap over 1,000 resamples of people (runs fixed) plus the variance of the three paired gaps / 3;
95% by Student's t with Satterthwaite's degrees of freedom.
- **"Contrastive leads":** gap at least .10, interval above 0, contrastive ahead in all three seeds, and contrastive's mean at least .10 above the untrained networks' mean in the same scan.
- **"The autoencoder leads":** the mirror image.
- **"No difference that counts":** the whole interval within -.10 and .10.
- **"Cannot tell":** anything else.

A and B are answered separately; no claim is made from one about the other. "Keeps" is used only for a run that reads at least .40 in both T1 and FLAIR; that count is reported per model and strength, described only.

**Described only:** the other two cells (T1 at real contrast, FLAIR at 4 times), every saved step, brain volume, contrastive's held-out matching.

**Gates:** stage 355's (training loss at least halves; a second program agrees within 1e-6; the scans' checksums are stage 355's), and each new run's settings equal its pilot partner's but for the seed. If one fails, nothing is read.

**Expected, before the runs:** A "contrastive leads" 75%; B 85%.

**Limits.** Same drawn amounts, places and people as the pilot, so this tests training luck only; 4 times the contrast is stronger than any real lesion group measured; the autoencoder's T1 read at 4 times was still rising at 20,000 steps, so a lead
means "at equal training length"; the untrained network already reads .69 in FLAIR at 4 times.

**Running.** A watcher as in stage 355 (never submits twice, stops at the first failed gate), at most two GPU jobs at once, none while a job of stage 350, 352 or 353 is waiting. The seeds in order, all four runs of a seed before the next. Gaps are not
read or reported before all 12 runs are done, so nobody can stop early on a good look.

## Where the rules leave something open (written before any code)

1. **Degrees of freedom.** V = P + S/3, with P the variance of the mean gap over the resamples of people and S the variance of the three paired gaps (divided by 2). df = V^2 / (P^2 / 430 + (S/3)^2 / 2): 430 for the 431 people, 2 for the three seeds.
2. **Untrained networks' mean:** the step-0 networks of the three seeds, built as stage 355 built them, read in the same scan and strength. With one seed the contrastive model and the autoencoder start from the same network.
   "The mirror image" includes this line for the autoencoder's own mean.
3. **Nobody sees a read early.** Stage 355's training job printed its reads at its end. Here the training jobs write only the codes and the training loss; one CPU job reads all 12 runs, after the last one is done.
4. **"Exactly as in stage 355" is checked:** the same CPU job first reads the pilot's four runs at step 20,000 again and must get stage 355's saved reads within 1e-6; otherwise nothing is read.
5. **The second program** is stage 355's own (recount_pilot355.py's reader) for the reads, plus its own count of both gaps, their intervals and the two answers. All agree within 1e-6, with the same words.
6. **The scans' checksums.** Stage 355 noted none. Those used are taken now from its banks, whose files are dated 26 Dec 22:00 and 22:03, before its first run (22:06). `banks.sha256`; checked before every run.
7. **Order.** Submitted in the order contrastive, autoencoder at real contrast, then the same at 4 times, seed 1 first. All four of a seed are submitted before the next seed's first; the next seed may start while the last one of the seed before still
   runs, so that two jobs stay busy.
8. **A run that fails is not replaced** (that would be a thirteenth). The watcher stops and I ask. A pod that Run:ai moves goes on from its last save and is the same run.
9. **Stage 355's other two gates are not gates here:** its networks without spots are the same files (at most -.005), and the untrained read stands in the rule itself.
10. **Added, described only:** both gaps with every negative read counted as 0, because a read below 0 would otherwise add to a lead.
