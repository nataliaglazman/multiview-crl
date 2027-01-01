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

---
Everything above this line is the rules as frozen in `rules_frozen.md` (sha256 d46594667b4f..., 07:46 GMT). Below: what happened.

## Trial (27 Dec, `mock364.log`, first round `mock364_first.log`; `test_auto364.log`)

- On made-up scans, processor only: a contrastive run killed after a save and continued, an autoencoder run, every refusal (other scans, another jitter, another seed, no pilot partner), both models start from the same network at a given seed, the training jobs print
  no read, nothing is read before all twelve are done, and in two made-up worlds the right words come out ("contrastive leads" and "the autoencoder leads", twice each). The four words are also tried case by case (`test_judge364.py`).
- **The first round failed on my made-up codes, not on the jobs.** With a strong signal and fewer people (174) than columns (513) the second program's plain matrix inverse is off by up to 1e-4, over the limit of 1e-6. The same step through a singular
  value decomposition agrees to 1e-16 on the read I tried that was off. On the real people (about 1,240 for 513 columns) stage 355 had 5e-14. I made the made-up signal weaker (`world364.py`, 3 to .7). No code of the stage and no limit changed.
- The watcher against a made-up cluster passes: twelve runs in order, two at once, no read before the last one ends, nothing while a job of stage 350, 352 or 353 waits, a failed run, a lost login, a second start.

## The runs

- **Started 27 Dec, 08:02 GMT** by the watcher (`auto364.sh`, log `wait.log`, process number in `wait.pid`). First two submissions 08:03 GMT: `burden-s364-con-32-s1` and `burden-s364-ae-32-s1`, both on V100s as the pilot's.
- **27 Dec, 12:25 to 13:31 GMT: the Run:ai login had expired.** The watcher waited, as built (11 tries, one every 6 minutes); one of the two places stood empty for 66 minutes. No submission was tried and none failed, and the run that was going (ae_32x4_s2) finished.
  The owner renewed the login at about 13:29; the watcher went on by itself at 13:31 (con_32_s3). It was not restarted. Every log shows one start. Eight of twelve runs were done at 13:34; no read exists.
- **All twelve runs done 27 Dec, 16:39 GMT**, none failed; read by one job (`burden-s364-score`), done 17:16 GMT.

## Result (27 Dec 2026, 17:18 GMT; `out/result.txt`, `out/result.json`; seeds 1, 2, 3)

Both questions were fixed after the pilot (seed 42) had suggested them.

| question | contrastive | autoencoder | untrained | gap [95%] | per seed | answer |
|---|---|---|---|---|---|---|
| A. real contrast, FLAIR | .303 | .005 | .053 | +.299 [+.216, +.381] | +.343, +.265, +.288 | **contrastive leads** |
| B. 4 times the contrast, T1 | .767 | .090 | .161 | +.677 [+.533, +.820] | +.738, +.701, +.590 | **contrastive leads** |

- **Gates: all pass.** Training losses fell to a quarter or less; every run's settings equal its pilot partner's but for the seed; the scans are stage 355's; its four runs read again within 6.6e-14; the second program agrees within 9e-14 with the same answers.
- **Described only, the other two cells.** T1 at real contrast: neither model reads anything (contrastive -.10, autoencoder -.01, untrained .00). The gap there, -.093 [-.180, -.005], is only the contrastive read being below 0 (0 with negative reads
  counted as 0). FLAIR at 4 times: .861 against .807, gap +.055 [+.018, +.091], with .719 untrained.
- **Runs that keep the spots (at least .40 in both scans), described only:** real contrast none of 3 for either model; 4 times the contrast contrastive 3 of 3, autoencoder 0 of 3.
- **The networks are trained** (described only): brain volume T1 .985 to .994, FLAIR .928 to .937 in all twelve; held-out matching of the contrastive runs 1.000 at the end.
- **Every saved step** (described only): contrastive FLAIR at real contrast climbs from .07-.12 at step 2,000 to .27-.33. The autoencoder's T1 read at 4 times starts at .12 to .23 untrained, falls to about 0 early in training, then rises again slowly to .01, .07 and .19.
- **What it shows:** the pilot's lead was not one lucky training seed. **What it does not show:** a lead in new people, places or amounts (all are the pilot's); that the contrastive model keeps spots of real contrast (none of 3 does: T1 reads nothing and
  FLAIR a third of what a labelled reader gets, .30 of .93); a lead after longer training of the autoencoder.
- Expected before: A "contrastive leads" 75%, B 85%. Both happened.
