# Stage 306: does a wide enough autoencoder catch up with the contrastive code?

Rules written 22 December 2026 at 09:50 GMT, before any run of this stage. Desktop session 43e31927. The user: "yes, write the
rules for the wider autoencoders", after asking what the contrastive loss gains "if it barely does better than the autoencoder on
all these causal measures". **Nothing is built or submitted until the user has checked these rules.** Simulated scans only.

## Question

With 10 units, adjusting for the contrastive code leaves about half the bias that an autoencoder's code leaves. Is that because
of the loss? Or did the autoencoder have too few units and too little training?

**Words used here.**
- *Unit:* one number of a code. Widths are per scan. *Both scans:* the T1 code and the FLAIR code side by side.
- *Own part:* what a factor carries beyond its causes in the graph. It is *held* if it can be read from the code with R² of at least
  .40 on held-out people.
- *Principal components:* the best possible linear autoencoder. It is computed directly, with no training.
- *Average bias:* the mean estimate minus 1 (the true effect), over many simulated studies of 1,000 people.
- *One study's error:* how far a single study typically lands from the truth (RMSE). It holds the bias and the noise.

## What is already known (worked out before these rules, on saved codes; `prior/`)

**1. Stage 136's verdict is weaker than it looks.** It tried 16 units and read "the objective, not the width". But:
- Going from 8 to 16 units cut its rebuilding error by only 7% / 6% (T1 / FLAIR). Principal components gain 31% / 34%.
- The error was still falling when training stopped: about 16% lower over the last three checks than over the three before.
- So those runs barely used their extra units.

**2. Principal components catch up on average at 64 units, with both scans.**

| Both scans | Burden's own part, R² (kernel / straight-line reader) | Average bias, 100 studies | One study's error, 250 people | Graph F1, 50 studies |
|---|---|---|---|---|
| Principal components, 16 units | −.09 / −.03 | .129 | not run | .838 |
| 32 units | .25 / .09 | .092 | .319 | not run |
| 64 units | .49 / .48 | .054 | .319 | .908 |
| 128 units | .60 / .62 | .036 | .348 | .896 |
| Contrastive, 10 units | .67 / not run (ten codes) | .062 | .204 | .913 |
| Contrastive, simpler network, 128 units | not run | .033 (200 studies) | .211 | not run |
| Autoencoder, 10 units (20,000 steps) | −.04 / not run (ten codes) | .113 | .276 | .813 |
| Autoencoder, 16 units (20,000 steps) | −.03 / not run (five codes) | .106 | .256 | .815 |

- **So one claim is already ruled out:** "an autoencoder loses lesion burden whatever its width".
- **One lead is left:** in a study of 250 people, the wide linear code's error is 1.6 to 1.7 times the contrastive code's. Contrastive
  codes of 32 and 128 units pay no such price (1.02 and 1.04 times).
- **The likely reason is what the units carry.** Only .26 to .35 of the linear code's spread can be predicted from the other scan's
  code. The rest is that scan's own look, such as contrast and noise. In contrastive codes .94 to .99 can be, at every width, and
  in the 10- and 16-unit autoencoders .76 to .79. This is the second half of Yao et al.'s theorem: the code holds nothing that
  belongs to one scan only. That it causes the larger error is not tested.
- With one scan, principal components come level in T1 only at 128 units (.068 against .074). In FLAIR rule 2 below would read "partly" at 64
  and at 128 units (.084 and .077 against .073).

**3. The headline gap was too large.** Stage 304's quick check S used ten simulated studies and gave .06 against .14 (10 units, both scans). 100 studies give .062
against .113, a gap of .051 [.039, .063]. "About half" still holds.

## Design

- **Runs:** autoencoders with 32, 64 and 128 units, five each (seeds 76–80, as stages 99 and 136).
- **Same as stage 123 and 136:** the data (`bank_causal_nofield_fixedpos`), the encoder, one decoder per scan, the loss, batches of 32.
- **Changed, to give the autoencoder its best chance:** 60,000 steps, not 20,000. The learning rate stays at 1e-4 for 30,000
  steps, then falls in a straight line to zero. A copy is kept at step 20,000, which is what the contrastive codes had.
- **Compared with:** the ten contrastive codes of 10 units that exist (stage 97's recipe, seeds 66–75). Nothing contrastive is trained.
- **One limit of the network:** its last hidden layer has 100 units, so a 128-unit code holds at most 100 independent numbers.
- **Why not wider than 128:** at 256 units per scan the kernel reader itself fails. It reads burden at .43 even with the contrastive
  code placed beside, against .64 at 128 units.

## Rules, read for each width on its own

Intervals are 95%, resampling codes and studies, 10,000 draws. The gap is the autoencoder minus the contrastive code.

| Rule | Measure, both scans | Good for the autoencoder | Bad for it | Otherwise |
|---|---|---|---|---|
| 1. Does it hold lesion burden? | Own part at .40 or more, by the better of the two readers | 4 or 5 of 5 codes: **holds it** | 0 or 1 of 5: **misses it** | not settled |
| 2. Is the bias as small? | Average bias on 200 new studies (task seeds 100–299), with the penalties the paper uses | interval ends below .025: **caught up** | gap at least .025, interval above 0: **still behind** | partly |
| 3. Is it as easy to use? | One study's error with 250 people, 40 new studies, penalties tuned by cross-validation; ratio to the contrastive code | below 1.10, interval ends below 1.25: **as easy** | at least 1.25, interval above 1: **harder** | not decided |
| 4. And with one scan? | Rule 2 for T1 alone and for FLAIR alone | caught up in both: **the one-scan lead is gone** | still behind in both: **the lead stays** | partly |

The line of .025 is half of today's gap (.051).

**What the answers mean, fixed now**

| Rule 1 | Rule 2 | Rule 3 | Reading | The paper may say |
|---|---|---|---|---|
| holds it | caught up | as easy | It only needed width | A contrastive code needs 10 units where an autoencoder needs this many. Nothing more. |
| holds it | caught up | harder | Same content, harder to use | The contrastive code's gain is what it leaves out: with few people, one study is more precise. |
| misses it | still behind | any | Still misses it, **if gate T passes** | With the same encoder and this many units, the autoencoder loses lesion burden. Principal components do not. |
| misses it | still behind | any | Not a fair test, if gate T fails | Nothing new. This autoencoder did not use its units. |
| anything else | | | Mixed | The numbers, with no claim. |

## Gates

- **T, trained enough.** The mean rebuilding error on the 400 validation people is no higher than principal components' with as many
  units, in both scans (×10⁻⁴, T1 / FLAIR): 31.3 / 28.1 at 32 units, 19.8 / 17.3 at 64, 15.9 / 13.7 at 128 (100 components,
  because of the hidden layer). If T fails, a miss is not blamed on the loss. A catch-up still counts.
- **R, the reader copes.** With the 10-unit contrastive code placed beside the wide code, burden still reads .40 or more. If not, rule 1
  is not read at that width.
- **S, the adjustment copes.** With the true factors added at the code's own scale, the average bias is at most .03 either way (principal components:
  −.002, .006 and .013 at 32, 64 and 128). If not, rules 2 and 4 are not read at that width.
- **P, it repeats.** The scorer repeats the saved estimates of stage 304's quick check U2 within .0001. The trainer, with its new options
  off, repeats `ae_bank.py`'s first 200 losses exactly. A run stopped and resumed ends as an unbroken one does.

## Can the rules see it? (known codes, studies this stage will not use; `prior/power306.txt`)

| Known case | Rule 2, gap | Verdict | Rule 3, ratio | Verdict |
|---|---|---|---|---|
| Contrastive, 32 units | −.016 [−.029, −.003] | caught up | 1.02 [.90, 1.16] | as easy |
| Contrastive, simpler network, 128 units | −.035 [−.046, −.024] | caught up | 1.04 [.86, 1.20] | as easy |
| Principal components, 64 units | −.004 [−.020, +.011] | caught up | 1.56 [1.31, 1.86] | harder |
| Principal components, 32 units | +.039 [+.026, +.052] | still behind | 1.56 [1.32, 1.84] | harder |
| Autoencoder, 16 units | +.047 [+.036, +.057] | still behind | 1.26 [1.09, 1.44] | harder |

Every verdict is the one the known case calls for.

## Expected, fixed now

- **64 units:** if gate T passes, "same content, harder to use" (confidence moderate). Gate T is close to a coin toss, because 8 to 16 units
  barely lowered the error before.
- **32 units:** misses burden, still behind or partly (moderate).
- **128 units:** as 64, but gate T is more likely to fail (low).
- **Rule 3:** harder at every width (high). **Rule 4:** the one-scan lead stays or is partly left at 64 units (moderate).

## Order and cost

- **First, 64 units:** one A100 job of five runs. Stages 123 and 136 took 1.7 to 3.6 hours for 20,000 steps, so expect 5 to 11 hours.
- **Then only what is needed.** If 64 units catch up, 128 is not needed, and 32 only says how few units do. If 64 units are still
  behind, 128 is next. Each is one more job of the same size.
- **Optional, 10 units with the same long training** (five runs, seeds 66–70). It would show how much of the paper's headline gap is
  short training. It changes no rule above.
- **To build first:** a copy of the trainer (long schedule, the kept copy, resume after a stop), a job script, the scorer and its tests.
- **Every submission needs the user's OK.**

## Added 22 Dec 10:03, before any run of this stage existed

- **Rule 3 now uses 200 studies of 250 people, not 40.** They are task seeds 200–249, each on four separate groups of 250 people (one split of the
  1,000, seed 306). Reason: on 40 studies (task seeds 100–109) the scorer could not decide two known cases: contrastive 32 units, ratio 1.07
  [.94, 1.26], and autoencoder 16 units, 1.21 [1.06, 1.34]. The lines (1.10 and 1.25) stay. The number was set once, before anything was
  read on the new studies.
- **Described measures:** one study's error with 1,000 people on task seeds 100–119, the graph on 100–149.
- **Known cases on the scorer's own studies** (200 studies for rules 2 and 3; read after the job was submitted, before any of its runs had a
  result; `run/known_200.txt`): contrastive 32 units, "it only needed width" (rule 3: 1.03 [.96, 1.10], as easy). Principal components 64 units, "same
  content, harder to use" (1.43 [1.31, 1.55], harder). Autoencoder 16 units: misses burden, still behind (gap .049 [.039, .060]); rule 3 is 1.20
  [1.13, 1.29], not decided, because it lies between the two lines. That verdict does not enter its reading.
- **Gate P, trainer: passes** (`run/gate_p.txt`; the PC's CPU, 64 units, a small cut of the bank, batch 2). With its new options off,
  `train306.py` gives `ae_bank.py`'s run exactly: 11 evaluations and 91 saved tensors after 200 steps. A run killed twice and continued ends as
  the unbroken one, exactly, with the falling learning rate and the kept copy.
- **Rehearsal of the job: passes** (`run/rehearse306.sh`; two seeds, 40 steps, the cluster's own scripts). It was killed part-way, continued
  from the last saves with the same command, and wrote all four code files. A finished job that starts again does nothing.
- **One extra check inside the job, not a gate:** 16 units, seed 76, 2,000 steps, against stage 136's run of the same seed. If the two differ, the
  size of the difference is reported, because an A100 may not repeat itself exactly.

## Submitted 22 Dec 10:03:41

One Run:ai A100 job, `burden-s306-c64`: 64 units, seeds 76–80 (the user: "yes, build and submit the 64-unit runs"). It started at 10:03:55 on an A100 with
40 GB. If Run:ai moves it, each run continues from its last save, at most 1,000 steps back. Log: `stage306/logs/c64.log` on the cluster. Nothing
else is approved: not 32 or 128 units, not the 10-unit long training.

## State at 13:45, 22 Dec (from the run logs; nothing of rules 1 to 4 has been read)

- **Moved once, and it continued.** The five runs began at about 10:25, after the check below. The job lost its GPU at about 12:28 and got another 40 GB
  A100 at 13:33:42. Every run went on from its last save (steps 10,000, 10,000, 17,000, 10,000 and 12,000), so 350 to 850 steps were done twice.
- **Slower than expected.** .41 to .67 s a step before the move, .33 to .50 after it. The end is now expected at about 20:00, or 23:00 at the
  morning's speed, and later if the job moves again.
- **The check inside the job says DIFFERS, and the cause is the graphics card.** 16 units, seed 76: equal to stage 136's run at step 0, and at step 2,000
  validation T1 .01296 against .01232, FLAIR .01892 against .01887. On the PC's RTX 3090 the original trainer run twice differs from itself (82 of 91
  tensors after 30 steps). With the card forced to repeat itself, the original and the copy are equal in all 91 (`run/gpu_repeat.txt`). The job's
  log agrees: the same run at the same step, before and after the move, differs in the fourth decimal. So on a GPU a moved run is as good as an
  unbroken one, but not the same digit for digit. Gate P's exact repeats hold on the CPU.
- **The extra units do not help yet.** Rebuilding error (gate T's measure, ×10⁻⁴, T1 / FLAIR, mean of five runs) at step 10,000: 64 units 64.8 / 69.2, 16 units
  (stage 136, same seeds) 67.4 / 69.4. Gate T needs 19.8 / 17.3 at the end. The learning rate starts to fall only after step 30,000.
- Run:ai says "workload not found" while the job trains. Stage 295's `a10-8-a` was in the same state on 21 December and still restarted by itself.

## State at 12:43, 23 Dec: the job has stopped (from the run logs; nothing of rules 1 to 4 has been read)

- **Stopped at about two thirds.** Run:ai started the job six times on 22 Dec (10:03, 13:33, 14:25, 16:47, 17:14, 17:51). It last wrote at 19:36,
  is now listed as Failed and has no pod. No run left an error line, so the cause is unknown.
- **Steps reached, of 60,000:** seed 76 38,000; 77 43,300; 78 45,050; 79 40,250; 80 44,000. Every run has its `resume.pt`, saved every 1,000 steps.
- **Gate T will probably fail.** Rebuilding error, T1 / FLAIR, in units of .0001: about 31 to 32 / 38 (seed 76 at 38,000, seed 80 at 44,000). The gate asks
  for 19.8 / 17.3.
- Carrying on needs a new submission (`submit306.sh` refuses a job name, folder or run that exists) and the user's OK. The watcher on the Mac had ended
  with its session; its last look was at 17:20 on 22 Dec.

## Described, no rule

The copy at step 20,000. Each factor's own part, and codes with none missing. The graph score (F1) on 50 studies. One study's error with 1,000
people. How many directions the 128-unit code uses. Contrastive codes of 32 units, and of 128 in the simpler network.

## Limits

- One simulated dataset with 7 factors, where lesion burden is the faint one. It says nothing about ADNI.
- One encoder, which averages over the whole brain. Another encoder could use its units better.
- Rule 3 depends on how many people a study has. With enough people the difference should shrink.
- The principal components row is one fit. It was seen before these rules, so it is background, not a result of this stage.

## Files

Writes `causal/stage306/` and, on Run:ai, `stage306/` and its own runs. Reads stages 96, 99, 123, 136 and 304 without changing them.
`prior/`: the calculations above (`pca306_pc.py`, `size306.py`, `adj306.py`, `known306.py`, `lacks306.py`, `headline306.py`, `last306.py`,
`power306.py`, `extra306.py`, their outputs, and the principal components codes of the 1,000 simulated test people).

## Restarted 25 Dec, 15:10, by the project thread "Explain autoencoder's both-scan catch-up"

- The user, asked "Shall I restart those five runs? It's one A100 GPU job ...": "Sure". Job `burden-s306-c64b` (`run/restart306.sh`), the same script and arguments; each run continues from its last save (steps 38,000 to 45,000 of 60,000). No rule changed.
- **Why the first job stopped:** Run:ai says "Job has reached the specified backoff limit". It was moved six times and the default limit allows no more. The new job allows 20.

## Result, 64 units (training ended 25 Dec 18:00; scored on the PC 26 Dec 00:15, project thread "Explain autoencoder's both-scan catch-up")

**No claim by the rules. Two gates fail (T and P), and with every gate passed the reading would still be "mixed: the numbers, with no claim" (burden missed, bias "partly").**

| 60,000 steps, both scans | Autoencoder, 64 units | Contrastive, 10 units | |
|---|---|---|---|
| Rule 1, burden's own part, five codes | -.00, .01, -.02, -.02, -.03 | | misses it |
| Rule 2, average bias, 200 studies | .082 | .067 | gap +.016 [.001, .030]: partly |
| Rule 3, one study's error, 250 people | .256 | .199 | ratio 1.29 [1.21, 1.37]: harder |
| Rule 4, one scan, T1 / FLAIR | .111 / .116 | .081 / .078 | gaps +.030 and +.038, both above 0: the lead stays |

- **Gate T FAILS:** rebuilding error 26.7 / 34.1 against 19.8 / 17.3 for principal components. So the miss is not blamed on the loss.
- **Gate P FAILS on this PC:** largest difference 8.1e-4, line 1e-4. The rules were scored on the Mac before. The difference is only in the 128-unit contrastive code (`pc/run/gate_p.txt`; mean over its 20 studies 2e-6), which enters no rule; the 10-unit
  contrastive code repeats within 4e-8, and the known case of 32 units repeats every printed number. The gate is reported as failed, not waived. A formal pass would need the scoring repeated on the Mac.
- **Described:** at the copy of step 20,000 the gap is +.030 [.015, .045] and burden is missed too. On the same 200 studies the 16-unit autoencoders' gap was .049 [.039, .060] (`run/known_200.txt`). So more units and longer training close about two thirds of
  the gap in bias without bringing burden back. Principal components of 64 units hold burden (.49), so 64 numbers a scan are enough to carry it.
- **Expectation against result:** gate T was called a coin toss; it failed. Rule 3 "harder" (high confidence) was right. Rule 4 "stays or partly" was right.
- **Files:** `pc/` holds the scorer with its folder paths changed for the PC and nothing else (`pc/run/go.sh`), and the rule texts. 32 and 128 units are not trained and not approved.
