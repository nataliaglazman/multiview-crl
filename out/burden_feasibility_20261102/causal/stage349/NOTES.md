# Stage 349: do 1 mm scans leave less bias when tiny lesions are the common cause?

Rules written on 26 December 2026, before any run of this stage on real scans.
The user's OK: 26 December, 17:44 GMT, "Yes, run the causal test" on "Run one small causal test with the tiny spots, at 1 mm and 2 mm?".
One CPU job, no training, no commits or pushes. (346 to 348 are other work; this is the third step on from stages 340, 343 and 345.)

## Question
Stage 343: a reader with labels finds 4 tiny spots drawn into the real scans, and in T1 it finds many more of them at 1 mm (.61) than after blurring to 2 mm (.36). In FLAIR it finds them
at both (.86, .79). Stage 345: a contrastive network, which gets no labels, keeps none of them (.00) at either size.
If such spots drive both a treatment and an outcome, how much bias is left after adjusting for the contrastive code? How much less when the labelled reader's value stands beside it?
And is that less at 1 mm than at 2 mm?

## The simulated studies
- People: all 1,552 (1,121 training, 431 new). The bias is measured in the 431 new people.
- The common cause is the amount that stage 345 drew into the scans: Phi of the standardised (.6 brain volume + .8 own part), seed 343. The four spots of a person share it.
- Treatment and outcome are stage 304's (bias304.studies): treated with chance .1 + .8 sigmoid(amount), outcome = amount + treatment + noise. The true effect is 1. 1,000 studies.
- The adjuster is stage 323's gentler one ("a tenth"), as in stages 323 to 344. Bias left = the estimated effect minus 1, the mean of the studies.

## Adjusted for
1. nothing; 2. brain volume; 3. the true amount.
4. The contrastive code of stage 345 and brain volume: region g02, 32 units a scan, trained on these scans with random batches (the kind that gave stage 345's verdict), at each run's stopping
   point. 1 mm networks read 1 mm scans, 2 mm networks read blurred scans. Five runs each.
5. As 4, and what stage 343's labelled reader measures in the same scans. Every person's value comes from a fit without that person: new people from the fit on all training people,
   training people in five parts.
Each from T1 alone, from FLAIR alone, and from both.

## Rules
Gap = bias left at 2 mm minus bias left at 1 mm. Interval: 95%, 1,000 draws of the new people and of run numbers (the same run numbers at both sizes).

| Gap | Word |
|---|---|
| at least .02 and the interval is above 0 | 1 mm leaves less bias |
| at most -.02 and the interval is below 0 | 1 mm leaves more bias |
| the whole interval lies within -.02 and .02 | no difference that counts |
| anything else | cannot tell |

.02 is the line that the agreed rules of this test (step 3, in the doc) and stages 339 and 344 use for bias. Six words: the code alone (T1, FLAIR, both) and the code with the labelled reader
(T1, FLAIR, both). A word stands only if the second program (recount349.py: own people, own folds, plain regression in place of the kernel reader) gives the same one.

What we would say:
- 1 mm leaves less bias with the labelled reader in all three: when lesions are tiny and something trained with labels measures them, 1 mm scans make a causal estimate better. The size is
  always said with it: expected about .11 of an effect of 1 in T1, about .03 in FLAIR and in both.
- in T1 only: they matter when T1 is the only scan.
- in none: not even then.
- The code alone at 1 mm leaves less bias: unexpected after stage 345; look for an error first.

## Gates (if one fails, nothing is read)
- The labelled reader gives stage 343's four scores again, within .001.
- Every way of adjusting met the same simulated studies.
- With the true amount at most .03 is left. A code and reader whose people are shuffled remove at most .02.
- The two programs differ by at most .04 in any bias.

## Described, not judged
The labelled reader without a code; the usual adjuster; what the code removes beyond brain volume; what the reader removes beyond the code; the rule of cost (bias = bias with nothing
adjusted x share not read) beside what is found; how much one study varies.

## Known before the run
- The answer mostly follows from stage 343's scores through the rule of cost. The run checks that this holds beside a learned code, and gives the size of the bias.
- Expected from made-up people with stage 343's scores (sim349.py, 60 worlds, plain regression; bias at 1 mm / 2 mm): the code alone .48 / .48; with the labelled reader T1 .23 / .33,
  FLAIR .11 / .14, both .10 / .13. "1 mm leaves less bias" came out in 60 of 60 worlds for T1, 57 for FLAIR, 60 for both, and never for the code alone (there "no difference that counts" or
  "cannot tell"). When blurring takes nothing away it came out in 0 of 180 answers with the labelled reader.
- The labelled reader is told where the spots are, at both sizes. A real lesion tool would do worse.
- Four spots were picked in stage 343 on these same 431 people (the fewest that read .60 in both sharp scans), so the scores may be a little high.
- The spots are drawn, not real disease; one size (3 mm), one region, one dataset. 2 mm means blurred 1 mm scans.
- The single-spot version stopped first (stage 340), and no network kept the spots (stage 345). Any report must say so.

## Files and order
tiny349.py (the reader's values, the bias, the rules), recount349.py (second program), trial349.py (made-up people with known answers), mock349.sh (the whole job on made-up scans),
make_job349.py (writes job_tiny349.sh with the checksums), run349.sh (copies, submits once, waits, copies the group results back). sim349.py is in the project's files (one-mm-tests/stage349).
Cluster: adni/stage349/. What the reader measures per person stays in the pod's /tmp. Group results only; no subject ID.

## Record
26 December 2026, times in GMT.
- 17:44 the user's OK (above).
- 18:16 the trial stopped in its third case. The check in trial349.py was stricter than these rules: it failed whenever the two programs gave different words, also where "cannot tell" is a known
  answer. Only trial349.py was changed; the trial then passed (18:53).
- 18:32 the first mock ran the whole job from start to end, but it never interrupted it, because it counted parts by path and its folder lay under /tmp. Only mock349.sh was changed.
- 19:05 submitted once, while the second mock was still trying the restart of a killed job (run349.sh, RESTART_LATER=1). The job ran on one pod from 19:05:56 to 19:16:00 and was never moved.
- 19:32 the second mock passed: killed after 6 parts, the restarted job kept them and finished; a third start changed nothing; a changed file was refused.
- tiny349.py, recount349.py and the rules were not changed after they were written. result.json 2bb97c8126d4.

## Result
**With the labelled reader, 1 mm scans leave about half as much bias as 2 mm scans. With the contrastive code alone there is no difference.** All gates pass; the second program gives the same six
words, and no bias differs by more than .008. Bias left, 431 new people, 95% intervals of the gaps:

| Adjusted for brain volume and | Scans | 1 mm | 2 mm | 2 mm minus 1 mm | Word |
|---|---|---|---|---|---|
| the contrastive code | T1 | .520 | .520 | .000 [-.004, .004] | no difference that counts |
| | FLAIR | .522 | .522 | .000 [-.005, .004] | no difference that counts |
| | both | .530 | .532 | .002 [-.008, .013] | no difference that counts |
| the code and the labelled reader | T1 | .173 | .317 | .144 [.105, .184] | 1 mm leaves less bias |
| | FLAIR | .037 | .084 | .047 [.034, .061] | 1 mm leaves less bias |
| | both | .035 | .078 | .043 [.032, .056] | 1 mm leaves less bias |

Nothing adjusted .728, brain volume .515, the true amount -.003.
- The contrastive code removes nothing beyond brain volume (T1 -.005 [-.018, .009]; both -.015 [-.034, .005]), as expected after stage 345.
- The rule of cost holds beside a learned code: it says .163 / .303 for T1 with the reader (found .173 / .317) and .036 / .078 for FLAIR (found .037 / .084).
- The gaps are larger than expected (.10 in T1, .03 in FLAIR and in both). In T1 part of that may be chance: on blurred scans the reader scores .36 in the new people but .45 in the training
  people. With .45 the rule of cost would give a gap of about .09.
- The usual adjuster gives the same words' gaps: T1 .143, FLAIR .046, both .041.

What it does not show: that 1 mm helps the contrastive model, or that real lesions behave like this (see "Known before the run"). Any report says that the single-spot version stopped first and that
no network kept the spots.
