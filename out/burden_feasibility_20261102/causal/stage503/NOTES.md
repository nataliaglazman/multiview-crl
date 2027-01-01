# Stage 503: the second question asked about blends of two people

31 Dec 2026. One network (2 mm, seed 42), trained and scored in one cluster job (`burden-s503-blend-s42`, sent once 21:02, started by itself 21:25, done 23:00 GMT). JOB DONE; all gates pass; a second program agrees in every word (largest distance 1e-09). Rules: `RULES.md` (frozen 20:58; amendment 1 at 21:29). Full tables: `back/answer.txt`.

Approved by Natalia at about 20:25 GMT: "Shall I train that one network on the cluster: contrastive, also predicting the other scan, with people blended during training?"

## In one line

**HALF WAY, and in substance no gain: asking about the other scan doesn't work on these brain scans, blended or not. More copies are not worth it.**

## Result (272 new people)

| network | reading, both scans | T1 alone, FLAIR alone | T1-FLAIR agreement | reading at the usual agreement (.599) |
|---|---|---|---|---|
| usual contrastive | .268 | .269, .254 | .599 | .268 |
| the other scan's detail (attempt 24) | .293 | .277, .264 | .187 | .266 |
| **the same, asked about blends (this stage)** | **.286** | **.268, .258** | **.205** | **.260** |
| own scan's detail (LD, the draft's) | .323 | .315, .274 | .344 | .309 |
| shared part of its own detail (attempt 25) | .319 | .312, .273 | .392 | .302 |

1. Learned by heart? Word: **NO LONGER BY HEART** (see the next section: too kind).
2. a. Against attempt 24: **CAN'T TELL**, -.006 [-.013, +.000]. b. Against the usual network: **READS MORE**, +.018 [+.009, +.030].
3. Agreement: **LOWER**, -.394 [-.403, -.384].
4. Against LD at the same agreement: **WORSE**, -.049 [-.058, -.040].

- The gain over the usual network needs both codes side by side. One scan alone reads what it reads from the usual network (no intervals; not a question of the rules).
- At the usual network's agreement the gain is gone.
- Read from the codes: a change of brightness .57 (usual .59, LD .73), a move of the head .09 (usual .42 at this start, .26 over three; LD .68). So this question does not pay for style, as the theory says. What it costs is agreement.

## Learned by heart: what the numbers say

Error of the second question, each number's average taken out (1 = no better than the average person), T1's and FLAIR's code:

| | training people | new people |
|---|---|---|
| attempt 24, step 2,500 (its best) | .50, .49 | .80, .82 |
| attempt 24, end | .19, .17 | .83, .88 |
| this network, end | .27, .27 | .79, .81 |

- Blending weakened recall but did not stop it: .27 against about .80. "No longer" only means: no worse in new people than attempt 24 at its best.
- **Amendment 1 changed this word.** By the first version (errors as printed, 1.35 and 1.50 in new people) it is STILL BY HEART. The shift that all people share is .75 and .83 of the spread here, .48 and .52 in attempt 24 (moves alone). HALF WAY comes out with either version.
- **A correction to what was said before about attempt 24** ("worse than guessing the average", 1.06 and 1.15): most of the excess is that shared shift. Without it the answers are a little better than the average: .83 and .88.

## Why it doesn't work (my reading, not tested)

**Recall is not what holds it back.** Before recall sets in (attempt 24 at step 2,500) the reading is .285, with full recall .293, with blends .286.

**The question can hardly be answered in new people.** Share of the asked-for numbers that the codes tell in new people, T1 / FLAIR:

| question | told in new people | agreement | reading |
|---|---|---|---|
| the other scan's detail | .17 / .12 | .19 | .293 |
| the same, about blends | .21 / .19 | .20 | .286 |
| own detail (LD) | .53 / .50 | .34 | .323 |
| shared part of own detail | .76 / .82 | .39 | .319 |
| what the pairs share, random filters (stage 481) | .87 / .89 | .51 | .321 |

(First two rows with the averages taken out, the others from the printed errors, so at least that much.) The better a question can be answered in new people, the better T1 and FLAIR agree: five of five in order, one start each. A straight line from one scan's detail to the other's also gets only .15 to .22 (`blend_check.log`).

So what the two codes don't share here is mostly guesses about the other scan, not appearance. The remedy that keeps the idea ("only what both show") is to let the pairs choose what can be told, and ask each scan for that: stage 481's network, or the formula.

On drawn brains four times as many people made this question work (long appendix, "Whose detail?"). Blending two people is no substitute for more people.

## Expected against found

Right: 2b, 3. Wrong: 2a (BETTER 45%), IT WORKS (35%). 1: I gave NO LONGER 25%, by the amended measure. 4: WORSE had 35%.

## Limits

One start; 272 people who have judged many stages; the hand-picked detail (random filters not tested for this question); blends are odd scans; whether more people would help on ADNI is not known.

## Files

`run503.py` (training), `score503.py`, `recount503.py` (second program), `job503.sh`, `test503.py` (27 of 27), `blend_check.py`. On the cluster: `stage503/` and private `adni/stage503/` (weights, exports, rows of people). Here only group results: `back/`. Made-up rehearsal data: `/data/natalia/stage503_trial` (1.1 GB, can go with Natalia's yes).
