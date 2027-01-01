# Stage 407: does changing the scan show what a code has missed?

Simulated brains only. No training, no cluster job, no push. Written before any number of this stage exists for the codes below.

**Asked and approved:** Natalia, 28 Dec 2026, 15:58 GMT, card "Try this check on the networks you already have, without training?", answer
"Yes, try the check": "First the paper's 100 simulated codes, where the misses are known, then the ADNI networks with drawn spots. Rules first,
group results only."

## Question

Can we tell from a network alone, without any person's factors, that its code has missed something? We draw people again with one factor
changed and everything else kept, and see how far the code moves, compared with how much codes differ from person to person.

## Codes

- **Part 1 (the verdict):** the 100 codes of 8 units on `bank_causal_nofield_fixedpos`: `runs()` in `causal/stage373/roster.py` (80) and `extra()`
  in `causal/stage373/extra_runs.py` (20). 33 are complete and 67 are not, by the paper's rule (worst mixture of the seven own parts at least .40
  in T1 and in FLAIR; column `complete` in `causal/stage378/by_model.csv`). I know these counts, not which codes are complete.
- **Part 1b (its own verdict):** the 30 later codes of 11 units: 20 that miss a faint spot, 10 complete.
- **Practice, to find bugs only:** three 10-unit codes of the same bank, outside the 100. The formula and the line stay as they are. One thing may
  change after it: if the two halves of the 150 people differ by more than .05 in the predicted own shares, on average, 300 people are drawn.
- **Beside them:** 10 untrained networks (the recipe's, at their own start), which should all be flagged. Described only.

## Method (`check407.py`, sha256 4dc4d8a8b9113350c74e183d4c4746048442d6d24a3c1655705745743216412b)

1. Test people 0 to 149 are drawn again. Each of the seven factors is moved up and down by half the spread of its own part, everything else and all
   random draws kept. The residual channel is made again with the bank's own patterns. People whom the generator would replace are left out
   for that factor.
2. **First check:** the unchanged person, drawn again, must equal the stored picture (scan and residual). If not, stop and find out why.
3. The code's average change per unit of each factor (150 people) is compared with the spread of the code over the other 850 test people. With
   how the factors vary together in the simulation (fresh draws of its rule, no pictures), this gives the predicted share of every factor's own part
   that the code holds, and of the worst mixture of the seven. Formula "main" in the script.
4. **A code is flagged if its predicted worst mixture is under .40 in T1 or in FLAIR.** The line is the paper's own; no other line is tried for the
   verdict.
5. `predictions.json` is written and fingerprinted before anything opens a verdict or a factor of any person.

## Passing

- **Part 1 passes** if at least 54 of the 67 incomplete codes are flagged and at least 27 of the 33 complete ones are not (80% each, the rule of
  stages 373, 378 and 379, which caught 25, 44 and 52 of the 67).
- **Part 1b passes** if at least 16 of the 20 are flagged and at least 8 of the 10 are not.
- ADNI networks with drawn spots (part 2, own rules) only if part 1 passes.

## Described only, whatever it shows

- "exact": the factors that a changed factor causes follow it. For own parts with a normal distribution this equals, by Stein's identity, what a
  straight-line reader finds, so it tells a failure of the one-factor-at-a-time shortcut from a failure of the idea.
- "simple": needs only how the factors vary together, not the simulation's rule. Even a code that holds everything gets .55 for the worst mixture
  of own parts but 1 here, so .40 is too low a line for it.
- Predicted against read shares, factor by factor; ranking without a line; which factor is named as the weakest; codes within .05 of the line.

## Said beforehand

- This check knows more than the earlier ones: what each factor looks like in a scan, and how the factors vary together. It needs nobody's measured
  factors.
- Burden changes the scan about 30 times less than the next factor (stage 278). So "burden is missed" would be a cheap guess: only the split between
  complete and incomplete codes counts.
- Forecast: part 1 passes 70%, "exact" would pass 85%, part 1b passes 70%. Main risk: codes that hold factors in a bent way, and codes near .40.

Frozen 28 Dec 2026, 16:19 GMT. If the script needs a repair to run at all, the repair is written down here with its time; the formula, the line
and the counts needed to pass don't change.

## Change to part 1b

28 Dec 2026, 16:23 GMT, before any code of those 30 was computed on a changed scan (wording of the project's assistant, relay of 16:21 GMT):

The 20 later codes marked incomplete miss only the faint spot and hold the seven other factors. The spot isn't one of the seven, so the check as first written could not flag them, whether the idea is right or not. For part 1b only, the spot is added as an eighth factor. Its own part (latent column 3, spread 1) moves up and down by half. In ..._s302a, where the spot's value is .6 x brain + .8 x its own part, 'alone' keeps the spot still when brain moves and 'follow' lets it follow brain; in ..._s283h_s351 it depends on nothing. Same formula, now over eight own parts, same line (.40), same counts to pass (16 of the 20 flagged, 8 of the 10 not flagged, counted over both banks together). Described only: the spot's own share, predicted against read, and the result with the seven factors alone, which should flag about none of the 20. Part 1 does not change. Decided before any number of this stage existed.

## Change to the first check

28 Dec 2026, 16:29 GMT (wording of the project's assistant, relay of 16:27 GMT):

The unchanged scans come out exactly equal (0) and a zero move changes nothing (0). The remade residual differs from the stored one by at most .0078, which is one rounding step of the 16-bit file for values between 8 and 16: the sums run on one processor thread here and on more when the bank was made. The check now asks for: scans equal, residual off by no more than one rounding step at its largest value, and, for the three practice networks, codes of the 150 people from the remade residuals off from the codes of the stored ones by no more than 1% of the spread between people (root mean square, worst unit). Up and down pictures are both made by the same procedure. Formula, line and counts don't change. Decided before any code was computed.

**Practice, 28 Dec 2026, 16:56 GMT:** the two halves of the 150 people differ by .140 in the predicted own shares, on average over three codes, which is more than .05. So 300 people are drawn (more407.py: the first 150 kept, 150 to 299 added), for all three banks. Remade residuals change the practice codes by at most .0007% of the spread between people (allowed 1%).
