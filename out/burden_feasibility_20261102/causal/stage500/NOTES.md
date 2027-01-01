# Stage 500, notes (rules: RULES.md)

**Verdict, 31 Dec 2026, 20:19 GMT: TOO LITTLE.** If one network were asked for shared patterns chosen region by region, beside the present ones, it would know a little more, but less than the bar set before. Nothing is trained. All gates pass; the second program gives the same words and the same numbers.

## In plain words
- The new network is asked for patterns that T1 and FLAIR share over the whole brain at once. Here the same scans and filters were used to ask inside each of the 16 regions as well, by formula, without a network.
- **Main question:** with the regions' patterns added, .010 more is read [.005, .014] when T1 and FLAIR agree as well. The bar was .015. So it is small but real.
- **It is shared detail:** a reader taken to the other scan type gains too, +.015 [.011, .019].
- **Is it the regions, or just more numbers?** Not shown. Adding the same task from other random filters gives +.006 by itself; the regions give .004 more than that [-.001, .009].
- **Regions alone** read no more than the present task (-.006 [-.015, .001]).
- **For the paper:** the region networks can't be replaced by asking one network region by region, at least not at 2 mm with fixed random filters. Joined with the new network they hold .011 more than this formula does [.005, .018] (one copy, described). So if the parcels are to be part of the method, they come in as networks of their own (stage 492's join).

## Numbers (272 new ADNI people)

| list | numbers | agreement | reading | T1 | FLAIR | the other scan type's reader | own parts | faintest third |
|---|---|---|---|---|---|---|---|---|
| E, present task, whole brain at once | 292 | .645 | .308 | .310 | .276 | .288 | .139 | .094 |
| R, region by region | 512 | .610 | .303 | .304 | .280 | .290 | .154 | .123 |
| **E+R** | 512 | .639 | .318 | .323 | .291 | .303 | .157 | .121 |
| E+E', the same from other filters | 512 | .647 | .314 | .319 | .280 | .294 | .143 | .101 |
| R64, 64 regions | 512 | .619 | .303 | .306 | .281 | .291 | .156 | .130 |
| E+R64 | 512 | .644 | .321 | .326 | .292 | .306 | .160 | .123 |

| at the same agreement | usual reader | the other scan type's reader | word |
|---|---|---|---|
| **1. E+R minus E** | +.010 [.005, .014] | +.015 [.011, .019] | **NOT MORE**, but **SEEN** |
| 2. E+R minus E+E' | +.004 [-.001, .009] | +.009 [.004, .013] | **NOT SHOWN** that it is the regions |
| 3. R minus E | -.006 [-.015, .001] | +.002 [-.005, .009] | NOT MORE, NOT SEEN |
| E+E' minus E | +.006 [.003, .009] | +.006 [.004, .009] | described |
| E+R64 minus E | +.013 [.006, .019] | +.018 [.012, .025] | described |
| new network + 16 region networks (492, seed 42) minus E+R | +.011 [.005, .018] | +.008 [.002, .016] | described |
| two copies of the new network (492, seed 42) minus E+R | -.010 [-.015, -.005] | -.017 [-.022, -.012] | described |

**Described, no claim:** where the regions help is each measure's own part (what is left of it once the five strongest patterns common to all measures are taken out): own parts +.018 [.015, .021], the faintest third +.026 [.021, .031], and there they beat the other filters as well (+.013 [.011, .016] and +.019 [.014, .023]). These were not the question, and the bar was set for all measures together.

## Gates
1. Raw numbers are the present task's: r at least .99999 with stage 481's numbers.
2. E scores as before (distance 0).
3. No place lay outside the regions; 1,203 to 2,171 places a region (64 regions: 184 to 647).
4. Mixed-up pairs share at most 0.9% of what true pairs share.
5. Second program: lists the same (1e-15), every value within .00000001, same words.
6. No subject ID in what left the cluster.

## Against what I expected
E+R minus E +.006 (it is +.010) and NOT MORE (right, 75%); I expected the other scan type's reader not to see it (wrong, 60%); regions NOT SHOWN (right, 70%).

## What it does not say
Fixed random filters at 2 mm only. The region networks saw 1 mm scans and learned their own filters. At most 512 numbers. The 272 people have been looked at in many stages.

Asked for by Natalia, 31 Dec 2026, 19:15 GMT: "Yes run all three plus the 1mm networks". No training, processors only, inside `burden-s355-recount2`.

## Before the freeze (nothing of this stage on real data existed)
- 19 of 19 unit tests (`runtest500.sh`).
- Whole job rehearsed on made-up scans (`trial500.sh`). The second program first disagreed, for three reasons, all mended before the freeze:
  1. It took the kernels' width from each list's own number of columns; the rules say 512 for every list.
  2. A mixture's sign is free in linear algebra, and after the study's fixed turn a flipped sign moves the scores a little. Now each mixture's largest weight is positive in both programs.
  3. A region's strengths come in steps, so many numbers are exactly equally loud. Now they keep their region's order in both programs.
  The rest was the made-up world itself: more numbers than the 50 people on whom the step is fitted, which makes the shortest trip (.1) rounding noise. The real step is fitted on over 1,000 people and at most 512 numbers. With 49 numbers the two programs agree within .000002 in every value and in every word.

## Log (GMT, 31 Dec 2026)
- **20:05:26** frozen. **20:05:44** started in `burden-s355-recount2`. **20:06:21** raw numbers. **20:10:36** the pairs' choice in 80 regions. **20:14:12** lists. **20:19:30** done, 14 minutes, no graphics card.

## Files

| | |
|---|---|
| `lists500.py` | the regions' patterns, the lists, scoring, the words |
| `recount500.py` | the second program |
| `check500.sh`, `start500.sh`, `inside500.sh` | the job, its start inside the idle job, the watcher |
| `test500.py`, `runtest500.sh`, `trial500.sh` | unit tests, rehearsal on made-up scans |
| `back/` | group results only |
