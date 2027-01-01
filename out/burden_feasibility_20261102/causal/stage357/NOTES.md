### Stage 357: does TwoNN stop growing with width in the new network? (no training; rules written 26 Dec 2026 20:25 GMT, before any code or result of this stage)

- **Question.** Natalia, 26 Dec: "what if we ran it with the new network?" TwoNN estimates a code's dimension from each person's two nearest neighbours. On the older network's 2 mm ADNI codes it reads 23 to 24 on held-out people from 128 to 1,024 units (stage 262, check B). The bias results (stage 347) use stage 288's codes, on which it was never read.
- **What it cannot say.** It does not give ADNI's number of shared latents. In simulated codes a reading near 25 comes from anywhere between 14 and 39 latents, depending on how T1 and FLAIR disagree (check of 26 Dec, no stage).
- **Known before these rules.** Every number in stages 107, 150, 244, 262, 265, 288 and 347. In particular the older network's seed medians 15.44 / 20.20 / 22.77 / 24.16 / 23.24 at 32 / 64 / 128 / 512 / 1,024 units, and E512's 33.93 (an earlier version of the new network, at step 20,000).

**Part B, ADNI 2 mm (cluster)**
- **Codes.** New: stage 288's contrastive codes at each seed's stopping point and its autoencoder codes, at 8, 16, 32, 64, 128, 256 and 512 units, seeds 42, 1, 2: the files stage 347 part B read. Old: stage 150's codes at 32, 64, 128, 512 and 1,024 units and E512's three codes (stage 262).
- **People.** Stage 244's 396 kept held-out people, less the 3 that stage 262's check B leaves out as near-twins, so 393. The same 3 for every code: those left out in stage 150's 512-unit code, seed 42. If seeds 1 and 2 leave out other people, stop and report.
- **Reading.** Each view is standardised per unit on the kept training people. m is the mean of the two views' codes, and t_m is stage 244's `twonn_rows` of m on the 393 people. t_1 is the mean of the T1 code's and the FLAIR code's own readings. t_2 is the reading of the two standardised codes side by side. t_m is not read for the autoencoder, whose two networks are trained apart, so their units do not correspond. W(w) is the median over the three seeds at w units.
- **Rule W (the main one; new contrastive codes, t_m).** **Stops growing:** W(512) − W(128) and W(512) − W(256) both lie within ±2. **Keeps growing:** W(512) − W(128) is 4 or more, and every seed at 512 reads above every seed at 128. **Unclear:** anything else. The margin 2 is the spread of stage 244's three 512-unit seeds, as in stage 262's check B. The older network would read "stops growing" (+1.39 from 128 to 512).
- **Rule N (the network).** New contrastive against old codes, both at 512 units, t_m. **Same reading:** the medians differ by 2 or less. **Depends on the network:** they differ by 4 or more and the two sets of three seeds do not overlap. **Unclear:** anything else.
- **Rule F (the loss).** New contrastive against autoencoder codes at 512 units, with rule N's cuts ("same reading", "depends on the loss", "unclear"), on t_1 and on t_2. The word is given only if both agree; otherwise "unclear".
- **Gate.** For stage 150's 15 codes and E512's three, t_m equals `t_m_without` in stage 262's `bank.json` within 1e-6, and every new code holds the same people in the same order. If it fails, nothing is read.
- **Described, no rule.** Every code's t_m, t_1, t_2, disagreement ratio and participation ratio on the 393 people. The autoencoder's t_1 over width, with rule W's words. The contrastive codes at step 20,000. The spread of W(512) − W(128) over 200 random subsets of 314 of the 393 people, drawn without replacement (seed 357).
- **What it means for the paper.** If rule W reads "stops growing", one sentence can join the width result: the code's own dimension, read without labels, also stops growing from 128 units on. With any other word TwoNN stays out of the paper. No outcome gives a number of latents.
- **Expectation (before results, low confidence).** W(512) is 26 to 32. The rise from 128 to 512 units is 2 to 4, so "unclear" is more likely than "stops growing". Rule N reads "unclear" or "depends on the network".

**Part A, synthetic (PC)**
- **Codes.** The contrastive codes that stage 347 part A scored (main bank, 7 shared factors, 4 to 32 units).
- **Reading.** t_m on 393 random people of the 1,000 test people, each view standardised on the 2,000 training people. Per code the median of 20 draws (seed 357), per width the median over codes.
- **Rule A.** **Levels off at the true number:** every width from 10 to 32 units reads within 1 of 7, and 4, 5 and 6 units each read at least 1 below the reading at 10 units. **Does not:** anything else. Known: 8 to 32 units read 6.6 to 7.4 in stage 107. Widths 4 to 7 were never read.

**Part C, the bias above 512 units (cluster, the same job)**
- Stage 347 part B's scoring and its words, unchanged, on stage 150's codes (the older network): 1,024 against 512 units, with one scan and with both. 32, 64 and 128 units are described. It speaks for the older network only.

**Runs as.** One CPU job `burden-s357` (8 cores, 32G; not h1–h3), aggregates only. It needs Natalia's OK.

## Below the rules (nothing above this line has changed since 20:25 GMT; sha256 of the text above: cd410f465cda5d072871d8f1b5f230221be4e57a3a5d2c3a1991e19738674aea, kept as `rules_as_written.md`)

- **Approved.** Natalia, 26 Dec 2026 20:27:07 UTC, chose "Yes, on the codes we have" on the card "Run TwoNN on the new network's codes on the cluster?" ("One CPU job, no training: TwoNN on the codes behind Figure 10 (8 to 512 units), plus the bias at 1,024 units with the old network."). One CPU job only, `burden-s357`. Submitted 26 Dec 2026 20:36 GMT.

### Result, part A (26 Dec 2026 20:28 GMT; `a.txt`, `a.json`)

**Rule A: DOES NOT level off at the true number.** t_m, median over codes (lowest to highest):

```
width  codes  median  lowest  highest
    4      3    3.00    3.00     3.83
    5      3    4.35    3.70     4.59
    6      3    4.53    4.41     4.53
    7      3    5.14    5.06     5.27
    8     18    5.47    5.07     5.79
    9      3    5.70    5.54     5.73
   10     13    5.77    5.33     6.11
   12      3    5.60    5.51     6.01
   16      8    5.85    5.78     6.43
   24      5    6.10    5.99     6.16
   32      5    6.15    6.01     6.44
RULE A: DOES NOT
```

- **Why it misses, checked afterwards (no rule):** the sample is smaller than stage 107's. On stage 107's 1,412 people (1,016 training, 396 test) the same codes read 6.38 / 6.83 / 7.26 / 7.18 / 7.43 at 8 / 10 / 16 / 24 / 32 units, on all 1,000 test people 5.77 / 6.01 / 6.23 / 6.52 / 6.48. So at 393 people TwoNN reads low, by about 1 to 1.4 where the truth is 7. The reading still rises by .4 from 10 to 32 units.
- 4 and 5 units read lower than 10 almost by construction: a code cannot read far above its own number of units.

### Noted before part B was read

- Rule W's margin of 2 is the spread of stage 244's three 512-unit seeds with the near-twins in (14.26 to 16.44). With them left out, as here, the same three seeds spread over 3.93 (22.09 to 26.02, stage 262). So the seeds' own noise is about twice the margin. The rule stays as written.
- Rule N compares codes that also differ in training length: the old ones are read at step 20,000, the new ones at 8,000, 16,000 and 8,000. Rule W's widths differ in stopping step too.
- The disagreement and participation ratios are computed for the autoencoder as the rules say ("every code"), but its units are not paired, so they mean little there. Part C also scores stage 288's 512-unit codes and a shuffled code, because stage 347's gates need them.

### Result, parts B and C (job `burden-s357`, 26 Dec 2026, 20:36 to 21:39 GMT, one start; every number is in `out/rule.txt`, `out/twonn.json` and `out/bias.json`)

- **Gates pass.** Stage 262's 18 readings repeat within 1e-12; the same 393 people in the same order in every code; the three 512-unit codes of stage 150 leave out the same 3 people. Part C: stage 347's gates within 1e-12, the shuffled code .630 to .632 against .630. No subject ID in the outputs.
- **Rule W: UNCLEAR.** Medians 7.78 / 12.72 / 19.99 / 23.69 / 26.74 / 23.41 / 24.16 at 8 / 16 / 32 / 64 / 128 / 256 / 512 units. 512 against 128: -2.58 (outside ±2, because 128 reads higher); 512 against 256: +0.75. So, by the rules, **TwoNN stays out of the paper.**
- **Rule N: SAME READING.** 512 units: new 24.16 (24.16, 28.25, 22.89), old 24.16 (24.16, 26.02, 22.09). The equal medians are a coincidence between different codes.
- **Rule F: SAME READING.** t_1 25.42 against the autoencoder's 24.42; t_2 27.16 against 26.57.
- **Part C: NO COST at 1,024 against 512 units** in the older network: one scan .430 against .434, -.004 [-.012, +.005]; both scans .410 against .415, -.005 [-.014, +.005]. Older network only.
- **Described.** At step 20,000 the contrastive codes read 26.30 / 26.19 / 26.61 / 28.00 at 64 / 128 / 256 / 512 units (512 against 128 +1.81). This was not the ruled reading and does not replace it. The autoencoder's t_1 rises at every width (7.14 to 24.42; rule W's words: keeps growing). On 200 subsets of 314 people, 512 against 128 is -1.90, 95% -3.44 to -.38, never 4 or more; the subsets show the people's part of the noise only, not the seeds'.
- **Expectation against result.** Wrong on W(512) (24.16, not 26 to 32), on the rise (a fall of 2.58, not a rise of 2 to 4) and on rule N. Right that "unclear" was more likely than "stops growing".
- **Limits.** Three seeds, spread up to 5.4 at one width against a margin of 2; stopping steps differ by width; at 393 people TwoNN read low in part A. No outcome gives a number of latents.
- **Deviations:** none.
