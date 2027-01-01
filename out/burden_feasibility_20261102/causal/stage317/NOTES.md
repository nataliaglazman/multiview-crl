### Stage 317: what explains the regional code's gain? (no training; claimed and rules written 22 Dec 14:45, before this stage's code or any of its reads; desktop session db0ddce2; asked "Test two simpler explanations for the gain, with one small CPU job on Run:ai?", the user: "Run the test")

**The question.** Stage 305: on ADNI, E's network trained on each of 16 regions (ER, 16 × 32 units) reads more held-out anatomy than one
whole-brain network of the same 512 units (R_stop): +.044 over all measures, +.050 on own parts. Two plain explanations are open:

- **(a) Many networks.** Would many whole-brain networks, side by side, read as much?
- **(b) Regions without training.** Would the plain principal components of each region read as much?

**Known before these rules:** everything in stage 305's results, among it that joining three R_stop seeds adds .001 and .002 and that
untrained regional networks read .142 and .087; and every single whole-brain width's M (stage 288; 32 units: .223 and .154). None of the
codes marked "new" below has been read.

#### The codes

| name | what it is | numbers per scan | copies |
|---|---|---|---|
| ER | the regional code (stage 305) | 512 | 3 seeds |
| R_stop | the whole-brain code (stage 272) | 512 | 3 seeds |
| **N21** (new) | every whole-brain network of this recipe side by side: widths 512, 256, 128, 64, 32, 16 and 8, seeds 42, 1 and 2, each at its stopping point (stages 272, 288) | 3,048 | 1 |
| **S1, S2, S3** (new) | one, two and three 32-unit whole-brain networks side by side | 32, 64, 96 | 3 seeds, 3 pairs, 1 |
| **P32** (new) | the top 32 principal components of each of the 16 regions | 512 | 1 |
| P16, P64 (new) | the same with 16 or 64 a region | 256, 1,024 | 1 each |
| W512 (new) | the whole scan's top 512 principal components | 512 | 1 |
| ER+P32 (new) | the two side by side | 1,024 | 3 seeds |
| each region alone (new) | one region's 32 units of ER | 32 | 16 regions, 3 seeds |

- **Principal components:** of the voxel values the networks saw (the bank's scans; for a region, its voxels only), T1 and FLAIR apart,
  centred, not scaled by voxel, fitted on the 1,121 training people; the study's usual box PCA (stage 156's `pcs`).
- **N21 has only three different starts.** Networks of one seed start from the same convolution weights at every width (checked in the
  trainer) and see the people in the same order. So N21 alone cannot stand for sixteen different networks. S1 to S3 differ in their
  start. Their three values are **continued to sixteen networks** by a straight line in the logarithm of the number of networks (least
  squares, on every resample). Each further network usually adds less than that, so the line is generous to (a).
  Beside it, described only: a curve that levels off, M = a - b / (number of networks), through the same three values.
- **The reader:** stage 305's, with one kernel per joined part (network or region) among its choices. Parts may now have different widths;
  for 16 parts of 32 units it is the same computation.

#### The rule

For each explanation X and each table (whole, own): D = M(ER) − M(X), held out, with stage 305's 95% interval (1,000 resamples of people,
the same for every code).

- **Not enough:** D ≥ .03 and the interval above 0. The gain is .044 and .050, so X wins back at most a third or two fifths of it.
- **Enough:** D ≤ .01 and the interval's upper end below .03.
- **Unclear:** anything else.

(a) is "not enough" only if both N21 and the line at sixteen are, and "enough" if N21 is. (b) is "not enough" only if all three sizes (P16,
P32, P64) are, and "enough" if any one is; anything else is "unclear".

*Changed 22 Dec 14:56, before any real code was read:* (b) was to be read on P32 alone. On made-up data, 16 components a region read like the
trained code and 32 did not, though they held the same signal: the reader scales every unit alike, so it charges a code for components that
hold nothing. The plain explanation now gets the best of its three sizes.

| (a) many networks | (b) regions without training | reading |
|---|---|---|
| not enough in both tables | not enough in both tables | **the gain needs both the regions and the training** |
| enough in both tables | any | **many networks do as well; regions are not needed** |
| any | enough in both tables | **regions without training do as well** |
| anything else | | each explanation's words, table by table; no single reading |

If both explanations are enough, both sentences are said.

#### Gates (if one fails, nothing is read)

- **R:** ER's and R_stop's M equal stage 305's (.328524, .283182; .284570, .233423) within .002, and 192 and 37 measures are readable.
- **N:** 21 networks; each file's record names its width and its step; stage 288's own stopping rule gives R_stop's steps at 512 units.
- **V:** the region map is stage 305's (checksum); the scans' people are the codes' people, in the same order.

**Noise.** Stage 305's paired intervals were ±.013 to ±.023. If X reads like R_stop, the rule says "not enough" in a table about 96 to 99%
of the time; if X reads like ER, "enough" about 89%. No new simulation.

#### Described (no rule)

M by group of measures; W512 against R_stop (does training help on the whole brain?) and against P32 (do regions help a PCA too?); ER+P32
against each (do they hold different things?); each region's code alone, for the picture the user asked for on 22 Dec ("can you also create
a simple png visualization of the result but in more detail with the R2 of the regional readouts").

#### Expectation (before results, low confidence)

- (a) not enough: N21 within .01 of R_stop, the line at sixteen about .28 and .23.
- (b) between R_stop and ER: "unclear" most likely, "enough" about one chance in three. On 256 small boxes the trained code read the medial
  temporal lobe as box components do, deep grey less and ventricles more (stages 213, 218).

#### Limits

- The clean control for (a) is sixteen 32-unit whole-brain networks with sixteen starts (GPU). This stage only says whether it is worth it.
- One map of regions, one bank, FreeSurfer's measures only.
- A code that reads less may still hold as much: the reader charges for units that hold nothing and for curved codes.

The codes are per person and stay on the cluster (`adni/stage317/`). Only aggregates come back.

#### Built and tested (22 Dec, 14:47–15:00, on the PC with made-up people; the one rule change is marked above)

- `plain317.py` (86b931499eba) builds the codes, reads them, writes the report and reads the rule. It uses stage 305's joins, reader and
  summary, stage 281's reads, stage 288's stopping rule and stage 187's tables unchanged. The one new piece of the reader is a kernel
  per part for parts of any width.
- `job_plain.sh` (4bb5efb7fe56) is the job: it builds, reads in four processes, then writes the report. Every finished read is saved, so a
  restarted pod goes on. `submit317.sh` checks the 59 inputs, then submits; `wait317.sh` brings the aggregates back.
- `test_plain317.py`, all parts pass:
  - `units`: the components equal an exact PCA (1e-8, in 64 bits) and the study's usual box PCA (stage 156's `pcs`). For 16 × 32 units the
    reader is stage 305's bit for bit, for one part the wide reader's. The words, the readings and the line at sixteen are as written above.
  - `neither`, `components`, `networks`: three made-up worlds, from scans to verdict; each gives the reading it was built for. Another
    region map, people in another order, or a network at another step is refused.
  - `full`: the real map and full-size scans of 400 made-up people.
- `mock_job317.sh`: the job script itself, killed once while building and twice while reading. Each of the 70 codes is read once over four
  starts, and the report equals the in-process one (1,720 numbers, to 1e-9). A subject ID in a log or a changed scorer stops the job.
- `mock_wait317.sh`: the watcher brings back the report and the logs, but not a log with a made-up subject ID.

#### Submitted (22 Dec 15:01; the user: "Run the test")

`burden-s317-plain`, one CPU job (16 cores, 64 GB, no GPU), with `--backoff-limit 50`. Watched by `wait317.sh`, started from memory.

#### Results (22 Dec, job 15:01–15:13, one start; read 15:13, written 15:14)

Gates N, V and R pass (ER and R_stop as in stage 305 to the third decimal; 192 and 37 readable). `score.json`, `rules.txt`.

**Verdict by the rule: no single reading; the words by table are:**

| | whole table (192) | own table (37) |
|---|---|---|
| (a) many networks | **unclear** | **not enough** |
| (b) regions without training | **not enough** | **not enough** |

| held-out M | whole | own | ER minus it, whole | ER minus it, own |
|---|---|---|---|---|
| **ER, the regional code** | **.329** | **.283** | | |
| R_stop, one whole-brain network | .285 | .233 | +.044 [+.027, +.060] | +.050 [+.034, +.066] |
| N21, 21 whole-brain networks joined | .298 | .246 | +.030 [+.017, +.045] | +.037 [+.020, +.054] |
| S1, S2, S3: one, two, three 32-unit networks | .228, .252, .264 | .159, .180, .191 | | |
| continued to sixteen, straight line in the logarithm | .319 | .241 | +.010 [−.026, +.047] | +.042 [+.022, +.068] |
| continued to sixteen, curve that levels off (described) | .276 | .203 | +.052 [+.030, +.074] | +.081 [+.065, +.098] |
| P16, P32, P64: 16, 32, 64 components a region | .197, .216, .227 | .151, .172, .178 | +.131, +.113, +.101 | +.133, +.112, +.105 |
| W512: 512 components of the whole scan | .196 | .166 | +.133 | +.117 |
| ER + P32 | .319 | .280 | | |

- **Regions without training are ruled out.** At every size the regions' plain components read less than even one whole-brain network
  (P32 − R_stop −.069 [−.089, −.047]). More components a region add little (+.019, +.011). Added to ER they add nothing (−.009, −.003).
- **Many networks win back about a third of the gain** (31% whole, 26% own, with all 21). For own parts that settles it. Over all measures
  it does not: small networks with different starts still add (+.024 for the second, +.012 for the third), and where that ends by sixteen
  is not known (.276 to .319).
- **By area** (ER − N21): deep grey +.062 [+.033, +.091], medial temporal +.004, ventricles .000. So deep grey is not a matter of many
  networks; the line at sixteen gives it .225 against ER's .318.
- Training helps on the whole brain too (R_stop − W512 +.089 [+.060, +.112]). Regions help plain components little (P32 − W512 +.020, +.005).
  **Corrected 22 Dec, 22:40 (stage 323, part 2):** too strong. The reader gave every one of the 512 components the same size, which blows up the weak ones. In natural
  proportions, over stage 304's 84 measures, W512 reads .358 and not .316, so R_stop's lead there is +.026 [+.003, +.048] and not +.067; and regions do not help plain components at
  all (−.003 [−.012, +.004]). The verdict on regions stands: P32 .355, the regional code .453 (+.098 [+.080, +.116]), and P32 is still below R_stop (by .028 [.009, .049]).
  So the plain-component rows in the table above are read low (there P32 by about .01, W512 by about .04), too little to change (b), where the gaps are +.10 to +.13. To read them again: `natural` in `causal/stage323/codes323.py`.
- **Each region alone** (32 units; `regions_alone.png`, `plot317.py`): .113 to .180 over the 192 measures, against .329 for the 16
  together. Highest for the centre (g02) and the right bottom (g10). In 14 of 16 areas the best region lies in or beside the area (my
  reading of the map). Every region reads the lateral ventricles (.28 to .80), so the regions' codes overlap.

**Against the expectation:** (a) wrong for the line over all measures (expected .28, got .319), right for own parts; N21 added .014 and .013
(expected under .01). (b) wrong: expected between R_stop and ER, got well below R_stop.

**What this does not show:** what sixteen small whole-brain networks with sixteen starts would read over all measures. Thirteen more
32-unit whole-brain runs would settle it (GPU; not approved).

