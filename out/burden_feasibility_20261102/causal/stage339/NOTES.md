# Stage 339: at 1 mm, do the methods differ in causal estimates?

Rules shown to the user on 25 Dec 2026, 11:30 GMT, and approved at 12:06 GMT (one CPU job, saved codes, no training), before any code or result of this
stage. This file, 12:36 GMT, copies them; "Filled in" was written before any run on real data. Project thread "Test for real differences at 1 mm".

The user: "i also think we need to make sure we see a real difference with the 1mm images for everything; recovery of factors, and causal estimates".

## Known before

- Stage 328: at 1 mm the contrastive code leaves less bias than the autoencoder trained for as long with one scan (.337 against .375), and .016 less with both
  (line .02). That result stands and is not judged again here.
- Stage 330: 1 mm regions (F16) read more than 2 mm regions, .342 against .329, and as much when blurred to 2 mm detail (B16).
- Stage 323, 2 mm: regions leave .29 of bias with both scans, the whole-brain code .35. Stage 331, 2 mm, both scans: graph .62 regions, .56 contrastive, .55 autoencoder.
- Nobody has read bias or a graph from the 1 mm regions, or a graph from any 1 mm code.

## Codes (512 units a scan, three runs each)

- **Contrastive:** R1. **Autoencoder:** P1t, trained for as long as R1. **Regions:** F16. Beside them, no word: P1 (the autoencoder at its own best step) and B16 (one run).
- Every code is read in the same way: T1 alone and FLAIR alone averaged ("one scan"), or side by side ("both scans").

## Rules

**Bias.** Stage 328's 84 measures, people, studies and gentler adjustment. Regions against contrastive, and regions against the autoencoder, with one scan and with both.

- **Real difference:** a gap of at least .02, with its 95% interval above 0 (or the mirror image).
- **No difference that counts:** the whole interval lies within .02 of 0.
- **Cannot tell:** anything else.

**Causal graph.** Stage 331's seven measures, studies and scoring, both scans side by side. Contrastive against autoencoder; regions against contrastive.

- **Real difference:** a gap of at least .05, its interval above 0, and all nine pairs of runs agree (or the mirror image).
- **No clear difference:** anything else.

**Finer detail, described only:** bias of F16 against B16.

**Gate:** the job first repeats saved numbers of stages 328 and 331. If it does not, nothing is read.

**Expected:** regions leave less bias than both others. The graph gap between regions and contrastive will be close to the line. Finer detail makes no difference.

**Limit named beforehand:** a win for regions could partly come from using 16 networks; sixteen whole-brain networks have not been trained.

## Filled in before any run on real data

- **Gate, exactly:** stage 328's parts R1 side by side 0/6 and P1t T1 0/6, and stage 331's parts "measured values" and "autoencoder" (both scans), are made again and must
  equal the saved ones within 1e-6. The bias with nothing adjusted must be the same in every part. F16 with its people shuffled must leave the bias with nothing adjusted
  within .02, and score at most .10 in the graph.
- Bias parts of R1, P1 and P1t are stage 328's saved ones, not made again.
- **Shown beside, no word:** the pairs of runs; the usual adjustment; lesion load; regions against the averaged contrastive code (its best way of reading); 1 mm against 2 mm
  regions (stage 323's saved parts); one scan for the graph; each code's reads.

## Checks and the job

- Whole path tried on made-up people (`trial339.py`, 146 parts, join, rules): a hand count of one gap matches, the borders of the words hold, a changed saved number stops the reading.
- Submitted 25 Dec 12:42 GMT as `burden-s339` (one CPU job).

## Result (job 25 Dec 12:43 to 13:04 GMT; every number is in `out/rule.txt`)

**At 1 mm the 16 regions leave clearly less bias than both whole-brain codes. No clear difference in the causal graph, by the rule. The finer detail adds nothing.**

- **Gates pass.** Saved numbers repeat within 1e-13. Shuffled regions leave .635 of bias (nothing adjusted: .630) and score .007 in the graph. `recount339.py`, plain NumPy, gets the same gaps.

| Bias left, 84 measures, gentler | Regions | Contrastive | Autoencoder, trained as long |
|---|---|---|---|
| One scan | .292 | .337: gap .045 [.035, .056] | .375: gap .082 [.068, .096] |
| Both scans | .278 | .329: gap .051 [.039, .065] | .342: gap .064 [.051, .076] |

- **Bias rule: REAL DIFFERENCE, less bias with regions, in all four comparisons**, in 80 to 82 of 84 measures and in every pair of runs.
- **Graph rule: NO CLEAR DIFFERENCE, twice** (both scans; line .05 and all nine pairs). Regions .635, contrastive .588, autoencoder .530, measured values .934. Contrastive minus autoencoder
  +.058 [.004, .111], but pairs run from -.017. Regions minus contrastive +.048 [.002, .093], just under the line, pairs from -.009.
- **Finer detail (no word):** F16 against B16, the bias gap is .001 [-.004, .005] with one scan and .000 [-.006, .004] with both; the graph gap is .000. B16 has one run.

**Shown beside, no word**

- With the usual adjustment the regions' lead over contrastive is small: .012 [.005, .018] and .016 [.008, .024]. Over the autoencoder: .048 and .032.
- 1 mm against 2 mm regions, gentler: .292 against .306 and .278 against .288, both under .02. The runs also differ in their random shifts and the closer look (stage 330).
- Lesion load, regions against contrastive, gentler: .148 against .260 and .139 against .211. One contrastive run (seed 1) holds lesions poorly (stage 328).
- Graph, regions minus autoencoder, both scans: +.105 [.043, .168], all pairs above 0. One scan, contrastive minus autoencoder: +.150 [.107, .194], all pairs above 0.

**Expectation against result.** Right: regions leave less bias than both, the graph gap is close to the line, finer detail makes no difference.

**What it does not show.** That regions, and not sixteen networks, make the difference: sixteen whole-brain networks have not been trained. Which true factors a code recovers.

## Pictures of the graphs (26 Dec)

The user, 26 Dec 10:18 GMT: "also how is the causal graph score calculated? cna i see the causal graphs?"

- `out/graphs339.png` (`fig339.py`, from `out/result.json`): how often each code finds the true link of each measure, both scans.
- **One whole study** needs the links, which this stage's test did not keep. `links339.py` draws the same graphs once more for the measured values, the autoencoder (trained as long), the contrastive code and the 16 regions, and stops
  unless every study's score equals the saved one. One short CPU job, `burden-s339-links`; it waits for the user's yes. Trial on made-up people passes (`trial_links.log`); a changed score is refused.
- Written before any link was seen: stage 331's rules, unchanged. The study is the one whose scores lie nearest the averages of the four codes; a line is a link that at least two of a code's three runs find.

**Drawn 26 Dec, 10:30 to 10:31 GMT** (`burden-s339-links`, on the user's "Yes, all three" at 10:29 to the card "Run the next three steps: 1 mm graph picture, spot check, fair 2 mm pair?"). Every study's score equals the saved one.
The picture is `out/study339.png` (`fig_links339.py`, words in `out/study339.txt`): study 108. True brain links: grey matter -> outcome, lesion load -> treatment. All three codes find the lesion link in all three runs and miss the grey matter
link in all three. The autoencoder and the contrastive code add one false link (thalamus, covariate 2); the 16 regions add none. The measured values find both.
