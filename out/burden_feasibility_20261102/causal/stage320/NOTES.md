### Stage 320: causal discovery on ADNI with the 16 regions as nodes (no training; one CPU job; rules written 22 Dec 15:30, before any scoring code or result; the user: "can we also run causal discovery with these parcels?")

**Questions.**
1. Where the answer is known: does it pick the region that really holds a brain structure?
2. Which regions does it link directly to cognition?

**Why question 1 comes first.** Earlier graph stages on ADNI (115, 225–229, 263) had no known answer on real scans, so a link, or a missing
link, could not be judged. Here each FreeSurfer measure is used once as the outcome. The region that holds the structure is the right
answer. FreeSurfer only scores; the regions and the codes know nothing of it.

#### Data

- **People:** stage 225's 730 people with age, sex, APOE4 and the ten cognitive scores, of stage 156's 1,019; of these, the ones with
  every FreeSurfer measure (expected about 700). One set of people for everything below.
- **Nodes:** each region's T1 code from stage 305 (E's network, 32 units, seeds 42, 1, 2), cut to its top 10 principal components
  (fitted on the 1,121 training people; no labels).
- **Two controls,** cut the same way: the same networks **untrained** (stage 305's U512), and each region's **plain components**
  without any network (stage 317's P16, first 10).
- Age, sex and APOE4 are adjusted for in every test.
- The 303 people with biomarkers are left out: a simulation (below) finds a link of 16% of the outcome in only 17–43% of runs there.

#### How a link is decided

PC's rule at the outcome (known as PC-simple). It is enough because nothing here is caused by the outcome, which comes last.

1. Every region starts linked to the outcome.
2. For d = 0, 1, 2, 3: a region loses its link if some d other still-linked regions explain it away: stage 263's block test, given age,
   sex, APOE4 and those regions, gives p > .01. Who is still linked is fixed at the start of each d.
3. This is repeated on 100 random 80% subsets of the people (the same for every code) and for each training seed.
4. A region is **linked** when it keeps its link in at least 70% of the subsets, in at least two of the three seeds (stage 237's bar).
   The plain components have one code, so the bar is 70% there.

#### Question 1: known answers

- **Outcomes:** stage 317's readable FreeSurfer measures (volume, area, thickness, all adjusted for head size) whose structure is in the
  answer key `homes.json` (83 structures).
- **Answer key** (`homes320.py`): from 100 people's segmentations on the scans' own grid. For a structure, a region is **right** if it
  holds at least 20% of it, **wrong** if less than 5% of the structure lies within 1 cm of the region, else **next door**. On
  average 1.7 right, 2.3 next door and 12.0 wrong: a random link is right 11% of the time and wrong 75%.
- **Rule G, can the graph be trusted?** Over all links the trained codes give:
  - *trusted:* at least 70% right and at most 15% wrong;
  - *not trusted:* under 50% right or over 30% wrong;
  - *mixed:* anything else;
  - *too few links:* under 20 in all.
- **Rule T, does training help?** H = the share of subsets in which a measure keeps a link to a right region, averaged over seeds and
  measures. H(trained) − H(control): *helps* if at least .05 with its 95% interval above 0; *no help* if at most .02 with the upper
  end under .05; else *unclear*. Read against each control. The interval is ±1.96 × 2 × the SD over the 100 subsets (the usual
  factor for subsets that leave out one fifth). The mean number of wrong regions a measure keeps is given beside it.

#### Question 2: cognition

- **Outcome:** one number per person, the first component of the ten scores (stage 232's composite; higher is worse).
- **Rule C:** if G says trusted or mixed, the linked regions are the answer (with the caution if mixed). If G says not trusted or too
  few links, they are only described. If no region is linked, the reading is "no region keeps a direct link", with the planted links
  below saying how strong a link would have been found.
- **Gate N (shuffled):** what age, sex and APOE4 leave of cognition is shuffled among people 100 times. If the rule names any region in
  more than 5 shuffles, rule C is not read.
- **Planted links:** made-up outcomes in which one region explains 4%, 8% or 16% of what age, sex and APOE4 leave. The signal is a random
  direction of that region's FLAIR code (seed 42), so the T1 codes hold only part of it. 48 outcomes for each strength.

#### Described, no rule

The FLAIR codes; 5 and 20 components; the scan protocol also adjusted for; links before any other region is adjusted for (d = 0); the
strongest single region; how many wrong links are the mirror-image region; the links among the 16 regions themselves by the same rule
(PC's skeleton, d up to 3), for the picture.

#### Gates

People: stage 156's 1,019 rebuilt with its own table equal to 1e-9; stage 225's 730 and its 13 variables. Codes: the bank's people in the
bank's order. Test: equal to stage 263's `linear_p` to 1e-9 on 50 cases of the real data. No subject ID in any file that leaves.

#### Noise check done before these rules (made-up people, 30 data sets a setting, regions as strongly overlapping as assumed)

| 730 people, 10 numbers a region | right region linked | a wrong one linked |
|---|---|---|
| region explains 4% | .17–.20 | 0 |
| 8% | .63–.73 | 0 |
| 16% | .97–1.00 | 0–.03 |
| cause is brain-wide, in no one region | – | 0–.03 |
| no cause | – | 0 |

Here the code held its region's signal in full. Real codes hold part of it, so neighbours may stand in for the right region: that is what
question 1 measures.

#### Expectation

Rule G: *mixed* or *trusted*, even odds. Rule T: training helps against both controls (about 70% each). Cognition: a left or right bottom
region (g09, g10: hippocampus, amygdala, temporal horn) is linked (60%); no region (30%).

#### What this cannot show

- A link is not a proven cause: one time point, and causes shared by the whole brain can remain.
- The known answer is where a structure lies, not what causes a disease.
- The block test is linear. A region without a link may still matter.

#### Built and tested (22 Dec, 15:43; no ADNI result seen)

- `graph320.py` (scorer and rules), `homes320.py` and `homes.json` (the answer key), `job_graph.sh`, `submit320.sh` (dry run unless told
  `go`), `wait320.sh`. Tests: `test_graph320.py`, `mock320.sh`.
- **The rule:** on 60 made-up outcomes and 12 region graphs, the fast version equals a plain one written from the rules with stage 263's
  test. The links among regions equal causal-learn's own PC on 8 sets of made-up people.
- **From raw tables to verdict,** on 1,552 made-up people in ADNI's file formats (10 subsets): with clean codes the graph is *trusted* and
  cognition links to exactly the two regions that drive it. With each region's code moved to another region it is *not trusted*.
- **The job itself** in a mock checkout: killed while it worked and started again, its report equals the in-process one exactly. A made-up
  subject ID or a changed scorer stops it. The mock also caught a fault the in-process test could not: run as a script, the worker
  processes did not find the scorer's functions (fixed).
- Dry run at 15:42: all 16 inputs are on the cluster, and the shared scripts are the tested versions. **Nothing is submitted.**
- Added to the described numbers, before any result: what each region explains by itself and all 16 together, the finds by kind of measure,
  and the shares within single subsets.
- Among the made-up regions nearly every pair stays linked (115–120 of 120), because they share so much. The same is likely on ADNI, so the
  links among the regions are only drawn.

#### Submitted (22 Dec 15:44; the user: "Submit the job")

`burden-s320-graph`, one CPU job (16 cores, 32 GB, no GPU), with `--backoff-limit 50`. Watched by `wait320.sh`, started from memory.

#### Results (the job ran 15:44–15:45, came back at 15:46; written 15:50)

All gates pass: 701 people (505 of them trained on, without labels), 156 measures of 82 structures, the test equals stage 263's to 4e-15, no
subject ID in any file. A separate plain script gives the same numbers for rules G, T, C and gate N. Files: `score.json`, `rules.txt`,
`links.png` (with `links.csv`; `plot320.py`).

**Rule G: mixed, and only just.** Of the trained codes' 270 links, 136 (50.4%) go to the region that holds the structure, 56 (20.7%) next
door and 78 (28.9%) over 1 cm away. Two right links fewer would have made it "not trusted". A random link would be right 11% of the time,
and before other regions are adjusted for it is 12%, so the adjusting does most of the work. The right region is found for 108 of 156
measures; 20 measures get no link.

**Rule T: training helps, against both controls,** by the rule's measure (how often a measure keeps a right region):

| code | right region kept (H) | trained minus this | links | right | wrong | right region found |
|---|---|---|---|---|---|---|
| trained | .793 | | 270 | 50% | 29% | 108 of 156 |
| untrained | .465 | +.328 [+.237, +.420] | 115 | 44% | 28% | 48 |
| plain components | .638 | +.155 [+.044, +.266] | 185 | 53% | 21% | 86 |

Training finds more right regions. Its links are not more accurate than the plain components'.

**Gate N passes:** with shuffled cognition a region is named in 0 of 100. **Planted links** are found in 17%, 62% and 100% at 4%, 8% and
16% of the outcome, close to the simulation; a wrong region in at most 2%.

**Rule C: cognition links directly to one region, g09 (left bottom), with the caution of a mixed G.** (Later, stage 322: with 1,000 people in place of 701, g04 (left temporal) links too; g09 stays the only firm one.) It holds most of the left hippocampus,
amygdala, entorhinal cortex and temporal pole. The link is kept in 100% of the subsets in all three seeds. Alone it explains 21% of
what age, sex and APOE4 leave of cognition; all 16 regions together 32%. Before other regions are adjusted for, 15 of the 16 are linked.

| code | linked to cognition |
|---|---|
| trained, T1 (the rule) | g09 1.00/1.00/1.00; next: g04 (left) .83/.39/.08 |
| trained, FLAIR | g09 .99/1.00/1.00 and g04 .92/.57/.82 |
| 20 components; scan protocol also adjusted for | g09 only, both |
| 5 components | g09 and g04 |
| untrained | g02 (centre) 1.00/.98/.99; it explains 8% alone |
| plain components | none (g02 .61, g06 .42, g07 and g09 .41) |

Links among the regions: 99 of 120 (untrained 56, plain components 85). Too dense to read.

**Expectation:** right on all three (mixed; training helps twice; g09 linked).

##### Looked at after the result (leads, not rules)

- **Firm links are mostly right.** The link to cognition is kept in at least 99% of the subsets in all six codes (T1 and FLAIR, three seeds).
  Of the 39 known-answer links that are as firm, 35 go to the right region, 3 next door and 1 to a wrong one. The errors sit in the
  weaker links. Asking for 70% in all three seeds: 147 links, 62% right, 16% wrong. With 20 components: 266 links, 61% right, 19% wrong.
- **One region makes a third of the errors.** g05 (right front) has 27 of the 78 wrong links, but none in the untrained or plain codes. With
  the scan protocol adjusted for it has 11, so part of it is the scanner.
- **Mirror images make another third:** 25 of the 78. g09 is also linked to six right-side measures (hippocampus, amygdala, temporal
  horn, entorhinal, fusiform, insula); in five of them the true right-side region is linked too. For cognition the right-side region
  is not linked (.00 in all seeds). Of the 18 measures linked to g09 and not to its mirror image, g09 is right for 13, the mirror
  image for 1, neither for 4. So the left side is likely, not certain.
- **At the same number of links** (the 100 firmest, one seed at a time) the trained codes are right in 64–69%, the plain components in 68%, the
  untrained networks in 42–45%.

##### What it means

- With these regions the graph points to the medial temporal lobe for cognition. Stages 225 and 229 gave the same lobe from other codes
  (there the right temporal horn, shared with the left hippocampus–amygdala box).
- A single weak link should not be trusted: half of all links are right. A very firm one mostly can.
- "No link" does not mean no effect: a region that adds 8% is missed in four of ten.
- A structure sits in one place; what drives cognition need not. So the rate of right links may not carry over in full.
- One time point, so this is not proof of cause. The clinical table has later visits (2,209 of its 2,430 people came more than once). The
  next test could ask whether g09 still links to later cognition once today's is adjusted for.
