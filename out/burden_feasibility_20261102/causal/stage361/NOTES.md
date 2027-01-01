### Stage 361: naming groups of regions on ADNI (no training; one CPU job; rules written 26 Dec 22:55 GMT, before any result; the user: "sure" and "continue", to "try it on ADNI, first on the 156 brain measures whose true place we know, then on p-tau217 (831 people)")

**Why.** Stage 320's rule keeps a region if no three other regions can explain its link away. Regions that show the same cause explain each
other away, so then none is named. On simulated scans this happened every time for temporal atrophy, which shows in 7 regions. On ADNI,
p-tau217 goes with 10 regions one at a time and with none in the end (stage 322). That may be the same blind spot.

**The group rule.** Ask for the smallest *group* of regions the outcome can't do without. All 16 regions start in the group (something is
named only if together they go with the outcome at p .05). One at a time, the region whose leaving keeps the strongest evidence moves
outside, as long as the rest still adds something once *every* region outside is known (p .05 / 16). Three trainings give one p-value:
twice the median. What is left is the group. A large group means "can't say where", not "everywhere". A small group says: something in here
goes with the outcome that no region outside shows. It is not a list of every place: of two separate causes the stronger one is left.

**Two versions, both reported.**

- **plain:** an F test, the version tried first on simulated scans.
- **sensitive:** numbers that vary more among people count more (a global test). It sees weak causes that several regions share. For a
  strong cause in one region it can name a wrong small group, so it is not read there.

#### Codes and people

Stage 305's regional codes, T1, seeds 42, 1 and 2, each region cut to 10 components (stage 320's set-up). Age, sex and APOE4 are adjusted
for. Described only: FLAIR, the same networks untrained, the regions' plain components, 5 and 20 components, and scan protocol also
adjusted for.

#### Outcomes

1. **156 FreeSurfer measures** whose region is known (stage 320's, 701 people). Its answer key: a region is *right* if it holds at least
   20% of the structure; *wrong* if it is not right and less than 5% of the structure lies within 1 cm; else next door.
2. **11 lobe averages,** both sides together: temporal, frontal and parietal thickness, volume and area, and occipital volume and area.
   These show in 5 to 8 regions, so they test the blind spot. A region is right if it is right for one of the lobe's structures, wrong if
   it is wrong for all.
3. **Both made weaker.** Noise is added until all regions together explain 4, 8 or 16% of the outcome (3 draws a measure, 20 a lobe),
   because p-tau217 is a faint outcome. Outcomes that the regions explain less of are left out.
4. **p-tau217** (831 people), then described only: stage 322's other five markers and cognition (1,000 people).
5. **Shuffled:** cognition and p-tau217 shuffled among people, 1,000 times each.

Stage 320's rule is run on outcomes 1 to 3 with its own 100 subsets of people, for comparison.

#### Rules

**A. Known places** (the 156 measures as they are; a small group has at most 4 regions; each version by itself).

- *trusted:* at least 30 small groups, at least 80% of them hold a right region and at most 10% hold only wrong ones.
- *not trusted:* under 60%, or over 25%. *Mixed:* anything else.
- Stage 320's rule names a right region among at most 4 for 105 measures. *More* if the group rule does so for 115 or more, *fewer* if for
  95 or fewer, else *as many*. (Read by rule A, stage 320's rule is mixed itself: 79% and 14%.)

**B. The blind spot** (lobes at 8%, sensitive version; plain and 16% beside it).

- *fixes it:* a right region is named, among at most 8, at least 30 points more often than with stage 320's rule. *Helps:* 10 to 30 points.
- Either needs the named regions to be right at least 20 points more often than random ones. Else *no help*.

**C. Can p-tau217 be read?** Its strength is the share that all 16 regions explain (adjusted, middle of the three seeds). At 16% or more
the plain version is read, below that the sensitive one. It is judged on outcome 3 at the nearest strength (4, 8 or 16%), groups of at
most 8.

- *read:* (1) for single measures, at least 80% of the small groups hold a right region, and at least 20 points more than random groups of
  the same sizes; and (2) for lobes, the named regions are right at least 20 points more often than random ones. A part with fewer than
  30 small groups doesn't count. If both have fewer, or a part fails, p-tau217 is only described.
- *not read:* shuffled p-tau217 is named in more than 6.5% of the shuffles.

**D. What is said about p-tau217.** *No link:* nothing named. *Can't say where:* more than 8 regions. *A place:* at most 8. A place carries

- *the scanner could explain it* if the small group is gone, or shares less than half of its regions, once site, protocol, phase and
  field strength are adjusted for too;
- *FLAIR agrees* if the FLAIR code gives a small group that shares at least half of the regions.

Described: how often each region is named in 100 random 80% subsets; and "stage 320's rule first, the group where it is silent" on
outcomes 1 to 3.

#### Expectation, written before any result

A: plain mixed 55%, trusted 25%, not trusted or too few 20%. B: fixes it 60%, helps 15%, no help 25%. p-tau217: can't say where 55%, a
place 35%, no link 10%.

#### Gates

Stage 320's shares for the 156 measures come out exactly again. The rule's steps equal least squares on these people (to 1e-9). Stage 322's
own gates on people and scores. No subject ID in any file that leaves; only group results come back.

#### Checks done before these rules (simulated scans with known causes; no ADNI person)

Three trainings, 831 people. "Found": at most 8 regions named, a right one among them. In brackets: at most 8 named, none right.

| cause of the made-up outcome | share it explains | plain | sensitive |
|---|---|---|---|
| ventricle size, in 1 region | 4% | .00 (.00) | .00 (.01) |
| | 8% | .04 (.01) | .10 (.01) |
| | 16% | .30 (.00) | .41 (.02) |
| lesion burden, in 2 regions | 4% | .00 (.00) | .09 (.01) |
| | 8% | .12 (.00) | .39 (.01) |
| | 16% | .73 (.00) | .87 (.00) |
| temporal atrophy, in 7 regions | 4% | .03 (.01) | .57 (.00) |
| | 8% | .27 (.00) | .99 (.00) |
| | 16% | .93 (.00) | 1.00 (.00) |
| no cause | | named .01 | named .02 |

At 30%, the sensitive version named a wrong small group for ventricle size in 12 to 14% of outcomes, the plain one in at most 1%. On
made-up layouts (1, 4 or 7 regions) neither named a wrong small group more than 1% of the time at 4 and 8%.

Before submission (26 Dec 22:59 GMT): the scorer finds every link planted in made-up people, and the job gives the same report after it is killed and
started again. Fixed files: `groups361.py` 7ea408484fbf, `group_regions.py` 164f3dff5a57, `job_groups.sh` 05f77e94a708. `recount361.py` counts the rules again on its own.

#### Results (job `burden-s361`, 26 Dec 23:00 to 23:03 GMT; read 23:04; all gates pass; `recount361.py` gives the same numbers)

**In one line: the group rule finds the right region more often than stage 320's rule, and points p-tau217 to both temporal lobes. Neither is
clean: many of the regions it names for faint outcomes are wrong, and with site and scanner adjusted for the place is no longer narrow.**

**A: mixed, both versions.** Plain misses "trusted" by a hair.

| 156 measures, at most 4 regions | right region found | small groups | hold a right one | only wrong ones |
|---|---|---|---|---|
| stage 320's rule | 105 | 133 | 78.9% | 13.5% |
| plain | **123** (more) | 154 | 79.9% (trusted needs 80%) | 6.5% |
| sensitive | 115 (more) | 151 | 76.2% | 11.9% |

Plain gains 33 measures and loses 15. Stage 320's rule is silent on 20 measures; plain finds a right region for 15 of them. Training matters
here: the same networks untrained find 64, the regions' plain components 102. FLAIR finds 123. With 20 components a region: 125, and 89% of the
small groups hold a right one (described only). Using the group only where stage 320's rule is silent is no better: 120.

**B: no help, by the rule written before.** The gain is large, the quality is not good enough.

| whole lobes | right region named, stage 320's rule | sensitive | of the regions named, right: stage 320's rule | sensitive | random |
|---|---|---|---|---|---|
| at 8% (read) | 4% | 39% | 80% | 56% | 42% (needs +20 points, has +14.5) |
| at 16% | 29% | 92% | 86% | 64% | 43% |

When stage 320's rule names a region for a faint lobe it is right more often. But it is silent on 95% of them at 8%, and on 67% at 16%.

**C: p-tau217 can be read, only just.** The regions explain 15.3% of it, so the sensitive version is read, judged at 16%. Of its small groups
for single measures 82% hold a right region (needs 80%; random 35%). For lobes 64% of the named regions are right (random 43%; +20.7 points,
needs 20). Shuffled p-tau217 is named in 2.9%.

**D: a place, g04, g06, g09 and g10: both temporal lobes** (p 4e-8). g09 and g10 hold the hippocampus, amygdala, entorhinal cortex and temporal
pole; g04 and g06 the side of the temporal lobe and the area above it. Stage 322's rule named none.

- *FLAIR agrees:* g06 and g09.
- *The scanner could explain it:* with site, protocol, phase and field strength adjusted for too, the link stays (p 5e-6) but the group grows
  to 10 regions, the four among them. (Plain version: 6 regions, the four among them.) Not tested why: a real scanner effect, or just less information
  left after adjusting for every site. (Stage 363 looked into it afterwards: can't say. See its NOTES.md.)
- g06 and g09 are named in all six versions (T1, FLAIR, T1 with the scanner; plain and sensitive). The plain version gives g04, g06, g09.
- In 98% of the 80% subsets a place comes out: g09 in 93%, g06 91%, g10 83%, g04 77%, any other region at most 29%.

**Against the expectation:** A as expected. B not (I gave "fixes it" 60%). p-tau217 not (I gave "can't say where" 55%, a place 35%).

**Described only.** Cognition (1,000 people): g09 in all six versions, alone in five. NfL: 12 to 16 regions, so no place. Tau PET: 6 to 9 regions in
T1, 3 or 4 in FLAIR, and not the same ones. GFAP: 6 to 16, or nothing (FLAIR, plain). Amyloid PET in T1: g04 alone
with the plain version, nothing with the sensitive one. Aβ42/40: nothing.

**Limits.** A group is a place, not a list of every place, and not every region in it is right: at p-tau217's strength 30% of the named regions
are right for single measures (random 11%) and 64% for lobes. The 156 measures overlap, so 123 against 105 is not 156 separate trials. p-tau217 sits at the
border between the two versions (15.3%, border 16%). Every test is linear.

Figure: `groups_adni.png` (`plot361.py`, numbers in `groups_adni.csv`).

Run:ai's list shows this job as "Failed" ("There are issues with your connection to the cluster"), as it does the jobs of stages 360 and 362. This
one did finish: its pod ended "Succeeded" at 23:03:16, the log ends "JOB DONE", and the files on the cluster and here are the same.
