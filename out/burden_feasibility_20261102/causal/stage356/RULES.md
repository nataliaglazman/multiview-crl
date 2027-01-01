# Rules: do region codes add to FreeSurfer’s measures?

Dec 26, 2026 · @Natalia

This test asks whether the saved region codes say anything about cognition or disease markers that FreeSurfer’s measures do not. It trains nothing. The script is written, and it has only been tried on made-up data. Running it on real data needs its own go-ahead.

## Questions

1. **Does it add?** Do the 16 region codes say anything about cognition that the known measures do not?
2. **Is it our method?** Do region codes add more than whole-brain codes, an autoencoder, or a plain summary of the same regions?
3. **Where?** Which regions does the extra come from?
4. **Disease markers:** is the answer the same for six markers, such as amyloid and tau?

Question 1 decides whether the paper can say that region codes add to the usual measures. If the answer is no, the paper claims only better reading and less bias.

## What is compared

**People.** Those of stage 320 who also have every known measure below. That is at most 701. The count is written down before any result.

**Outcome.** Stage 320’s cognition score. Only the order of the scores is used, so a few extreme ones cannot decide the result.

**Known measures:**

- age, sex, APOE4 and years of education
- FreeSurfer’s whole table (253 volumes, areas and thicknesses) and head size
- lesion volume measured on FLAIR
- site and scanner
- scan quality (the 17 numbers of stage 164), because people who are ill move more during a scan

**Codes.** The first three are saved, and the main patterns are worked out in the job. All come from 1 mm scans and have 512 units per scan. T1 and FLAIR are used together, and so are the three training runs.

| Code | What it tells us |
| --- | --- |
| 16 regions (stage 330) | Whether our method adds to the known measures |
| Whole brain, contrastive (stage 290) | Whether it takes regions |
| Autoencoder, trained for as long (stage 313) | Whether an ordinary code does as well |
| Main patterns of the same 16 regions | Whether it takes training. These need none |

## How the test works

1. **Take out what is already known.** Remove from each region’s code everything that the known measures can predict. Then keep the part that T1 and FLAIR agree on. This is the part that contrastive learning promises to hold. The other codes are treated the same way.
2. **Predict the score from the known measures alone.** The model uses the whole table and allows curved effects. A short list of measures counts for more: the covariates, those known to matter (hippocampus, amygdala, entorhinal cortex, ventricles, whole brain and lesions), and the ten others that explain the score best.
3. **Ask one question.** Do people with similar codes have more similar scores than this model explains?
4. **Measure chance.** Compare with 9,999 draws in which the scores follow the known measures only.

This is a standard test in genetics ([Wu et al., 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3135811)). The same idea has been used for whole-brain anatomy ([Sabuncu et al., 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5047166)).

**Stage 208’s mistake is avoided.** There, the known measures were taken out of the outcome first and the rest was read afterwards. Here they stay in the model while the codes are tested.

**Reported without a verdict:** how much of the differences in scores the codes explain, each training run alone, the test without step 1, and the people that no network was trained on.

## Rules and verdicts

**Question 1, does it add?** The test runs on all sixteen regions together and on each region alone. The smallest chance counts, corrected for having tried all of them.

| Corrected chance (p) | Verdict | What the paper may say |
| --- | --- | --- |
| .05 or less | Regions add | “Region codes add to FreeSurfer’s measures in explaining cognition.” It may not say “new disease features” (see Limits) |
| Above .05 | No extra found | Only better reading and less bias. It must also say how small an extra the test could have seen |

**Question 2, is it our method?** This is read only if question 1 gives a yes. Each of the other three codes is compared with the region codes. First the other code joins the known measures and the regions are tested again. Then the two swap places. With three comparisons, the bar is .017.

| Do regions add to the other code? | Does the other code add to regions? | Verdict |
| --- | --- | --- |
| Yes | No | Regions show more |
| Yes | Yes | Each shows something the other does not |
| No | Yes | The other code shows more |
| No | No | Cannot tell them apart |

**Question 3, where?** This is also read only after a yes. A region counts if its own chance is .05 or less, corrected for sixteen tries.

**Question 4, disease markers.** The six markers of stage 322 each get question 1’s test, on the people who have that marker. They are read whatever question 1 says. The bar is corrected for six tries (Holm).

## Checks that must pass first

These use the real people and codes, but not the real scores. Checks 2 and 3 use the people of question 1. If a check fails, no real score is read.

1. **Same people.** Every code holds the same people in the same order.
2. **False alarms.** Make 200 scores that follow the known measures only. Ten yeses are expected by chance, and at most 16 are allowed.
3. **A planted extra.** Make 200 scores in which a pattern from one region adds 10% of the differences between people. The pattern comes from one training run, and the test uses the other two. At least 160 must give a yes. The same is done with 3, 5 and 7%, and the paper states the smallest size that is found at least 160 times.

One check uses real scores and comes just before question 1. With age, sex, APOE4 and education as the only known measures, the region codes must add to cognition, as in stage 320. If they do not, something is wrong and question 1 is not read.

**Changed on 26 December, before any real data:** check 3 first asked for 160 finds at 5%. On four made-up studies of real size, the script found between 152 and 162 at that size. Nothing was wrong with the test, so bad luck alone could have stopped it. At 10% it found between 184 and 195. The smallest size found often enough was 5% once and 7% three times.

## Settled while writing the script

The rules left these points open. I fixed them before any real score was read.

- **Site and scanner** have their own part in the model of known measures, because both the scores and the codes differ between sites.
- **The six markers** are those of stage 322: amyloid PET, Aβ42/40, p-tau217, tau PET, NfL and GFAP, each measured within a year of the scan. The script reads people, cognition and markers with that stage’s own code.
- **Question 4 is weaker than I thought.** With the whole FreeSurfer table, about 390 people have NfL and GFAP, and about 470 have tau PET (stage 159). More have the other three markers.
- **For amyloid PET,** the tracer used for the scan counts as known too, because the tracers do not read quite alike.
- **Whole-brain codes** go through step 1 with the same settings as one region. No other setting helped them on made-up data.

## How small an extra it can see

These numbers come from the finished script, on made-up studies of 650 people. The made-up codes read FreeSurfer’s measures about as well as the real ones do. An extra of 2% means that the codes explain 2% of the differences in scores, on top of the known measures.

| Made-up study (200 of each) | How often the test says yes |
| --- | --- |
| No extra | 5% on average (3 to 8%) |
| An extra of 2% in one region | 30% |
| An extra of 3% in one region | 46% |
| An extra of 5% in one region | 89% |
| An extra of 5% spread over six regions | 56% |

So a no would make an extra of 5% in one region unlikely. It would say little about one of 2 or 3%. “No extra” covers five kinds of study: plain scores, skewed scores, strong curved effects, large differences between sites, and a region that copies the three measures that matter most.

A first version of the script found 60% for 3% and 93% for 5%. The finished one also counts site, scanner and scan quality as known, and its scores are ten noisy tests, like the real ones.

**Simpler versions did worse** (tried with the first version):

- **Without the ten picked measures,** a region that only copied three known measures gave a false yes in 74% of studies.
- **Without step 1,** an extra of 3% was found in 13% of studies, not 60%.
- **The gain in held-out R²,** which stage 209 used, did not move at all for an extra of 5%.

**Question 2 is blunter.** With an extra of 5% in one region, it said “regions show more” in 45% of 60 studies when the whole-brain code lacked the extra. It said the same in 43% when that code held the extra too, mixed in with everything else. So its verdict is about what this many people can read from a code, not about what the code holds.

**Question 4 sees only large extras.** After the correction for six, it found an extra of 10% in one region in 82% of made-up studies with 600 people, but in 29% with 400. So a no for NfL or GFAP would say little. With nothing planted, at least one of the six markers gave a false yes in 4% of 190 studies, and the rule allows 5%.

The real codes may behave differently, so check 3 repeats this on them. It is a harder version, because the pattern comes from one training run and only the other two are tested. On made-up codes it found an extra of 5% in 79% of studies, against 89% above.

## Known before these rules

- **For a yes.** The lower left region (hippocampus and amygdala) explains 21% of what age, sex and APOE4 leave of cognition, and all sixteen regions explain 32% (stage 320). The known measures were not in that model.
- **Against.** Small whole-brain codes added nothing for any of ten disease markers beyond FreeSurfer’s table, though the test was too weak to rule a small extra out. The autoencoder added a little for one marker, NfL (stage 159). About half of that went away once scan quality was added (stage 164).
- **Against.** No code added to FreeSurfer’s table for the small parts of the hippocampus (stages 209 and 231).
- **From another group.** On ADNI, ordinary self-supervised codes did worse than FreeSurfer in the disease tasks. A code trained by region to learn what FreeSurfer misses did better in most ([Reynolds et al., 2026](https://arxiv.org/abs/2601.16467)).

## Limits and cost

- **A yes does not prove a new feature.** The codes may only be a second reading of something that FreeSurfer measures with some error. In made-up data where its measures were 90% reliable, that alone gave a yes in about 9% of studies, against the usual 5%.
- **An extra that only one scan shows can be missed,** because step 1 keeps what T1 and FLAIR agree on.
- **It shows a link, not a cause.** The scans and the scores come from one point in time.
- **People whose FreeSurfer run failed are left out.** Codes would look better for them for the wrong reason.
- **A win over the autoencoder has two possible reasons,** the regions and the loss. Experiment 23 in the draft separates them.

**Cost.** No training. The script is ready, and every saved code it needs is on the cluster (looked up on 26 December). It is one CPU job of under an hour (my estimate). The next free stage number was 344.

## Expectation, before any result

My confidence is low.

- **Question 1:** a yes about one time in three. “No extra found” is more likely, and a real extra of 2% would usually be missed.
- **Questions 2 and 3, if there is a yes:** the lower left region carries it. Most of the comparisons end in “cannot tell them apart”.
- **Question 4:** no extra for any marker, because fewer people have them (536 to 818 in stage 322).
