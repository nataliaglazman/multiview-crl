<!-- RULES START -->
## Rules (27 Dec 2026, before any score of a joined code)

**Terms.** *Own part:* a FreeSurfer measure minus the table's top five components. *Read:* R2 on the 272 people no network trained on, averaged over the T1 code and the FLAIR code, by stage 330's reader (stage 317's; 982 people, 253 measures, its five folds, wide grids, one kernel per region among the choices). *Copy:* one training seed (42, 1, 2).

**Codes** (all saved; numbers per scan):

| name | code | numbers |
|---|---|---|
| F | 1 mm, 16 big regions (stage 330's F16), three copies | 512 |
| S | 1 mm, 64 small regions, each cut to its top 8 components (stage 330's F64at512), one copy | 512 |
| V | the public network's box features (stage 256: SimCLR, 256 boxes x 128): each box goes to the big region that holds most of its voxels; per region the top 32 components, features standardized, turned by a Hadamard matrix as stage 330 does | 512 |

All components are fitted on the 1,121 training people only, per scan type, never on the 272.

**Question B (the main one).** F + S against F + a second copy of F, 1,024 numbers each. Measure: mean over the 12 medial temporal own parts (stage 305's list).
**Question A.** F + V against F + a second copy of F, 1,024 numbers each. Measure: hippocampus own part, mean of left and right.

Each copy of F is the base in turn, and each other copy its partner; the mean over them is used (the three pairs, each counted alike). The gain is the difference of these means; its interval is the 2.5 and 97.5 percentiles over stage 330's 1,000 resamples of the 272 people, the same for both sides.

**Rule, for each question alone:**
- **"adds something"**: gain at least .03 and the whole interval above 0;
- **"nothing worth having"**: the interval's upper end below .03;
- **"can't tell"**: anything else.

**Gates; if one fails, nothing is reported and nothing is changed:**
1. Every file holds the same people in the same order, the public feature file included.
2. F's three copies read again: each measure within .002 of stage 330's saved reads, and copy 42 within .002 of stage 368's.
3. Made-up data through the same reader and rule, before any real score, on codes of the real size (982 people, three copies): a planted extra signal gives "adds something"; pure noise columns do not.

**Described only, no word drawn from it:** F alone, V alone, S alone; three copies of F; F + S + V; F + the 64 regions at full length (2,048) against three copies; the blurred small regions (B64at512) in S's place; the same at 2 mm (stage 305's codes as base; there are no 2 mm small regions, so the blurred ones stand in); hippocampus, entorhinal, parahippocampal and amygdala own parts separately; whole hippocampus; the 37 own parts; the ventricles' own parts; T1 and FLAIR apart; each base apart.

**Recount.** (1) Both main numbers again from the kept reads with separate code. (2) A second reader, written apart (own folds, own settings: ridge or one Gaussian kernel, picked per measure by leave-one-out error), refits the codes of both questions in the same job. It has no vote; if its gain has another sign or lies more than .03 away, the report says so first.

**Limits, named beforehand.** S has one copy, and the idea came from seeing its reads on these same 272 people, so a yes is not a fresh confirmation. The interval covers the choice of people, not training luck. S's cut to 8 components a region loses content. The reader treats each region as one block, so S has 64 blocks beside F's 16. V sees the 1 mm scans at 4 mm and much of it may be in one scan only.

**Expected (low confidence):** B: gain +.01 to +.04; "adds" 35%, "can't tell" 45%, "nothing" 20%. A: gain -.02 to +.02; "nothing" 55%, "can't tell" 40%, "adds" 5%.
<!-- RULES END -->
