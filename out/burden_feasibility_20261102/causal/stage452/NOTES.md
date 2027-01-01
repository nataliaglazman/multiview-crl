# Stage 452: results

Rules `RULES.md` (frozen 29 Dec 2026, 20:20:38 GMT). One processor job, `burden-s452`, 20:21:04 to 20:51:30 GMT, nothing trained, no subject ID. All gates pass; false links at most 4.8%. Tables: `python3 tables452.py`; links of 50% or more: `back/links452.json`.

**Main (contrastive, mean of three copies, one scan, .16), today -> shared node, %:**

| | 177 people | 613 people |
|---|---|---|
| no link, both kinds of cause | 91 -> 69, -22 [-37, -6] | 67 -> 34, -33 [-43, -24] |
| cause in one place: no link / right place / wrong place / whole | 93/2/4/0 -> 87/1/3/9 | 80/7/9/0 -> 52/6/7/38 |
| cause in the whole brain: no link / one place / whole | 89/11/0 -> 52/5/45 | 53/47/0 -> 15/12/83 |
| false links | 3.9 -> 3.1 | 4.6 -> 4.8 |

- **CORRECTS FOR IT: yes, at 177 and 613. FINDS THE PLACE BETTER: NOT SHOWN, at both.** Same words for left-right pairs, large to small, the group rule, and for the average of both scans.
- The new links go to the shared node. At 177 most of the gain is from whole-brain causes. A link to that node does not mean that the cause is spread out: 38% of one-place causes get it at 613.
- Large to small and the stricter group rule miss fewer (no link 61 and 63 at 177; 22 and 23 at 613) with fewer false links, but don't find the place better.
- Autoencoder (one copy, described): shared node 96 -> 93 at 177, 79 -> 43 at 613.
- Shared patterns (2 / 5 / 10) hold 8 / 15 / 22% of contrastive's codes and 33 / 49 / 61% of the autoencoder's; agreement of T1 and FLAIR: first two .99, .97 against .98, .73; the tenth .92 against .18 (seed 42). So the autoencoder's shared node is partly one scan's.
- One-scan part, parcels as they are -> own parts: 2 patterns .027 -> .036 against .21 -> .29; 10 patterns .064 against .41. Correcting does not take the one-scan part away.

**Real graphs (described, no winner, no arrows).** The chain APOE4 - amyloid - p-tau217 - NfL and p-tau217 - cognition stays. Shared node - cognition: contrastive 100% at 177 and 613; autoencoder 0% at 177 and 100% at 613. Strongest parcel for cognition: g09, 50 and 55% (contrastive); g04 41% at 177, g09 22% at 613 (autoencoder). Amyloid with no brain node; p-tau217 at most 20% with a part. Repeats draw 80% of the same people: a share is not a probability.

**Expected and found.** Assistant: holds at 613, narrowly or not at 177, place not better. Mine: the same, 45% for 177. It held at 177, with a wide interval.

**Added 29 Dec, after questions from the assistant.** Age, sex and APOE4 are roots: links among them are never tested (their 100% in `links452.json` means nothing; leave them out of drawings). The choice of 2 shared patterns at 177 people was made on the mean of both models; it isn't saved per model, so whether it held the autoencoder back can't be told. All settings with 5 or 10 patterns had more false links than today's (2.2%). Its 0% for shared node - cognition at 177 is the same in T1 and FLAIR, but holds for this setting only.
