# Stage 458: contrastive's lead with regions under two harder checks

**Asked:** Natalia, card, 29 Dec 2026, 21:28:29 GMT, "Yes, both checks". Rules: `RULES.md`, frozen 21:45:57 GMT. One processor job, 21:47 to 22:09 GMT, all gates pass. Saved codes, no training, nothing committed.

**Verdict (177 people, scanner out and best test, one scan):** contrastive's lead with regions DOESN'T HOLD, just: 30% of made-up links found against 24% (untrained 15%), +6.8 points [-0.1, +13.6]. Both scans +5.7 [-1.1, +12.5]. All three contrastive copies are ahead (+6.6, +8.0, +5.7); there is one autoencoder copy, and its luck widens the interval. This is "zero not ruled out", not "no lead".
The autoencoder's lead with whole-brain codes, six pairs: SMALLER, BUT THERE with one scan (14 against 23%, 9.2 [4.8, 13.5]); HOLDS with both (16 against 26%, 10.0 [1.2, 18.9]).

| gap in points, one scan / both | regions, contrastive ahead | whole brain, autoencoder ahead |
|---|---|---|
| neither check | 12.0 / 11.5 HOLDS / HOLDS | 9.2 / 9.9 SMALLER / SMALLER |
| best test only | 9.6 / 6.7 SMALLER / SMALLER | 6.7 / 7.0 DOESN'T HOLD / DOESN'T HOLD |
| scanner out only | 6.8 / 5.7 DOESN'T HOLD / DOESN'T HOLD | 10.7 / 13.0 HOLDS / HOLDS |
| both | 6.8 / 5.7 DOESN'T HOLD / DOESN'T HOLD | 9.2 / 10.0 SMALLER / HOLDS |

- Taking the scanner out moves the regions' lead most. With the scanner out both region models chose a few patterns, so the two last rows are the same.
- 100 people, both checks: regions +5.4 [1.7, 9.1] SMALLER; whole brain 4.3 [-1.8, 10.4] DOESN'T HOLD. 613 people (mostly training people): regions +11.2 [5.5, 17.0] HOLDS; whole brain 6.5 [5.2, 7.7] SMALLER.
- Against untrained, 177: region contrastive +15.8, region autoencoder +9.1, whole-brain autoencoder +8.6, whole-brain contrastive -0.6 [-4.9, 3.7]: no gain from training shown.
- Markers that only the scanner moves are called linked in 5 to 15% of cases with 177 people and 11 to 36% with 613, scanner in; 3% scanner out.
- Site and settings (70 columns) explain 11 to 15% of the trained codes in training people and nothing in unseen people: partly overfitting. Taking them out costs power, so how much of the lost lead was scanner is not known.
- Brain - age, scanner out: with both scans region contrastive needs the fewest people (93% of draws at 60; autoencoder 86%); from T1 alone it needs more than the autoencoder (48 against 96% at 100).
- Numbers can't be put beside stage 456's: 16 whole-brain causes here, 4 there.

**Expected:** mine +9 (4 to 14) with 15% on DOESN'T HOLD, and the test to matter more than the scanner: the size was in range, the word and the order wrong. The assistant's 5 to 10 points: right.
**Open:** a second and third region autoencoder copy would narrow the interval. Training, not approved.

Files: `tables458.py` (tables), `drawing458.py` (people needed, `back/drawing.json` for graphs), `back/` (group results only).
