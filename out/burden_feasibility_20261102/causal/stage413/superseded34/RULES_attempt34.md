# Attempt 34: the same wide networks as an autoencoder (Natalia's card of 29 Dec 2026, 11:07:10 GMT: "Yes, up to 38 hours")

--- The coordinator's words, relays of 11:07:06, 11:07:39 and 11:09:45 GMT, copied word for word. The project file recover-faint-factors/rules/RULES_attempt34.md that they name can't be opened from this PC; this is its short form as sent. ---
Q512 = autoencoder with 512 numbers against attempt 30's three look-alike networks; Q128 = autoencoder with 128 numbers against attempt 33. Same encoder, people, random moves, 20,000 steps, saved steps and reader. The autoencoder rebuilds its own scan as on ADNI. Seed 6 first: 512 turned up AND 512 as drawn (the better kind by its weaker scan at step 20,000 is used from then on), contrastive with 128 and look-alikes, autoencoder with 128. A question goes on with seeds 7 and 8 only if contrastive's weaker scan is at least .15 ahead for seed 6. CONTRASTIVE LEADS = weaker scan at step 20,000 at least .15 above the autoencoder's in 3 of 3 seeds, each interval above 0, and still ahead in 3 of 3 when every autoencoder is read at its own best saved step. Everything else = no lead shown. Printed beside every row: 512 and 128 loudest patterns. Predictions: autoencoder 512 .25/.45, 128 .10/.25, contrastive 128 .37/.60.
UNDERTRAINED? If an autoencoder's weaker scan still rises by .03 or more from step 16,000 to 20,000, a lead may only be told as 'after equally long training', and the error of rebuilding new people's scans at the saved steps is printed beside it.
If contrastive's weaker scan is less than .15 ahead of the autoencoder for seed 6, that question stops and you tell me before anything more trains. If all of 2 and 3 can't fit into 8 hours, say it before starting and we drop seeds, not rules.
--- END ---

What these words leave open, settled by me before anything of it trained (11:12 GMT):
- Command: attempt 30's (run30.sh), plus --recon-only and the width. So the look-alike batches stay, as in the ADNI autoencoder (stage 344: the contrastive recipe plus --recon-only). The input is moved, the target is the same scan unmoved, also as there. Saved every 2,000 steps, with the rebuilding error on people outside training at each.
- Attempt 33 (RULES_attempt33.md, copied before) trains with the same script. Its start condition reads arm B, seed 6; its limit "29.5 hours" is replaced by the new card's 38 (own stop 37.5), and it has seeds 6, 7 and 8 here.
- Spot = own part of the spot in the 1,000 new people, read with wide413.read. "Weaker scan" = the lower of T1 and FLAIR, for each network on its own.
- Interval: 2,000 resamples of the 1,000 people with the reader's held-out predictions kept; in each, contrastive's weaker scan minus the autoencoder's; 2.5th to 97.5th percentile.
- Best saved step = the highest weaker scan of the ten saved steps, chosen on the same people (this favours the autoencoder).
- If the autoencoder does better on scans as drawn, the contrastive side stays as it is (turned up).
- It counts as attempt 34, and the 128-number contrastive networks as attempt 33, whatever comes out.
