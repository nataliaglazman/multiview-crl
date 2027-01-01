# Attempt 34: the same wide networks as an autoencoder (Natalia's card of 29 Dec 2026, 11:07:10 GMT: "Yes, up to 38 hours")

--- The coordinator's words, relay of 11:15:23 GMT, copied word for word. It replaces the short form frozen at 11:13:02 (superseded34/); nothing had trained. ---
THE FULL RULES OF ATTEMPT 34, as they stand at 11:15 GMT. Please replace your frozen copy with this text and note the time; only points 8 and 9 are new, and nothing of this attempt has trained beyond your 300 trial steps.

Weaker scan = the lower of the readings of the spot's own part from T1 and from FLAIR, step 20,000.
Q512: attempt 30's three contrastive networks (turned up, look-alikes) against an autoencoder with 512 numbers. Q128: attempt 33 (contrastive, 128 numbers, turned up, look-alikes) against an autoencoder with 128 numbers.
Order: seed 6 first. A question goes on with seeds 7 and 8 only if contrastive's weaker scan is at least .15 ahead for seed 6; otherwise it stops and is told as "no lead".
1. CONTRASTIVE LEADS (each question by itself) = weaker scan at least .15 above the autoencoder's in 3 of 3 seeds, each interval over people above 0, and still ahead in 3 of 3 when every autoencoder is read at its own best saved step.
2. Everything else = "no lead shown", with the numbers. If the autoencoder is .15 ahead, that is said in the same words.
3. The seven other factors: mean own part of each network; said openly if contrastive pays for the spot with more than .05 there.
4. The 512 and the 128 loudest patterns without a network are printed beside every row.
5. Predictions: autoencoder with 512 numbers .25 / .45 (T1 / FLAIR), with 128 numbers .10 / .25; contrastive with 128 numbers .37 / .60.
6. Undertrained: if an autoencoder's weaker scan still rises by .03 or more from step 16,000 to 20,000, a lead may only be told as "after equally long training"; print the rebuilding error on new people at the saved steps.
7. Counts as attempt 34 whatever comes out. Nothing about ADNI follows from it.
8. NEW, fair batches: the autoencoder gets the same look-alike batches as its partner, as on ADNI. But an autoencoder compares nobody, so such batches can only slow it down, and a reviewer will say so. Therefore seed 6 with 512 numbers gets a third kind: turned-up scans, 32 RANDOM people. The best of the three kinds (turned up + look-alikes, turned up + random, as drawn + look-alikes; weaker scan at step 20,000) stands for the autoencoder from then on.
9. NEW: the autoencoder with 128 numbers is trained on turned-up scans in any case, because the 128 loudest patterns of the scans as drawn hold nothing of the spot. It uses random batches if those read at least .05 more with 512 numbers, otherwise look-alikes.

ROOM. At most 8 hours for attempts 33 and 34 together, my own stop is 37.5 of 38 in all, and only programs that you started may be stopped. If it doesn't fit, drop seeds, not rules. Order for the card: the autoencoder with 512 numbers (turned up + look-alikes) beside the two copies as soon as memory allows, then contrastive with 128, autoencoder 512 with random batches, autoencoder 512 as drawn, autoencoder 128. Never more side by side than the memory rule allows.
--- END ---

What these words leave open, settled by me before anything of it trained (11:12 GMT):
- Command: attempt 30's (run30.sh), plus --recon-only and the width; random batches are --code-neighbours 1999, as in stage 413. The look-alike batches stay, as in the ADNI autoencoder (stage 344: the contrastive recipe plus --recon-only). The input is moved, the target is the same scan unmoved, also as there. Saved every 2,000 steps, with the rebuilding error on people outside training at each.
- Attempt 33 (RULES_attempt33.md, copied before) trains with the same script. Its start condition reads arm B, seed 6; its limit "29.5 hours" is replaced by the new card's 38 (own stop 37.5), and it has seeds 6, 7 and 8 here.
- Spot = own part of the spot in the 1,000 new people, read with wide413.read. "Weaker scan" = the lower of T1 and FLAIR, for each network on its own.
- Interval: 2,000 resamples of the 1,000 people with the reader's held-out predictions kept; in each, contrastive's weaker scan minus the autoencoder's; 2.5th to 97.5th percentile.
- Best saved step = the highest weaker scan of the ten saved steps, chosen on the same people (this favours the autoencoder).
- It counts as attempt 34, and the 128-number contrastive networks as attempt 33, whatever comes out.
