# Part AB (the coordinator's words, relay of 16:18:23 GMT, 29 Dec 2026, copied word for word before anything of it was read)
PART AB: does contrastive's lead on ADNI hold when the autoencoder is stopped at its best step?
Reading: the usual reader of the 253 measures (272 new people), code and 8 mm layer, T1 alone, FLAIR alone, both scans, at every saved step. Networks: the paper's three pairs at 2 mm; the six at 1 mm if earlier steps were saved; the tuned autoencoder if its were.
The autoencoder's best step = the saved step with the lowest rebuilding error on the 275 people kept apart, copy by copy. No measure plays a part in that choice. If the step with the lowest logged error wasn't saved, take the saved one next to it with the lower error and say which. Contrastive stays at its last step.
ab1: contrastive inside, both scans, at least .03 above the autoencoder at its best step, intervals above 0, 3 of 3 at 2 mm (6 of 6 at 1 mm if it can be read).
ab2: the codes from one scan, at least .03 above, intervals above 0, 3 of 3 (6 of 6).
Described: codes with both scans, each kind at every step, the tuned autoencoder at its best step.
The known numbers of the last steps must come out first. Predictions: both hold, and the autoencoder's best step reads within .02 of its last.
---
Settled before reading (ab_bends.py):
- "At least .03 above, intervals above 0, 3 of 3": taken strictly. Each pair by itself must be at least .03 ahead with its interval (1,000 draws of the 272 people, readers not refitted) above 0; for ab2 with T1 alone and with FLAIR alone. The mean of the pairs is printed beside it.
- Best step: lowest logged rebuilding error after step 0; every logged step (every 2,000) was saved. The 272 people read are among the 275 whose error picks the step, which can only favour the autoencoder.
- 1 mm: contrastive stays at the step the paper uses (its own stop, 10,000 to 16,000); its step 20,000 is printed beside it and does not decide. Autoencoder: best of its ten steps.
- Known numbers first: the networks at their last steps must give the saved codes within .01 of a unit's spread and the saved readings of stages 432 (2 mm) and 406 (1 mm) within .002 in the weighted mean, or nothing is said.
- The verdict is given for 2 mm and 1 mm apart; ab1 and ab2 hold only if both sizes hold.
