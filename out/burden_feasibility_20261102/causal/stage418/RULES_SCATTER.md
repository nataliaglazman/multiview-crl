# Stage 418: spots at a random place in every person ("scattered draw"). Written before any of it was drawn or read.

Asked for by the project's coordinator (relays of 28 Dec 2026, 22:45 and 22:52 GMT). A processor job: no network trained, no labels in the numbers. Known when this was written: the numbers of RULES_E.md and RULES_G.md hold 32 drawn spots that lie at the same places in everybody; the local-detail numbers of RULES_LOCAL.md bring back lesion load on the coordinator's made-up brains; nothing about them on ADNI.

**Question.** Real lesions do not lie at the same places in everybody. Do numbers learned without labels still hold how many spots a person has?

**The draw.** Every person of the 1,552 gets a number of spots between 2 and 40, even in its logarithm, drawn by chance and independent of everything else. Spots are the 8 mm balls of stage 355 at the contrast of real lesions (its median T1 and FLAIR contrasts, full strength for every spot; drawn at 1 mm, averaged to 2 mm with each scan's own scaling). Places: by chance among the voxels of 1 mm where at least 95% of the ball is that person's own white matter (T1 above stage 340's cut between grey and white), at least 8 mm from middle to middle; the same places in T1 and FLAIR. If a person's spots do not fit in 100 random orders, the share goes down to 90, 85, 80 and 75%; how many people need that is reported; if a person's spots do not fit at 75%, the job stops. Seed 4184. **The factor: the logarithm of the number of spots.** Drawn once.

**The numbers,** learned on the 1,121 training people's changed scans, read for the 431 others with stage 409's reader (brain volume beside them, as before), from T1 and from FLAIR alone:
- candidates: **"local 512"** (RULES_LOCAL.md's seven maps, the 512 loudest patterns) and **"three levels + local"** (384 loudest patterns of attempt D1 beside 128 of local detail: 512 numbers);
- beside them: 512 plain patterns; D1; D2; E1 (three starts); local 128; "simple 128";
- with labels: the reader on the whole scan as it is, and on all seven maps. The first cannot find spots that move, so the second is the yardstick.

**Rule, for each candidate.** HOLDS if R2 is .40 or more from T1 and from FLAIR; IN PART if only from FLAIR; NO otherwise. If the reader with labels on the seven maps gets below .50 in a scan type, THE DRAW CANNOT TELL there. Two candidates, one draw: a HOLDS is confirmed on a new draw before it is called a fix.
Described: each candidate minus 512 plain patterns and minus D1, with intervals over people.

**Checks. A failed one stops the job.** Stage 364's scans; the 2 mm scans are the block means of the 1 mm scans at the spots (stage 355's gate, .01); nothing changes outside the spots; the shuffled factor is read below .05 by every set; all finite.

**What cannot be concluded.** Round, equal spots are easier than real lesions, which differ in size, shape and contrast and lie mostly beside the ventricles. The contrastive networks are not read here: they never saw such spots, and running them on the changed scans needs a graphics card.
