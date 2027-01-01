# Stage 439: do the saved codes ignore scanner and movement?

Natalia, 29 Dec 2026, 16:19:42 GMT, on the card "Test on public scans whether our codes ignore scanner and movement?": **"Test the saved networks first"**. The option read: "No training. One night on the lab PC's processor, with 168 public
volunteers whose brains stay the same. A short answer and one figure tomorrow." The plan is the project's assistant's (16:21 GMT; additions 16:36 and 16:41 GMT). Not covered: training, cluster jobs, the graphics card, commits, pushes.

## Rules (written 29 Dec 2026, 18:07 GMT; no network, old or new, has seen a public scan)

### Scans

- **A, between scanners:** ds004712 (ON-Harmony), 20 people, the first session per person and scanner, T1 and FLAIR (240 scans). **B, movement:** ds004173 (MR-ART), 148 people, T1 only: still (148) and strong movement (147). Then, if time allows, slight
  movement (141) and second sessions on the same scanner (90).
- Prepared as the 2 mm ADNI scans were (`prep439.py`). What fails or looks wrong (brain volume, brightness, orientation, likeness to the ADNI mean) is listed before any network result is looked at.

### Networks: three copies each (seeds 42, 1, 2), T1 and FLAIR codes, and the 8 mm layer averaged in 256 boxes

Contrastive (stage 333); tuned autoencoder (353); plain autoencoder (344); the autoencoder that draws the other scan (432); stage 266's contrastive with moderate and with strong brightness changes, and their plain twin; untrained; described only: tuned
contrastive (404, set-up D), contrastive trained on two visits (319, every copy that exists). Each must give back its saved ADNI codes for a few people.

### Readers

Ridge readers (17 penalties, chosen per measure) for the 253 FreeSurfer measures of stage 371 and one for age, fitted on the same 710 ADNI training people. T1 code alone for B; T1 and FLAIR side by side for A. The ADNI scans and tables are made
again on this PC from the scans that are already here (the split, the FreeSurfer matching and the file names equal the cluster's by hash); no per-person file is copied from the cluster, and ADNI codes stay in memory.

### Fake difference F

D = change of a reading in the same person (strong minus still; scanner b minus scanner a) / the SD of that reading between the 272 ADNI test people. For each measure [(sum of D)² − sum of D²] / (N² − N) over the N people, averaged over the 253
measures, for A also over all pairs of scanners shared by at least 8 people; F is its root (negative becomes 0). Intervals: people drawn 2,000 times, w how often each is drawn, [(sum wD)² − sum w²D²] / [(sum w)² − sum w²]. One F a copy; the mean
of three copies against the mean of three, the same people in both.

### Verdicts (97.5% intervals)

1. **Movement, no addition** (B, strong against still): "contrastive codes already ignore movement better" if F of 333 is at most .75 of F of 353, the interval of the difference excludes 0, and three of three pairs agree.
2. **Scanner, with the addition** (A): "the code can be told to forget the scanner" if F of stage 266 (moderate and strong averaged) is at most .67 of F of its plain twin AND of 353, both intervals exclude 0, and three of three agree.

A network whose ADNI reading (mean R² over the 253 measures, 272 test people) is more than .02 lower than the one it is compared with cannot win. Expected beforehand: 333 has no lead over 353 between scanners, and may lose.

### Described only

Slight movement; movement for stage 266's networks; the other networks; the 8 mm layer; the change in predicted age, divided by how much the prediction changes per real year in the ADNI test people; how often a person's strong-movement scan is closest to
their own still scan among all people. As the floor for scanners: two sessions on one scanner. Too few people share a scanner there for F, so the root mean square of D is given, with that between scanners beside it.

**Can the code be cleaned afterwards?** (added 16:36 GMT) In half of the people, the change of the code between two conditions (B: strong minus still, T1; A: all differences between a person's scanners, T1 and FLAIR side by side), each unit divided by
its spread between ADNI training people; its main directions, not centred. The first 0, 1, 2, 4, 8, 16, 32 are taken out of the codes of the other half and of the ADNI codes, the readers fitted again; F in the other half and the ADNI reading.
Halves swapped and averaged, five random splits. For 333, 353 and stage 266's two.

### Gates

A second program, written separately, gives the same F values before any verdict is stated. Only group results leave this PC's /data.

### Known limits

20 people for scanners; young, healthy volunteers in both sets, against older ADNI people; ON-Harmony's T1s are defaced. The made-up movement of stage 442 was shaped by eye on two of the 148 people of B (000103 and 000149), after these saved networks were
trained; it does not touch the verdicts here.
