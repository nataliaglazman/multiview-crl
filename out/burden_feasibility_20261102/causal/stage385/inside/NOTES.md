# Inside the simulated networks: does contrastive hold more than it says, where the truth is known?

Asked by the project's assistant, 29 Dec 2026, 11:00:36 GMT, after Natalia's message of 10:31:04 GMT. Saved networks, simulated brains, processor only, no training. Written 11:07 GMT, before any reading here.

**Rules (from the note, short form of `RULES_known-truth-inside.md`, which this session cannot open).** Layer c, both scans, mean R2 of the seven factors' own parts:
- LEADS INSIDE, TRUTH KNOWN: contrastive at least .03 above the autoencoder, 95% interval over people (2,000 resamples) above 0, ahead in at least 4 of 5 pairs, and not below its own untrained start.
- NO LEAD INSIDE: the whole interval lies below .03.
- Otherwise: can't tell. Prediction: contrastive leads by .03 to .08, mostly through lesion burden.
- Check first: the code layer must come close to stage 385's burden (.68 contrastive, about 0 autoencoder). If not: stop, no verdict.

**Networks.** Seeds 66 to 70, five pairs, all files exist: contrastive (stage 97) and the autoencoder with contrastive's shifts and turns (stage 385's AE-shift). Both have the same start for a seed, so there is one untrained start a pair. Codes of 10.
**People.** Stage 385's 1,000 new ones, unmoved scans, five folds within them.
**Layers.** The encoder: two convolutions with stride 2 (64 -> 32 -> 16 cells a side), a third at 16 cells a side with 64 channels, then two residual blocks.
- (a) the code, 10 numbers a scan;
- (b) the last map, after the second residual block, 64 x 16 x 16 x 16 = 262,144 numbers a scan;
- (c) the third convolution after its normalisation (what it hands on), averaged over 8 x 8 x 4 boxes of 2 x 2 x 4 cells: 256 boxes, 16,384 numbers a scan. 16 cells a side do not divide by 6.
**Reader.** Stage 384's (ridge, then a Gaussian kernel on the rest, "wide" grid, every setting picked by leave-one-out in the fitting people). Layers b and c: numbers with a spread under 1e-6 left out, standardised, cut at +-20, standardised again.
**Interval.** Held-out predictions, 2,000 resamples of the people, mean over the five pairs; the networks are not redrawn (the rule asks for people only).

**Chosen here, not in the note.** The untrained code's normalising statistics are filled from 320 training people (`causal_bundle.calibrate`'s default is 960), to save time; layers b and c do not use them. As a further check, the trained codes computed here must equal stage 385's saved codes.

**Changes before any score of layers b or c, 29 Dec about 11:33 GMT.** The PC is very busy, the first network was not finished after 20 minutes and memory fell to 5 GB, so I stopped it; it printed nothing. Then: (1) products between people in 32-bit numbers (checked on made-up data against the 64-bit
program: same columns kept, products equal within 3e-7); (2) one scan type at a time in memory; (3) layers a and c for all networks first, because the rule needs only them, layer b afterwards; (4) 6 threads; (5) if fewer than 10 GB are free, the run waits up to an hour, then stops.

**Speed, 11:58 GMT.** `run3.sh` read networks 2 to 15 three at a time (2 threads each); same program and rules. Result files 12:15 (layers a, c) and 12:42 (layer b). (The time of the changes above was corrected after the run from 11:40 to about 11:33, so `frozen.sha256` no longer matches this file.)

## Results (`out/result.txt`)

Check on the codes passes: burden .68 / .69 contrastive (T1 / FLAIR), about 0 autoencoder. **Verdict: NO LEAD INSIDE.** Both scans, mean of seven own parts (contrastive, autoencoder, untrained, gap):
- codes .885, .668, .102, +.217 [.209, .227];
- **third convolution .901, .877, .811, +.024 [.021, .027], 5 of 5**; burden .748, .669, .593, +.079;
- last map (described only) .909, .875, .792, +.034 [.030, .038], 5 of 5; burden .767, .645, .536, +.122.

The right person is picked among the 1,000 in 66% (.51 to .87 over the five contrastive networks), autoencoder 1.7%.

`ae_landscapes.csv`, `ae_landscapes_x10.csv`: stage 341's autoencoders at x .05 and x .1 with stage 387's reader and bias program: 0 of 40 keep the factor.
