
## Separate look at saved ADNI averages, 28 Dec at 09:11 GMT

This is an exploratory reanalysis. The contrast in the plain mean was already
visible in stage 371's plot inputs. It combines scan types within one model,
independent of the synthetic three-run test. No subject records, training or
scoring of new people. ADNI is the Alzheimer's Disease Neuroimaging Initiative.

For 1 mm whole-brain scans, compare two ways of using the same pair of codes.
Side by side uses both codes. Average uses the mean of corresponding coordinates
after centring and scaling each view on the network training people. Contrastive
training pairs these coordinates. An autoencoder can use different coordinates.
Use the same number of training steps for the two losses within each run.
Stage 315 fixed averaging for contrastive and side by side for the autoencoder.
Keep the autoencoder's side-by-side result intact. Check its averaged version
and allow it the better of the two wherever both scores are available.

Use stage 371's plot data for all 253 FreeSurfer measurements, 272 people outside
encoder training. The plain mean takes the middle run separately per measure,
then averages measures. Inspect the three individual runs. Verify across widths
on stage 315's 192-measure subset. Report the regional result separately.

If aggregate resamples are available, recompute the mean weighting four families
equally, using the middle of the three family-balanced run scores as in stage 371.
Check the original plain means to .0001. Pair all differences over the same 1,000
resamples of people, including the same resampled run indices for each arm.
Show the change from side by side with a 95% interval. Expect about .018 better
for contrastive, less for regional encoders. The repeated use of these people and
only three training runs limit inference. No claim about bias from this analysis.
