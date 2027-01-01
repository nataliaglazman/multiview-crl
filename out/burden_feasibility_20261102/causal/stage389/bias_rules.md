
## Separate effect check added before seeing any new recovery or bias result

28 Dec 2026 09:08 GMT. A better reading may leave the treatment estimate unchanged.
Describe both scans together on both main panels, every method and arm. Use the
200 simulated studies from stage 306 (seeds 100–299), same treatment and outcome
draws, true average effect 1, same estimator, folds and fixed penalties. Bias is
mean estimate minus truth. Use both scans side by side as saved. For Join rescale
each two-scan run by its own root mean square training column spread to balance
runs. For Compress use the projected values. Verify the original 10-unit contrastive
estimates against stage 306. Report changes in bias and in the lead, defined as
autoencoder bias minus contrastive bias. Pair across studies and show a 95% interval
resampling the studies, conditional on these same people and ten runs. A larger
lead needs less contrastive bias and an increase in the lead, both intervals above
zero. Show sizes even if the intervals include zero. Expect a small contrastive
gain at 8, uncertain whether the lead grows.
