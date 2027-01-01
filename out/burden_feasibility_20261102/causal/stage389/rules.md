# Stage 389. Can combining runs widen the contrastive lead?

## Rules written 28 Dec 2026 before any new score

A code is the list of numbers an encoder gives one scan. Across training runs, the
contrastive encoder sometimes loses different factors. The autoencoder often loses
the same one. Can we keep the information from any of three runs? A second question
is whether we can do that at the original width. A previous merge predicted the other
view through a new narrow network and lost some factors. Here we first keep everything,
then test a linear compression based on agreement between scans.

Use saved simulated data only. Each panel has ten matched runs per method on the same
1,000 test people. The main panel has 8 numbers per scan (seeds 6–15), the comparison
panel 10 (66–75), as in stage 123. That comparison changes several training settings
besides the loss. At 8, contrastive already passed in 6/10 runs and the autoencoder
0/10. At 10 the counts were 10 and 0. The secondary panel is the small region from
stages 302 and 352, random batches, 8 numbers per scan, seeds 6–15. There the loss
comparison is tighter but the autoencoder was still improving and the region was
chosen to cover the faint spot. This tests the combination on existing models only.

- Compare every single run with ten trios in each panel. Trio i contains runs i,
  i+1 and i+3 in increasing seed order, wrapping at ten. Each run contributes three
  times, with the same trios for both methods. The trios overlap. Give exact counts
  for these panels, no test treating them as independent.
- **Join** the three codes side by side for each scan. All three runs cost the same
  number of encoder evaluations in each method. This triples the output width.
- **Compress** on the two main panels. From the 2,000 training people alone, whiten
  each run and scan type separately (make the directions have equal variance,
  with a ridge of .01 times mean variance for stability). Join these, then use
  the first d left and right singular directions of their cross-covariance, where
  d is one run's width. These are linear projections that favour patterns shared
  between scan types. At test time each scan type uses only its own three codes.
  The small region has no saved training codes here, so test Join there only.
- Read all own parts together through the same kernel ridge regression, using
  stage 278's scorer and settings unchanged. An own part is a factor's variation
  beyond its causes. Read T1 and FLAIR separately and also read both side by side.
  Check row identity and settings, and reproduce the original single-scan complete
  counts and the region's spot counts (7 vs 0). Stop on mismatch.
- Main measure at 8 is completeness. The weakest direction of all seven own parts
  and the weakest in the ventricle–burden pair must both reach .40 explained variation
  in each scan type. **Widens on completeness** if contrastive reaches at least 9/10
  and its lead grows by at least two of ten. Judge Join and Compress separately.
- **Average reading** is a different question. Mean R² across every own part with
  both scans, also the average of the two single-scan scores. A wider lead needs a
  contrastive improvement and an increase in contrastive minus autoencoder of at
  least .01 each. Always show the change in each method. Also report the weakest
  direction and individual factors. Never infer a bias difference from a reading.
- On the region, describe the same averages and whether the spot reaches .40 from
  each scan alone. No location or label is used to build any representation.
- Expected at 8 before scoring: Join passes completeness, Compress may discard an
  uncommon factor. At 10 there is no room to improve completeness. The autoencoder
  may gain as much in the average reading. In the region I expect a more consistent
  reading of the spot. This cannot establish an improvement on real scans.
