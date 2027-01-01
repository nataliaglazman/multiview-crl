# Stage 468: how it was built and what was tested (30 Dec 2026)

Trainer `warm.py` is stage 301's by exact replacements (`build468.py`); the new parts are in `local468.py`. `go468.sh` is the watcher (log `watch.log`; after a restart of this PC run it again, nothing is sent twice). Made-up data only below; no scan of a real person was used.

- `trial468.log`: with the options off the copy gives stage 301's weights and report exactly (contrastive and autoencoder); both jobs end to end; killed after a save and continued = unbroken run; the time limit; a changed file refused.
- `gradients468.txt`: both pictures reach content, style and both decoders; the penalties reach what they should.
- Full-size scans on this PC's card: .09 s a step for the match alone, .17 for the autoencoder and R, .25 for S. On the V100s the first two took .12 and .24, so S about .35: about 2.1 h and 1.4 h.
- 2,000 steps of S on made-up scans with a shared and an own part: rebuilding error .12, with another person's style .19, with another person's content .34.
- `trial_score468.log`: three made-up worlds (S better and clean, no gain, anatomy put into the style) give the words they were built for; `recount468.py` agrees.

**Departures from the design in the brief.** (1) The penalty's weight is set on the plain squared correlations with chance left in, not on the penalty after chance is taken out: that value can start near 0 and gave a weight of 639. (2) The 253 measures' "faintest third" is stage 418's set of 64.

**Not tested:** full-size scans on a V100; the starting size of the losses on real scans, so the two weights; the scoring on the cluster's own tables.
