# The count of halved measures with each site's average taken out: the paper's headline codes

29 Dec 2026, about 04:50 GMT, before any of it was computed; asked for by the project's coordinator (relay of 04:45 GMT). Described only, no rule. Saved features, processor only.
Same count as stage 395's: 245 measures, 272 people, both scans, the gentler adjustment, at least half of the bias gone; the middle of three runs, then each run.
**Taken out:** from every number of a scan's code the average of the person's site, worked out from the 1,121 training people only and pulled towards the average of all by n/(n + 5); a site without training people keeps its numbers (aside418.average_out, as for the counts 12, 19 and 29 before).
**Codes:** 16 regions (three runs), with 512 local-detail numbers beside them, with the public network (512) beside them; SimCLR cut to 512 numbers and uncut (the paper's 97); SimCLR 512 + 512 local detail; the 2 mm autoencoder (three); the 8 mm layer of the 1 mm whole-brain networks (stage 406, seeds 42, 1, 2), as it is and with the site out.
**Checks:** the products of Rc0, uncut SimCLR and one 8 mm layer, made without taking anything out, are the saved ones within 1e-6; the simulated studies are the saved ones. The counts as they are: 52 regions, 74 and 97 SimCLR (stages 371, 395).
**Limit.** Sites also differ in people (age, illness), so the site's average holds some anatomy: a fall is an upper limit of what the scanner did, not a measure of it. The measures themselves keep their site differences.

Added before the job was sent: attempt R's one missing bias (h512N, one_bias418.py), described only; check: gN's saved bias comes back within .0005.
