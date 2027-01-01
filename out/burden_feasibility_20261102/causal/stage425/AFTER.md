# Stage 425, after the results (29 Dec 2026, 09:29 GMT)

All four rules hold; numbers in `back/rule.txt`, `back/result.json`; second program agrees.

| | small matches | one match | autoencoder | 16 regions |
|---|---|---|---|---|
| R2, both kinds | .402 | .346 | .324 | .411 |
| bias left, gentler (nothing adjusted .656) | .346 | .400 | .404 | .327 |
| measures of 146 with half the bias gone | 39 | 23 | 23 | 47 |

What the headline does not say:

- Rule 3 holds by its line (.02), but the regions are a little better (-.009 [-.015, -.004]), above all for the brain stem, the third ventricle and the temporal horns.
- The autoencoder reads the lateral ventricles best (.901 against .886); one match reads the third and fourth ventricle better than small matches.
- A reader fitted on three studies and judged on the fourth: PREVENT-AD and POPPY keep the leads, EPAD shows none, and SABRE breaks for every code (R2 -.67 to -2.20; regions also break on EPAD, -2.86). The "leads" of rule.txt in those lines mean nothing. The cause was not looked into.
- More than half of the bias stays for most measures with every code.
- White-matter lesions cannot be read: GIF gives 0 mL in everybody.
