# Stage 418, attempt B2: two more inputs for untrained networks. Written before any of it was run.

Asked for by the project's coordinator (relay of 28 Dec 2026, 21:38 GMT). A processor job. Known when this was written: attempt B's four inputs (mean of the code over T1, FLAIR and four starts: as drawn .019, turned up .099, equal spread .135, equal spread then turned up .374), attempts A, C, D1 and D2 on the first draw.

- Scans, people, reader, network, starts (42, 1, 2, 3) and layers as in attempt B (RULES.md). The two new inputs have three channels: (a) the three levels of RULES_E.md (fine, middle, coarse), each at equal spread; (b) the same three levels turned up together: patterns of the three levels side by side, floor .01, the part outside the training people's patterns left out.
- The first layer therefore takes three channels. Only its weights are drawn new (torch's usual start for three channels, generator 41800 + start); everything after it is attempt B's start.
- **What it decides:** the input of G1 is the one with the highest mean of the code over T1, FLAIR and the four starts, among all six. No bar: the best is taken, however small the lead. A lead below .05 is said to be no clear lead.
- Described: the 8 mm layer and the layer before the code.
- Checks: "equal spread, then turned up", start 42, made again here, reads within .005 of attempt B; shuffled amounts below .05 for the codes.
- What cannot be concluded: untrained networks show what the input lets through, not what training keeps.
