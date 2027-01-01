# Stage 412: new codes from the 8 mm layer. ON HOLD, nothing frozen, nothing sent

- 28 Dec 2026, 18:52 GMT. Natalia, 18:49 GMT, on the first recipe (the 512 strongest patterns of the 8 mm averages): "also this way doesn't fit the theory, because we dont actually remove style". The project's assistant withdrew the card and is writing a recipe that keeps what T1 and FLAIR share.
- `code412.py`: a draft for the first recipe. It has only been compiled, never run, not even on made-up data.
- Looked up: CCA after training was turned down by the user in November (HANDOFF_archive_20261127.md, lines 4056 and 4479; no reason recorded). Nearest results: stage 386 (W3, W4), 309, 354, 358.

## 28 Dec 19:10: recipe changed, then paused

- Natalia (18:49): the plain squeeze "doesn't fit the theory, because we dont actually remove style". The recipe became a small T1-FLAIR matching layer per 8 mm box (stage 256's step). `code412.py` is still the draft for the first recipe and has never been run.
- Paused about 19:00 while a version built into the training is considered. Nothing is approved; no real layer has been read with new code.
- Made-up design test (`design/sim412.py`, results `design/f_*.json`): one seed, 4 shared patterns a box. First / second network's R2:

| world | uncut | plain squeeze | 2 a box | 8 a box | 32 a box |
|---|---|---|---|---|---|
| lead in what both scans show | .356 / .115 | .334 / .079 | .303 / .054 | .364 / .072 | .363 / .085 |
| lead only in T1's own patterns | .320 / .115 | .287 / .079 | .059 / .054 | .199 / .072 | .266 / .085 |

- Only 2 a box rejects the T1-only lead. No lead is found in the world without one, at any width.
- Open: 2, 8 and 16 shared patterns, more seeds. "How well the other scan predicts the code" does not rank the squeeze as less clean, so the style check needs another definition before rules are frozen.
