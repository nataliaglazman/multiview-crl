# Stage 421: result (29 Dec 2026, 07:21; recounted)

- **PASS.** Many small matches at 1 mm .330; autoencoder .251 (+.079 [.069, .090], pairs .078 .076 .083); one match .269 (+.061 [.050, .075], pairs .056 .069 .058).
- Bias left (gentler / usual): .376 / .450; one match .426 / .479; autoencoder .428 / .488; 16 region networks .377 / .458.
- Described, no line fixed beforehand: +.015 [.005, .025] over the 16 region networks (.315), 3 of 3 pairs, nearly all from cortical thickness (.229 against .177); area and cortical volume level; bias level (gentler) or .009 less (usual).
- Small matches right on validation people .49, on training people .98: learned by heart to a large part.
- Limits: the autoencoder had no small matches (at 2 mm they cut the lead from .064 to .010, stage 420); own-scan answers not tested at 1 mm; same 272 people; scans not lined up; 1 mm against 2 mm not a planned comparison.
- 69,140 s of cards (19.2 hours). Every bias checked to be from both scans.
- Lead: one whole-brain network with small matches reads what 16 region networks read. Needs new people (AMIGO) and a rule first; needs Natalia's yes.

## Read from the saved results, 29 Dec 2026 (nothing run on the cluster; `paper/`)

- **Bias at least halved, of 245** (stage 395's count, gentler adjustment, middle of three copies, step 20,000; its own check passes): small matches 39 (43, 37, 41), 16 regions 52 (54, 50, 48), one match 21, autoencoder 16. At 2 mm: small matches 38, own-scan small matches 43, autoencoder with small matches 46, one match 18, autoencoder 19. So equal mean bias with the regions, but fewer measures past the half-way line (cortical area 3 against 10, cortical volume 9 against 15).
- Against the 16 regions, small matches read 157 of 253 measures better: 65 of 68 thicknesses, 92 of the other 185. Ventricles are read worse: -.022 [-.047, -.003].
- Training one copy to step 20,000 on V100s: small matches 6.4 hours, 16 region networks about 13.0 (four cards for 3.2 hours).
