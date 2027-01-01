# Stage 418, contrastive against autoencoder, each with and without the second task: three copies each, one scan at a time and both scans

Written 29 Dec 2026, 06:54 GMT, before copies 1 and 2 of the autoencoder with the task had ended. Asked for by the project's coordinator (relays of 06:21 and 06:48 GMT) for Natalia's question "contrastive vs autoencoder with the fine detail task". Processor only.

- **Codes, 512 numbers, step 20,000, seeds 42, 1, 2:** contrastive, contrastive + task (L2), autoencoder, autoencoder + task. T1 alone, FLAIR alone, the mean of the two answers, both scans together.
- **Measured:** R2 of the 253 measures, own parts, the faintest third's own parts, lesion load; bias left by the usual and the gentler adjustment.
- **Rule, once for both scans and once for the mean of one scan:** contrastive + task LEADS over autoencoder + task if its R2 of the 253 measures is at least .015 higher, interval above 0 over the three pairs (same seed); otherwise ABOUT THE SAME. If it is .015 or more lower with the interval below 0: the autoencoder LEADS.
- KNOWN before: seed 42 of the autoencoder + task (both scans .311; against the three contrastive + task .009 [.004, .014] lower) and all other codes from both scans.
- The interval covers the 272 people and the draw of the three seeds.
