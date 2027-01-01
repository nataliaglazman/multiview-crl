# Stage 399: peel again and again, on the simulated brains

**CANCELLED 28 Dec 2026, about 15:52 GMT, before any training, by the project's assistant.** Rules frozen 15:20 GMT (`rules_frozen.md`, sha256 26e06b03bc06), left as they are, as is the code. There is no result: nothing about rounds 3 to 5 may be quoted.

**The assistant's reason** (its own check on numbers from stage 302's scans, not repeated here): among the patterns that both scans share, the spot's strongest is about number 240, and a round takes out 11, so after five more rounds about 185 louder ones are still ahead of it. A small stand-in network trained on those numbers reads the spot at about .00 after each of five further rounds, also with the pictures whitened (four strengths) or with the loudest 64, 128, 200 or 300 patterns taken out. The stand-in is weaker than the 3D network: strong evidence, not proof. A "does not" was nearly certain and would have cost the card a night.

**What ran:** only a rehearsal on the processor (2 chains, networks of 10 steps, rounds 3 and 4; round 5 stopped while its leftovers were being built). It tested the code. Its leftovers, runs and logs are removed; the small files of its looks are in `smoke/`. The code was never frozen (no `tested.sha256`), so `run399.sh` refuses to start a real run.
