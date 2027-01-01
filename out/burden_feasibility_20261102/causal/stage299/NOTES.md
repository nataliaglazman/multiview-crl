# Stage 299: C's g10 block trained alone (paused before any rules or code)

Claimed 21 Dec 18:40 by desktop session a2ff1eda. Asked "Set up a check of C's g10 block trained alone, to close the last open explanation?", the user: "Set it up".

- **Aim:** stage 293's last open plain explanation. C's 16 blocks trained together (one optimizer, one gradient clip, the loss divided by 16); each E run trained alone. Train C's g10 block alone (stage 275's trainer and command, a parcels file holding only g10) and compare it with E's g10 block.
- **Paused 18:44, before any rules, code or run:** while it was being set up, the user asked "wait can we use the e encoder for all the parcels? i want to see how that would do". That became stage 300. Nothing here was built.
- **Notes kept for a restart:** stage 275's post hoc trained g09 alone this way (`posthoc/g09/run.sh`: labels `np.where(g == 9, 0, -1)`, so the block is named g00). On the PC one parcel alone runs at 0.04 s a step. A run alone differs from the together run in three ways: its own gradient clip, the loss not divided by 16, and new draws of the start and the batches.

**22 Dec 02:59, still paused.** After stage 300 was read, the user was asked "Resume stage 299, C's g10 block trained alone?" and
answered "Not now". Do not start it or ask again unless the user brings it up or something it rests on changes.
