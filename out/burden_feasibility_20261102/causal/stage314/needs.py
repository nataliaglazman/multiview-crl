"""Lists every input of ways314.py's job, relative to adni/: codes, the recorded reads it must repeat, tables, scans."""
import breakdown312 as D
import finer304 as F
import ways314 as W

out = [str(p).split("ADNI/")[1] for w in D.WIDTHS for p in D.code_paths("ADNI", w).values()]
out += [str(p).split("ADNI/")[1] for c in W.OTHERS for p in F.code_paths("ADNI", c).values()]
out += [f for m in (*W.MAIN, *W.OTHERS) for t in ("whole", "own", "wmh") for w in ("T1", "FLAIR", "side") for f in W.recorded_files(m, t, w)]
out += [f"stage304/bias/parts/best_both_{c}_{i}of6.npz" for c in "RA" for i in range(6)] + ["stage281/score.json", "stage288/score.json"]
out += [f"bank_n4_96/{s}_{k}.npy" for s in ("train", "val", "test") for k in ("t1", "flair", "ids")]
out += ["stage105/anchors.csv", "stage138/freesurfer.csv", "bank_n4_64/manifest.csv", "stage112b/demographics.csv", "stage112b/apoe.csv", "stage115/upenn_plasma.csv", "stage115/mmse.csv",
        "stage146/tables", "stage173/tables", "stage208/tables/ADNI_PICSLASHS_14Dec2026.csv"]
print("\n".join(dict.fromkeys(out)))
