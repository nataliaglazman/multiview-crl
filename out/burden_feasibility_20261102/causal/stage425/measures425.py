"""Stage 425 (rules in NOTES.md): the fixed list of measures, made from GIF's label names only. Run once: writes measures425.json. No volume is read."""
import json
from pathlib import Path

CORTEX = """ACgG anterior cingulate gyrus|AIns anterior insula|AOrG anterior orbital gyrus|AnG angular gyrus|CO central operculum|Calc calcarine cortex|Cun cuneus|Ent entorhinal area|FO frontal operculum|FRP frontal pole|FuG fusiform gyrus|GRe gyrus rectus|IOG inferior occipital gyrus|ITG inferior temporal gyrus|LOrG lateral orbital gyrus|LiG lingual gyrus|MCgG middle cingulate gyrus|MFC medial frontal cortex|MFG middle frontal gyrus|MOG middle occipital gyrus|MOrG medial orbital gyrus|MPoG postcentral gyrus medial segment|MPrG precentral gyrus medial segment|MSFG superior frontal gyrus medial segment|MTG middle temporal gyrus|OCP occipital pole|OFuG occipital fusiform gyrus|OpIFG opercular part of the inferior frontal gyrus|OrIFG orbital part of the inferior frontal gyrus|PCgG posterior cingulate gyrus|PCu precuneus|PHG parahippocampal gyrus|PIns posterior insula|PO parietal operculum|POrG posterior orbital gyrus|PP planum polare|PT planum temporale|PoG postcentral gyrus|PrG precentral gyrus|SCA subcallosal area|SFG superior frontal gyrus|SMC supplementary motor cortex|SMG supramarginal gyrus|SOG superior occipital gyrus|SPL superior parietal lobule|STG superior temporal gyrus|TMP temporal pole|TTG transverse temporal gyrus|TrIFG triangular part of the inferior frontal gyrus""".split("|")
PAIRED = """Accumbens Area|Amygdala|Basal Forebrain|Caudate|Cerebellum Exterior|Cerebellum White Matter|Cingulate White Matter|Claustrum|Frontal White Matter|Hippocampus|Inf Lat Vent|Insula White Matter|Lateral Ventricle|Occipital White Matter|Pallidum|Parietal White Matter|Putamen|Temporal White Matter|Thalamus Proper|Ventral DC""".split("|")
SINGLE = {"3rd Ventricle": ["3rd Ventricle", "3rd Ventricle (Posterior part)"], **{x: [x] for x in ("4th Ventricle", "Brain Stem", "Pons", "Corpus Callosum", "Cerebellar Vermal Lobules I-V", "Cerebellar Vermal Lobules VI-VII", "Cerebellar Vermal Lobules VIII-X")}}
OUTSIDE = ["Non-Brain Outer Tissue", "NonBrain Low", "NonBrain Mid", "NonBrain High"]  # not part of the head size (as in stage 417)
UNUSED = ["5th Ventricle", "Optic Chiasm", "Non-ventricular CSF", *(f"{s} {x}" for s in ("Left", "Right") for x in ("Cerebral Exterior", "Lesion", "Ventricular Lining", "vessel"))]  # not a structure of the brain, or mostly empty
MAIN = {"hippocampus": ["Hippocampus"], "amygdala": ["Amygdala"], "lateral ventricles": ["Lateral Ventricle"], "temporal horns": ["Inf Lat Vent"], "entorhinal and parahippocampal": ["Ent entorhinal area", "PHG parahippocampal gyrus"],
        "caudate, putamen, pallidum": ["Caudate", "Putamen", "Pallidum"], "thalamus": ["Thalamus Proper"], "white matter of the lobes": [x for x in PAIRED if "White" in x and "Cereb" not in x], "cerebellum": ["Cerebellum Exterior", "Cerebellum White Matter"]}

GREY = [x for x in PAIRED if "White" not in x and "Vent" not in x]  # with the cortex and the vermis: total grey matter

two = lambda x: [f"Left {x}", f"Right {x}"]
if __name__ == "__main__":
    inside = {**SINGLE, **{y: [y] for x in PAIRED for y in two(x)}}
    cortex = {y: [y] for x in CORTEX for y in two(x)}
    used = [y for d in (inside, cortex) for v in d.values() for y in v]
    labels = sorted([*used, *OUTSIDE, *UNUSED])
    assert len(set(labels)) == len(labels) == 162, len(labels)
    main = {**{k: [y for x in v for y in two(x)] for k, v in MAIN.items()}, "third ventricle": ["3rd Ventricle"], "fourth ventricle": ["4th Ventricle"], "brain stem and pons": ["Brain Stem", "Pons"]}
    out = {"inside the brain": inside, "cortex": cortex, "main structures": main, "described only": {"total grey matter": [*cortex, *(y for x in GREY for y in two(x)), *(x for x in SINGLE if "Vermal" in x)], "white-matter lesions": two("Lesion")}, "not part of the head size": OUTSIDE, "not used": UNUSED, "labels": labels}
    Path(__file__).with_name("measures425.json").write_text(json.dumps(out, indent=1))
    print(len(inside), "inside the brain,", len(cortex), "cortex,", len(labels), "labels in all")
