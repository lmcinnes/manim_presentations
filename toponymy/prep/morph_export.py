"""Export the CloudTrail maps for the UMAP 0.6 and morph slides (arch_slides.py) and the morph video (morph_video.py).

All maps are Procrustes-aligned onto the fair-settings sentence map (fair_umap.py --slides), so they share one frame:
  old: the deck's UMAP 0.5 sentence map (data/cyber_toponymy.npz), same sessions and vectors.
  umap06: the UMAP 0.6 sentence map at the deck's original settings (fit_cloudtrail_06.py), for the UMAP slide.
  sentence, counts, wasserstein: the three representations with identical UMAP settings (n_neighbors 50,
    min_dist 0.1, repulsion 1); counts and Wasserstein initialised from the sentence map; broadest topics.

Run from prep/ after fair_umap.py --slides:  .venv/bin/python morph_export.py
Writes data/cloudtrail_umap06.npz and data/cloudtrail_morph.npz.
"""

from paths import FITS
import json

import numpy as np
from vectorizers.utils import procrustes_align

from naming_eval import DATA

FIT = FITS


def broadest(stem):
    fit = json.loads((FIT / f"{stem}_topics.json").read_text())
    arrays = np.load(FIT / f"{stem}_map.npz")
    return arrays["coords"].astype(float), arrays["labels"][-1], np.array([n or "(naming failed)" for n in fit["layers"][-1]["names"]])


def onto(reference, coords):
    return procrustes_align(reference, coords, scale_to="first")[1]


def main():
    sentence, s_labels, s_names = broadest("cloudtrail06_slide_sentence")
    counts, c_labels, c_names = broadest("cloudtrail06_slide_counts")
    wasserstein, w_labels, w_names = broadest("cloudtrail06_slide_wasserstein")
    umap06 = np.load(FIT / "cloudtrail06_sentence_map.npz")["coords"].astype(float)
    old = np.load(DATA / "cyber_toponymy.npz")["coords"].astype(float)
    reference = sentence - sentence.mean(axis=0)
    old, umap06, counts, wasserstein = (onto(reference, x) for x in (old, umap06, counts, wasserstein))
    # slides are wide: turn all the maps together so their long axis is horizontal
    _, _, axes = np.linalg.svd(np.vstack([old, umap06, reference, counts, wasserstein]), full_matrices=False)
    reference, old, umap06, counts, wasserstein = (x @ axes.T for x in (reference, old, umap06, counts, wasserstein))
    np.savez_compressed(
        DATA / "cloudtrail_umap06.npz",
        old=old, umap06=umap06, sentence=reference, counts=counts, wasserstein=wasserstein,
        sentence_labels=s_labels, sentence_names=s_names, counts_labels=c_labels, counts_names=c_names,
        wasserstein_labels=w_labels, wasserstein_names=w_names,
    )
    np.savez_compressed(
        DATA / "cloudtrail_morph.npz",
        start=reference, end=counts, start_labels=s_labels, start_names=s_names, end_labels=c_labels, end_names=c_names,
    )
    spread = (reference**2).sum(1).mean()
    for name, coords in (("UMAP 0.5 sentence map", old), ("UMAP 0.6 deck settings", umap06), ("counts map", counts), ("Wasserstein map", wasserstein)):
        print(f"{name}: mean squared distance from the fair sentence map, as a share of spread {((coords - reference) ** 2).sum(1).mean() / spread:.2f}")
    print(f"{len(reference):,} sessions; {len(s_names)} sentence, {len(c_names)} counts, {len(w_names)} Wasserstein names")


if __name__ == "__main__":
    main()
