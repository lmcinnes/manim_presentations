"""A fair comparison of the three CloudTrail representations: identical UMAP settings for all, then Toponymy naming.

Representations (the input metric is part of each):
  sentence      all-mpnet-base-v2 sentence vectors, cosine
  counts        information-weighted fact counts, Hellinger (Euclidean on square roots)
  wasserstein   LOT vectors over the same weighted counts with the co-occurrence fact embedding (wasserstein_counts.py)

Every map: UMAP 0.6, n_neighbors=50, min_dist=0.1, compatibility_layout=False, recursive init, Adam, on distinct
rows (duplicates share a position), repulsion_strength 1 and 16, three unseeded runs each. Named with command-a as
cloudtrail06_fair_{representation}_rep{R}_r{run} (fit_counts_init.name_and_save).

Run from prep/ after wasserstein_counts.py:  .venv/bin/python fair_umap.py [--slides]
With --slides: one map per representation for the deck's morphs, repulsion 1, the counts and Wasserstein maps
initialised from the sentence map so the morphs show grouping rather than layout (cloudtrail06_slide_*).
"""

import sys

import numpy as np
import umap
from umap.utils import csr_unique

from counts_init_test import CACHE, OUT, counts_matrix
from fit_counts_init import name_and_save

SETTINGS = dict(n_neighbors=50, min_dist=0.1, compatibility_layout=False, init="recursive", optimizer="adam")
REPULSIONS, RUNS = (1, 16), 3


def representations():
    sentence = np.load(OUT / "cloudtrail_vectors.npy")
    _, s_index, s_inverse = np.unique(sentence, axis=0, return_index=True, return_inverse=True)
    counts = counts_matrix()
    c_index, c_inverse, _ = csr_unique(counts)
    lot = np.load(CACHE / "wasserstein_counts.npz")["lot"]
    _, w_index, w_inverse = np.unique(lot, axis=0, return_index=True, return_inverse=True)
    return {
        "sentence": (sentence[s_index], s_inverse.ravel(), "cosine"),
        "counts": (counts[c_index], c_inverse, "euclidean"),
        "wasserstein": (lot[w_index], w_inverse.ravel(), "euclidean"),
    }


def slide_maps():
    reps = representations()
    sentence = None
    for name in ("sentence", "counts", "wasserstein"):
        x, inverse, metric = reps[name]
        init = "recursive"
        if sentence is not None:
            init = np.zeros((x.shape[0], 2), dtype=np.float32)
            np.add.at(init, inverse, sentence.astype(np.float32))
            init /= np.bincount(inverse, minlength=x.shape[0])[:, None]
        coords = umap.UMAP(metric=metric, repulsion_strength=1, **{**SETTINGS, "init": init}).fit_transform(x)[inverse]
        sentence = coords if sentence is None else sentence
        name_and_save(coords, f"cloudtrail06_slide_{name}", f"{name}; UMAP 0.6 n_neighbors 50, min_dist 0.1, repulsion 1")


def main(args):
    if "--slides" in args:
        return slide_maps()
    for name, (x, inverse, metric) in representations().items():
        print(f"{name}: {x.shape[0]:,} distinct rows, metric {metric}", flush=True)
        for rep in REPULSIONS:
            for run in range(1, RUNS + 1):
                coords = umap.UMAP(metric=metric, repulsion_strength=rep, **SETTINGS).fit_transform(x)[inverse]
                name_and_save(coords, f"cloudtrail06_fair_{name}_rep{rep}_r{run}",
                              f"{name}; UMAP 0.6 n_neighbors 50, min_dist 0.1, recursive init, repulsion {rep}")


if __name__ == "__main__":
    main(sys.argv[1:])
