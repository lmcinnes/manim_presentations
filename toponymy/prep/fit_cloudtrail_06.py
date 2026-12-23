"""CloudTrail maps with UMAP 0.6's modern pipeline (recursive init, Adam), each clustered and named with command-a.

Sentence map: the saved sentence vectors (not re-embedded), part 1's n_neighbors/min_dist, repulsion 16
(chosen from the sweep in cache/umap06_sweep.npz, which this reuses).
Counts map: the information-weighted Hellinger counts, initialised from the new sentence map, repulsion 16.

Run from prep/ after fit_counts_init.py:  .venv/bin/python fit_cloudtrail_06.py [--runs N | --wasserstein | --wasserstein-runs N | --wasserstein-morph]
Writes out/fits/cloudtrail06_sentence_* and cloudtrail06_counts_*. With --runs N, also N fresh, unseeded
pairs (a new sentence map each time, the counts map initialised from it) as cloudtrail06_{sentence,counts}_r{1..N}.
Wasserstein options (after wasserstein_counts.py): the evaluated map; N fresh recursive-init runs
(cloudtrail06_wasserstein_r{1..N}); and one initialised from the sentence map for the morph slides
(cloudtrail06_wasserstein_morph).
"""

import sys

import numpy as np
import umap
from umap.utils import csr_unique

from counts_init_test import CACHE, OUT, counts_matrix
from fit_counts_init import name_and_save

SENTENCE_KEY = "nn50_md0.25_rep16"  # n_neighbors=50, min_dist=0.25, metric="cosine", repulsion_strength=16


def sentence_map():
    vectors = np.load(OUT / "cloudtrail_vectors.npy")
    reducer = umap.UMAP(
        n_neighbors=50, min_dist=0.25, metric="cosine", compatibility_layout=False, init="recursive", optimizer="adam", repulsion_strength=16
    )
    return reducer.fit_transform(vectors)


def counts_map(sentence):
    hellinger = counts_matrix()
    index, inverse, _ = csr_unique(hellinger)
    init = np.zeros((len(index), 2), dtype=np.float32)
    np.add.at(init, inverse, sentence.astype(np.float32))
    init /= np.bincount(inverse, minlength=len(index))[:, None]
    reducer = umap.UMAP(
        n_neighbors=15, metric="euclidean", compatibility_layout=False, init=init, optimizer="adam", repulsion_strength=16
    )
    return reducer.fit_transform(hellinger[index])[inverse]


def name_pair(sentence, suffix=""):
    counts = counts_map(sentence)
    name_and_save(sentence, f"cloudtrail06_sentence{suffix}", "sentence embeddings (all-mpnet-base-v2); UMAP 0.6, repulsion 16")
    name_and_save(
        counts,
        f"cloudtrail06_counts{suffix}",
        "counts of their calls, errors, identities, client tool and OS; UMAP 0.6 initialised from the 0.6 sentence map",
    )


def wasserstein_map(init="recursive"):
    lot = np.load(CACHE / "wasserstein_counts.npz")["lot"]  # from wasserstein_counts.py
    distinct, inverse = np.unique(lot, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    if not isinstance(init, str):
        start = np.zeros((len(distinct), 2), dtype=np.float32)
        np.add.at(start, inverse, init.astype(np.float32))
        init = start / np.bincount(inverse, minlength=len(distinct))[:, None]
    reducer = umap.UMAP(
        n_neighbors=50, metric="euclidean", compatibility_layout=False, init=init, optimizer="adam", repulsion_strength=16
    )
    return reducer.fit_transform(distinct)[inverse]


WASSERSTEIN = "Wasserstein (LOT) over fact counts with a co-occurrence fact embedding; UMAP 0.6, n_neighbors 50"


def main(args):
    if "--wasserstein" in args:
        coords = np.load(CACHE / "wasserstein_counts.npz")["wasserstein_nn50"]
        name_and_save(coords, "cloudtrail06_wasserstein", WASSERSTEIN)
    elif "--wasserstein-runs" in args:
        for run in range(1, int(args[args.index("--wasserstein-runs") + 1]) + 1):
            name_and_save(wasserstein_map(), f"cloudtrail06_wasserstein_r{run}", WASSERSTEIN)
    elif "--wasserstein-morph" in args:
        sentence = np.load(CACHE / "umap06_sweep.npz")[SENTENCE_KEY]
        name_and_save(wasserstein_map(sentence), "cloudtrail06_wasserstein_morph", WASSERSTEIN + "; initialised from the 0.6 sentence map")
    elif "--runs" in args:
        for run in range(1, int(args[args.index("--runs") + 1]) + 1):
            name_pair(sentence_map(), f"_r{run}")
    else:
        name_pair(np.load(CACHE / "umap06_sweep.npz")[SENTENCE_KEY])


if __name__ == "__main__":
    main(sys.argv[1:])
