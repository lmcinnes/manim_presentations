"""UMAP 0.6 modern pipeline (recursive init, Adam) on the CloudTrail maps, against the old 0.5 maps.

Sentence map: the saved sentence vectors (no re-embedding), same n_neighbors/min_dist/metric as part 1.
Counts map: the counts matrix from counts_init_test.py, initialised from the new sentence map.

Run from prep/:  .venv/bin/python umap06_test.py
Writes cache/umap06_test.npz (sentence, counts).
"""

import numpy as np
import umap
from sklearn.neighbors import NearestNeighbors
from umap.utils import csr_unique

from counts_init_test import CACHE, OUT, compare, counts_matrix


def neighbours(x, k=15):
    return NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]


def preservation(high, low):
    """Mean share of each session's 15 nearest neighbours in the original vectors kept in the 2D map."""
    return float(np.mean([len(set(a) & set(b)) / high.shape[1] for a, b in zip(high, neighbours(low))]))


def dispersion(coords):
    """Full extent over the extent of the central 94% (larger = more far-flung islands), and the share of
    sessions further from the median than twice the median distance."""
    full = np.ptp(coords, axis=0).prod()
    core = np.subtract(*np.percentile(coords, [97, 3], axis=0)).prod()
    r = np.linalg.norm(coords - np.median(coords, axis=0), axis=1)
    return full / core, float((r > 2 * np.median(r)).mean())


def main():
    vectors = np.load(OUT / "cloudtrail_vectors.npy")
    high = neighbours(vectors)  # vectors are unit length, so Euclidean order matches cosine
    old_sentence = np.load(OUT / "cloudtrail_map.npz")["coords"]
    new_sentence = umap.UMAP(n_neighbors=50, min_dist=0.25, metric="cosine", compatibility_layout=False).fit_transform(vectors)

    hellinger = counts_matrix()
    index, inverse, _ = csr_unique(hellinger)
    init = np.zeros((len(index), 2), dtype=np.float32)
    np.add.at(init, inverse, new_sentence.astype(np.float32))
    init /= np.bincount(inverse, minlength=len(index))[:, None]
    new_counts = umap.UMAP(n_neighbors=15, metric="euclidean", init=init, compatibility_layout=False).fit_transform(hellinger[index])[inverse]
    np.savez_compressed(CACHE / "umap06_test.npz", sentence=new_sentence, counts=new_counts)

    for name, coords in (("old sentence map (0.5)", old_sentence), ("new sentence map (0.6)", new_sentence)):
        ratio, far = dispersion(coords)
        print(f"{name:24s} neighbour preservation {preservation(high, coords):.2f}   extent ratio {ratio:.1f}   far sessions {far:.1%}")
    old_counts = np.load(OUT / "cloudtrail_counts_init_map.npz")["coords"]
    compare("old pair (0.5 sentence, legacy counts)", old_sentence, old_counts)
    compare("new pair (both 0.6 modern)", new_sentence, new_counts)


if __name__ == "__main__":
    main()
