"""Does the counts map keep more broad structure with n_neighbors=50 and/or coarser facts? Local checks, no API calls.

Variants (all UMAP 0.6: compatibility_layout=False, recursive init, Adam, repulsion 16; recursive init rather than the
sentence map, so no variant borrows the sentence map's broad structure):
  sentence            the 0.6 sentence map (reference)
  counts nn15         the current counts facts
  counts nn50         the same, n_neighbors=50
  coarse nn15/nn50    plus service, action verb, service+verb and error family (counts_matrix(coarse=True))

Per map:
  kept@15/100/300   share of each point's k nearest neighbours in its own high-dimensional space kept in the map
                    (counts variants on their distinct rows; duplicates share a position)
  group distances   Spearman correlation between distances of 50 k-means centroids in the high-dimensional space and
                    in the map: are groups that are far apart there far apart here?
  islands           separate pieces of the map at a fixed small scale (2% of its width), with 10+ sessions;
                    and the share of sessions in the five largest
  sentence@100      share of each session's 100 nearest neighbours in the sentence vectors kept in the map

Run from prep/:  .venv/bin/python counts_variants.py
Writes cache/counts_variants.npz (coords per variant) and out/counts_variants.json.
"""

import json

import numpy as np
import umap
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors, radius_neighbors_graph
from umap.utils import csr_unique

from counts_init_test import CACHE, OUT, counts_matrix
from naming_eval import OUT as RESULTS

MODERN = dict(compatibility_layout=False, init="recursive", optimizer="adam", repulsion_strength=16)


def neighbours(x, k, metric="euclidean"):
    return NearestNeighbors(n_neighbors=k + 1, metric=metric).fit(x).kneighbors(x, return_distance=False)[:, 1:]


def kept(high, low, k):
    hk, lk = high[:, :k], neighbours(low, k)
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(hk, lk)]))


def group_distances(x, low, seed=0):
    dense = x.toarray() if hasattr(x, "toarray") else x
    labels = KMeans(50, n_init=3, random_state=seed).fit_predict(dense)
    hi = np.array([dense[labels == c].mean(0) for c in range(50)])
    lo = np.array([low[labels == c].mean(0) for c in range(50)])
    iu = np.triu_indices(50, 1)
    dh = np.linalg.norm(hi[:, None] - hi[None], axis=-1)[iu]
    dl = np.linalg.norm(lo[:, None] - lo[None], axis=-1)[iu]
    return float(spearmanr(dh, dl).statistic)


def islands(coords):
    lo, hi = np.percentile(coords, [5, 95], axis=0)
    graph = radius_neighbors_graph(coords, 0.02 * np.linalg.norm(hi - lo))
    _, label = connected_components(graph, directed=False)
    sizes = np.sort(np.bincount(label))[::-1]
    return int((sizes >= 10).sum()), float(sizes[:5].sum() / len(coords))


def main():
    vectors = np.load(OUT / "cloudtrail_vectors.npy")
    sentence_nbrs = neighbours(vectors, 300)
    maps, report = {}, {}

    sentence = umap.UMAP(n_neighbors=50, min_dist=0.25, metric="cosine", **MODERN).fit_transform(vectors)
    variants = {"sentence": (vectors, sentence, sentence_nbrs, np.arange(len(vectors)))}
    for coarse in (False, True):
        x = counts_matrix(coarse=coarse)
        index, inverse, _ = csr_unique(x)
        distinct = x[index]
        high = neighbours(distinct, 300)
        for nn in (15, 50):
            low = umap.UMAP(n_neighbors=nn, metric="euclidean", **MODERN).fit_transform(distinct)
            name = f"{'coarse' if coarse else 'counts'} nn{nn}"
            variants[name] = (distinct, low[inverse], high, index)
            print(f"{name}: {x.shape[1]:,} columns, {len(index):,} distinct rows", flush=True)

    for name, (x, coords, high, index) in variants.items():
        low = coords[index]  # one point per distinct row
        n_islands, top5 = islands(coords)
        report[name] = {
            "kept@15": round(kept(high, low, 15), 3),
            "kept@100": round(kept(high, low, 100), 3),
            "kept@300": round(kept(high, low, 300), 3),
            "group distances": round(group_distances(x, low), 3),
            "islands": n_islands,
            "top-5 island share": round(top5, 3),
            "sentence@100": round(kept(sentence_nbrs, coords, 100), 3),
        }
        maps[name.replace(" ", "_")] = coords
        print(name, report[name], flush=True)
    np.savez_compressed(CACHE / "counts_variants.npz", **maps)
    (RESULTS / "counts_variants.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
