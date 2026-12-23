"""Wasserstein session vectors for CloudTrail: sessions as distributions over their facts, with a learned fact embedding
as the ground metric, so sessions that share no facts still get a graded distance.

  fact embedding   TokenCooccurrenceVectorizer over each session's facts in log order (per event: call, error, who,
                   tool, os), directional windows of WINDOW tokens, reduced to DIM dimensions
  session vectors  WassersteinVectorizer (linear optimal transport) over the information-weighted fact counts
  maps             UMAP 0.6 (recursive init, Adam, repulsion 16), n_neighbors 15 and 50, on distinct sessions

Scored with the same structure checks as counts_variants.py, against the sentence map and the Hellinger counts map
(nn50), plus how well each representation's distances on random pairs agree with the sentence vectors.
Also lists each of a few calls' nearest calls in the fact embedding, as a sanity check.

Run from prep/:  .venv/bin/python wasserstein_counts.py
Writes cache/wasserstein_counts.npz (session vectors, maps) and out/wasserstein_counts.json.
"""

import json

import numpy as np
import scipy.sparse as sp
import umap
from scipy.stats import spearmanr
from sklearn.preprocessing import normalize
from umap.utils import csr_unique
from vectorizers import NgramVectorizer, TokenCooccurrenceVectorizer, WassersteinVectorizer
from vectorizers.transformers import InformationWeightTransformer

from counts_init_test import CACHE, OUT, fact_documents
from counts_variants import MODERN, group_distances, islands, kept, neighbours
from naming_eval import OUT as RESULTS

WINDOW, DIM = 10, 64
PROBES = ("call s3:ListBuckets", "call ec2:DescribeSnapshots", "call iam:GetPolicy", "call ec2:RunInstances")


def fact_embedding(documents):
    tcv = TokenCooccurrenceVectorizer(window_radii=WINDOW, min_document_occurrences=2, n_threads=8).fit(documents)
    vectors = normalize(tcv.reduce_dimension(dimension=DIM))
    return vectors, tcv.token_label_dictionary_


def random_pair_agreement(a, b, rng, metric_a, metric_b, pairs=20000):
    """Spearman correlation of distances on random session pairs, in two representations."""
    i, j = rng.integers(0, a.shape[0], (2, pairs))
    keep = i != j
    i, j = i[keep], j[keep]

    def dist(x, metric):
        if metric == "cosine":
            return 1 - np.asarray(x[i].multiply(x[j]).sum(1)).ravel() if sp.issparse(x) else 1 - (x[i] * x[j]).sum(1)
        diff = x[i] - x[j]
        return np.sqrt(np.asarray(diff.multiply(diff).sum(1)).ravel()) if sp.issparse(x) else np.linalg.norm(diff, axis=1)

    return float(spearmanr(dist(a, metric_a), dist(b, metric_b)).statistic)


def main():
    rng = np.random.default_rng(0)
    documents = fact_documents()
    vectorizer = NgramVectorizer(min_document_occurrences=2)
    counts = vectorizer.fit_transform(documents)
    columns = [vectorizer.column_index_dictionary_[i] for i in range(counts.shape[1])]
    weights = sp.csr_matrix(InformationWeightTransformer().fit_transform(counts))

    vectors, rows = fact_embedding(documents)
    have = np.array([c in rows for c in columns])
    print(f"{counts.shape[1]:,} fact columns, {have.sum():,} embedded", flush=True)
    for probe in PROBES:
        if probe in rows:
            sims = vectors @ vectors[rows[probe]]
            names = {v: k for k, v in rows.items()}
            print(f"  {probe}: " + ", ".join(names[k] for k in np.argsort(-sims)[1:6]), flush=True)

    weights = weights[:, np.flatnonzero(have)]
    aligned = vectors[[rows[c] for c, h in zip(columns, have) if h]]
    lot = WassersteinVectorizer(n_components=128).fit_transform(weights, vectors=aligned)
    lot = np.asarray(lot)
    print(f"LOT vectors {lot.shape}", flush=True)

    hellinger = normalize(weights, norm="l1").sqrt().tocsr()
    sentence = np.load(OUT / "cloudtrail_vectors.npy")
    index, inverse, _ = csr_unique(sp.csr_matrix(counts))
    distinct = lot[index]
    sentence_nbrs = neighbours(sentence, 300)
    report = {
        "distances agree with sentence vectors (random pairs)": {
            "Hellinger counts": round(random_pair_agreement(hellinger, sentence, rng, "euclidean", "cosine"), 3),
            "Wasserstein (LOT)": round(random_pair_agreement(lot, sentence, rng, "euclidean", "cosine"), 3),
        }
    }
    high = neighbours(distinct, 300)
    maps = {"lot": lot}
    for nn in (15, 50):
        low = umap.UMAP(n_neighbors=nn, metric="euclidean", **MODERN).fit_transform(distinct)
        coords = low[inverse]
        n_islands, top5 = islands(coords)
        report[f"wasserstein nn{nn}"] = {
            "kept@15": round(kept(high, low, 15), 3),
            "kept@100": round(kept(high, low, 100), 3),
            "kept@300": round(kept(high, low, 300), 3),
            "group distances": round(group_distances(distinct, low), 3),
            "islands": n_islands,
            "top-5 island share": round(top5, 3),
            "sentence@100": round(kept(sentence_nbrs, coords, 100), 3),
        }
        maps[f"wasserstein_nn{nn}"] = coords
        print(f"wasserstein nn{nn}", report[f"wasserstein nn{nn}"], flush=True)
    print(json.dumps(report["distances agree with sentence vectors (random pairs)"]))
    np.savez_compressed(CACHE / "wasserstein_counts.npz", **maps)
    (RESULTS / "wasserstein_counts.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
