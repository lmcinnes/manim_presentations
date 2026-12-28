"""Does initialising the counts map from the sentence map make the two CloudTrail maps line up better?

Rebuilds the counts matrix (the session x fact counts used by the counts and Wasserstein maps), then fits UMAP twice:
default init, and init from the sentence-embedding map (each distinct count vector starts at the mean
position of its sessions). Each map is Procrustes-aligned to the sentence map and compared with it.

Run from prep/:  .venv/bin/python counts_init_test.py
Writes cache/counts_init_test.npz (coords for both inits).
"""

from paths import FITS
import numpy as np
import pandas as pd
import scipy.sparse as sp
import umap
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from umap.utils import csr_unique
from vectorizers import NgramVectorizer
from vectorizers.transformers import InformationWeightTransformer
from vectorizers.utils import procrustes_align

from naming_eval import DATA

OUT = FITS
CACHE = DATA.parent / "prep" / "cache"


ERROR_FAMILIES = (
    ("denied", "Unauthorized|AccessDenied|Denied|Forbidden"),
    ("throttled", "RequestLimitExceeded|Throttl"),
    ("not found", "NotFound|NoSuch"),
    ("limit", "LimitExceeded|InsufficientInstanceCapacity"),
    ("invalid", "Invalid|Unsupported|Illegal|Malformed|Validation"),
    ("dry run", "DryRun"),
)


def error_family(errors):
    family = pd.Series("other", index=errors.index)
    for name, pattern in reversed(ERROR_FAMILIES):  # earlier families win
        family[errors.str.contains(pattern)] = name
    return family.where(errors != "")


def fact_documents(coarse=False):
    """Each session's facts, event by event in log order (call, error, who, tool, os per event).

    With coarse=True, also the service, action verb, service and verb, and error family, so related sessions share columns."""
    sessions = pd.read_parquet(OUT / "cloudtrail_sessions.parquet")
    events = pd.read_parquet(OUT / "cloudtrail_events.parquet")
    facts = [
        "call " + events["service"] + ":" + events["action"],
        ("error " + events["error"]).where(events["error"] != ""),
        "who " + events["who"],
        "tool " + events["tool"],
        ("os " + events["os"]).where(events["os"] != ""),
    ]
    if coarse:
        verb = events["action"].str.extract(r"^([A-Z][a-z]+)")[0].fillna(events["action"])
        facts += [
            "service " + events["service"],
            "verb " + verb,
            "service verb " + events["service"] + ":" + verb,
            "error family " + error_family(events["error"]),
        ]
    per_session = pd.concat(facts, axis=1, ignore_index=True).groupby(events["session"].to_numpy())
    assert (np.array(list(per_session.groups)) == sessions["session"].to_numpy()).all()
    return [list(f.stack(future_stack=True).dropna()) for _, f in per_session]


def counts_matrix(coarse=False):
    X = NgramVectorizer(min_document_occurrences=2).fit_transform(fact_documents(coarse))
    weighted = InformationWeightTransformer().fit_transform(X)
    return normalize(sp.csr_matrix(weighted), norm="l1").sqrt().tocsr()


def knn_overlap(a, b, k=15):
    """Mean share of each point's k nearest neighbours in map a that are also among its k nearest in map b."""
    ia = NearestNeighbors(n_neighbors=k + 1).fit(a).kneighbors(a, return_distance=False)[:, 1:]
    ib = NearestNeighbors(n_neighbors=k + 1).fit(b).kneighbors(b, return_distance=False)[:, 1:]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ia, ib)]))


def compare(name, sentence, counts):
    start, end = procrustes_align(sentence.astype(float), counts.astype(float), scale_to="both")
    disparity = ((start - end) ** 2).sum(1).mean() / (start**2).sum(1).mean()
    moved = np.sqrt(((start - end) ** 2).sum(1))
    spread = np.sqrt((start**2).sum(1).mean())
    print(
        f"{name:28s} disparity {disparity:.2f}   median move {np.median(moved) / spread:.2f} x spread"
        f"   kNN overlap with sentence map {knn_overlap(sentence, counts):.2f}"
    )


def main():
    sentence = np.load(OUT / "cloudtrail_map.npz")["coords"].astype(np.float32)
    old_counts = np.load(OUT / "cloudtrail_counts_map.npz")["coords"]
    hellinger = counts_matrix()

    index, inverse, _ = csr_unique(hellinger)
    distinct = hellinger[index]
    init = np.zeros((len(index), 2), dtype=np.float32)
    np.add.at(init, inverse, sentence)
    init /= np.bincount(inverse, minlength=len(index))[:, None]
    print(f"{hellinger.shape[0]:,} sessions, {len(index):,} distinct count vectors")

    default = umap.UMAP(n_neighbors=15, metric="euclidean").fit_transform(distinct)[inverse]
    initialised = umap.UMAP(n_neighbors=15, metric="euclidean", init=init).fit_transform(distinct)[inverse]
    np.savez_compressed(CACHE / "counts_init_test.npz", default=default, initialised=initialised)

    compare("old counts map (UMAP 0.5)", sentence, old_counts)
    compare("UMAP 0.6, default init", sentence, default)
    compare("UMAP 0.6, sentence-map init", sentence, initialised)
    print("kNN overlap between the two 0.6 counts maps:", round(knn_overlap(default, initialised), 2))


if __name__ == "__main__":
    main()
