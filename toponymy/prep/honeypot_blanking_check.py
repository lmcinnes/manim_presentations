"""Honeypot: does blanking random names, addresses and numbers help? Raw text vs blanked text.

Same 20,000 sessions and pipeline (SentencePiece piece 1-3-grams, information weight, Hellinger,
UMAP unique=True, ToponymyClusterer). Measured against LogPrecis tactic fingerprints, which neither
pipeline sees. The blanked side uses the deck's map and clusters.

Run from prep/:  .venv/bin/python honeypot_blanking_check.py
Adds a "blanking" entry to ../common_resources/data/honeypot_metrics.json.
"""

from paths import FITS, CYBERLAB
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fit_honeypot import MIN_CLUSTER_SIZE, piece_vectors

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"


def checks(vectors, labels, fingerprint):
    from pynndescent import NNDescent
    from sklearn.metrics import adjusted_mutual_info_score, homogeneity_score

    ids = NNDescent(vectors, metric="cosine", n_neighbors=11).neighbor_graph[0][:, 1:]
    clustered = labels >= 0
    return {
        "fingerprint_agreement@10": round(float((fingerprint[ids] == fingerprint[:, None]).mean()), 3),
        "clusters": int(labels.max() + 1),
        "unclustered": round(float(1 - clustered.mean()), 3),
        "fingerprint_homogeneity": round(float(homogeneity_score(fingerprint[clustered], labels[clustered])), 3),
        "fingerprint_ami": round(float(adjusted_mutual_info_score(fingerprint[clustered], labels[clustered])), 3),
    }


def main():
    import umap
    from toponymy import ToponymyClusterer

    sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    fingerprint = sample["fingerprint"].to_numpy()
    deck_labels = np.load(DATA / "honeypot_toponymy.npz")["labels"][0]

    blanked = piece_vectors(sample["template"].tolist(), CYBERLAB / "shell_pieces.model")
    raw = piece_vectors(sample["session"].tolist(), HERE / "cache" / "cyberlab" / "sp.model")
    raw_coords = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", unique=True).fit_transform(raw)
    raw_labels = ToponymyClusterer(min_clusters=4, base_min_cluster_size=MIN_CLUSTER_SIZE).fit(raw_coords, raw_coords).cluster_layers_[0].cluster_labels

    result = {
        "raw": checks(raw, raw_labels, fingerprint),
        "blanked": checks(blanked, deck_labels, fingerprint),
        "chance": round(float((sample["fingerprint"].value_counts(normalize=True) ** 2).sum()), 3),
    }
    print(json.dumps(result, indent=1))
    path = DATA / "honeypot_metrics.json"
    metrics = json.loads(path.read_text())
    metrics["blanking"] = result
    path.write_text(json.dumps(metrics, indent=1))


if __name__ == "__main__":
    main()
