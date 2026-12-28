"""Cluster and name the counts map initialised from the sentence map (cache/counts_init_test.npz).

Same Toponymy settings as cloudtrail_fit.py (command-a, 60 base clusters,
names from the session sentences); only the map differs. Writes out/fits/
cloudtrail_counts_init_topics.json and cloudtrail_counts_init_map.npz for morph_export.py.

Run from prep/ after counts_init_test.py:  .venv/bin/python fit_counts_init.py
"""

import json

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from toponymy import Toponymy, ToponymyClusterer
from toponymy.cluster_layer import ClusterLayerSummaryText
from toponymy.llm_wrappers import AsyncCohereNamer, FailFastLLMError

from counts_init_test import CACHE, OUT

EMBEDDING_MODEL = "all-mpnet-base-v2"
LLM_MODEL = "command-a-03-2025"


def name_and_save(coords, stem, clustered_on):
    """Cluster and name a map of the CloudTrail sessions; writes outputs/{stem}_topics.json and {stem}_map.npz."""
    sessions = pd.read_parquet(OUT / "cloudtrail_sessions.parquet")
    vectors = np.load(OUT / "cloudtrail_vectors.npy")

    llm = AsyncCohereNamer(
        model=LLM_MODEL,
        max_concurrent_requests=16,
        llm_specific_instructions=(
            "Write every topic name as plain English words separated by single spaces: no underscores, "
            "no camelCase and no words run together. Keep names to at most six words and never leave a name empty."
        ),
    )
    topic_model = Toponymy(
        llm_wrapper=llm,
        text_embedding_model=SentenceTransformer(EMBEDDING_MODEL),
        clusterer=ToponymyClusterer(min_clusters=4, base_n_clusters=60),
        layer_class=ClusterLayerSummaryText,
        object_description="AWS CloudTrail activity sessions (API calls from one source address and user agent)",
        corpus_description="anonymized AWS CloudTrail logs from the flaws.cloud cloud security training site, mostly attacker activity",
        exemplar_delimiters=["<SESSION>\n", "\n</SESSION>\n\n"],
    )
    for attempt in range(3):
        try:
            topic_model.fit(sessions["text"].tolist(), vectors, coords, exemplar_method="facility_location")
            break
        except FailFastLLMError as error:
            print(f"attempt {attempt + 1} failed: {str(error)[:120]}")
    else:
        raise RuntimeError("naming failed three times")

    labels = np.stack([layer.cluster_labels for layer in topic_model.cluster_layers_])
    result = {
        "embedding_model": EMBEDDING_MODEL,
        "llm": LLM_MODEL,
        "n_sessions": len(sessions),
        "clustered_on": clustered_on,
        "layers": [
            {
                "names": topic_model.topic_names_[i],
                "summaries": topic_model.topic_summaries_[i],
                "sizes": [int((labels[i] == c).sum()) for c in range(len(topic_model.topic_names_[i]))],
                "exemplars": [[int(x) for x in ex] for ex in topic_model.cluster_layers_[i].exemplar_indices],
            }
            for i in range(len(labels))
        ],
    }
    (OUT / f"{stem}_topics.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(OUT / f"{stem}_map.npz", coords=coords, labels=labels)
    for i, layer in enumerate(result["layers"]):
        print(f"{stem} layer {i}: {len(layer['names'])} topics, {sum(not n for n in layer['names'])} empty names, "
              f"{sum(not s for s in layer['summaries'])} empty summaries")


def main():
    name_and_save(
        np.load(CACHE / "counts_init_test.npz")["initialised"],
        "cloudtrail_counts_init",
        "counts of their calls, errors, identities, client tool and OS; UMAP initialised from the sentence map",
    )


if __name__ == "__main__":
    main()
