"""Honeypot command lines for the deck: Toponymy topics, quality checks and a blind naming test.

Uses the sample and SentencePiece map saved by honeypot_fit.py (20,000
distinct CyberLab sessions; random names, addresses and numbers blanked; piece 1-3-grams, information
weight, Hellinger scaling, sparse UMAP with unique=True). Re-fits Toponymy on that map so every topic
has a name, then measures:
  - unclustered share by kind of session (big bots, small bots, one-offs)
  - the same with the randomness left in (raw text), to show why blanking matters
  - agreement with LogPrecis tactic fingerprints (neighbours and clusters)
  - a blind four-way naming test (stats_prompt_test / cmd_name machinery)

Run from prep/:  .venv/bin/python fit_honeypot.py     (COHERE_API_KEY from the environment)
Writes ../common_resources/data/honeypot_toponymy.npz, ../common_resources/data/honeypot_topics.json, ../common_resources/data/honeypot_metrics.json.
"""

from paths import FITS, CYBERLAB
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cmd_name import CHOICES, judge_map
from fit_20ng import LLM_MODEL, NAMING_INSTRUCTIONS, parent_map, tidy_name
from stats_prompt_test import Cache

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
OUT = HERE / "out"
MIN_CLUSTER_SIZE = 50
OBJECTS = (
    "SSH honeypot sessions (the shell commands one attacker typed after logging in, separated by ' ; '; "
    "<R>, <IP> and <N> stand for random names, IP addresses and numbers)"
)
CORPUS = "Cowrie SSH honeypots on about 50 university and company servers in the EU and US, May 2019 to February 2020"


def piece_vectors(texts, model_path):
    import sentencepiece as spm
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    from vectorizers.transformers import InformationWeightTransformer

    pieces = spm.SentencePieceProcessor(model_file=str(model_path))

    def ngrams(text):
        p = pieces.encode(text, out_type=str)
        return p + [" ".join(p[i : i + k]) for k in (2, 3) for i in range(len(p) - k + 1)]

    counts = CountVectorizer(analyzer=ngrams, min_df=5).fit_transform(texts)
    weighted = sp.csr_matrix(InformationWeightTransformer().fit_transform(counts), dtype=np.float32)
    return sp.csr_matrix(np.sqrt(normalize(weighted, norm="l1")))


def unclustered_by_kind(labels, kind):
    return {k: round(float((labels[kind == k] < 0).mean()), 3) for k in pd.unique(kind)}


def fit_topics(texts, vectors, coords, embedder):
    from toponymy import Toponymy, ToponymyClusterer
    from toponymy.cluster_layer import ClusterLayerSummaryText
    from toponymy.llm_wrappers import AsyncCohereNamer

    for attempt in range(3):
        model = Toponymy(
            llm_wrapper=AsyncCohereNamer(model=LLM_MODEL, max_concurrent_requests=16, llm_specific_instructions=NAMING_INSTRUCTIONS),
            text_embedding_model=embedder,
            clusterer=ToponymyClusterer(min_clusters=4, base_min_cluster_size=MIN_CLUSTER_SIZE),
            layer_class=ClusterLayerSummaryText,
            object_description=OBJECTS,
            corpus_description=CORPUS,
            exemplar_delimiters=["<SESSION>\n", "\n</SESSION>\n\n"],
        )
        # facility_location exemplars hit a Toponymy bug on repeated large clusters; see the bug write-up
        model.fit(texts, vectors, coords, exemplar_method="central")
        empty = [(l, c) for l, names in enumerate(model.topic_names_) for c, n in enumerate(names) if not tidy_name(n)]
        print(f"fit {attempt}: layers {[len(n) for n in model.topic_names_]}, empty names {empty}", flush=True)
        if not empty:
            return model
    raise RuntimeError(f"topics still unnamed after retries: {empty}")


async def main():
    import cohere
    import umap
    from pynndescent import NNDescent
    from sentence_transformers import SentenceTransformer
    from sklearn.metrics import adjusted_mutual_info_score, homogeneity_score

    started = time.time()
    sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    coords = np.load(FITS / "honeypot_map.npz")["coords"]
    kind = sample["kind"].astype(str).to_numpy()
    fingerprint = sample["fingerprint"].to_numpy()
    texts = sample["template"].str.slice(0, 1000).tolist()

    embedder = SentenceTransformer("all-mpnet-base-v2")
    vectors_path = HERE / "cache" / "cyberlab" / "honeypot_text_vectors.npy"
    if vectors_path.exists():
        text_vectors = np.load(vectors_path)
    else:
        text_vectors = embedder.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(vectors_path, text_vectors)
    print(f"text vectors ({time.time() - started:.0f}s)", flush=True)

    model = fit_topics(texts, text_vectors, coords, embedder)
    layers = model.cluster_layers_
    labels = np.stack([layer.cluster_labels for layer in layers]).astype(np.int16)
    print(f"topics ({time.time() - started:.0f}s)", flush=True)

    # quality checks
    blanked = piece_vectors(sample["template"].tolist(), CYBERLAB / "shell_pieces.model")
    raw = piece_vectors(sample["session"].tolist(), HERE / "cache" / "cyberlab" / "sp.model")
    from toponymy import ToponymyClusterer

    raw_coords = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", unique=True).fit_transform(raw)
    raw_labels = ToponymyClusterer(min_clusters=4, base_min_cluster_size=MIN_CLUSTER_SIZE).fit(raw_coords, raw_coords).cluster_layers_[0].cluster_labels
    ids = NNDescent(blanked, metric="cosine", n_neighbors=11).neighbor_graph[0][:, 1:]
    clustered = labels[0] >= 0
    top = len(layers) - 1
    purity = []
    for c in range(len(model.topic_names_[top])):
        members = sample.loc[labels[top] == c, "tactics"]
        share = members.value_counts(normalize=True)
        purity.append({"topic": tidy_name(model.topic_names_[top][c]), "sessions": int(len(members)), "tactic_set": share.index[0], "share": round(float(share.iloc[0]), 3)})
    metrics = {
        "sessions": len(sample),
        "kinds": sample["kind"].astype(str).value_counts().to_dict(),
        "unclustered_blanked": unclustered_by_kind(labels[0], kind),
        "unclustered_raw": unclustered_by_kind(raw_labels, kind),
        "fingerprint_agreement@10": round(float((fingerprint[ids] == fingerprint[:, None]).mean()), 3),
        "fingerprint_chance": round(float((sample["fingerprint"].value_counts(normalize=True) ** 2).sum()), 3),
        "fingerprint_homogeneity": round(float(homogeneity_score(fingerprint[clustered], labels[0][clustered])), 3),
        "fingerprint_ami": round(float(adjusted_mutual_info_score(fingerprint[clustered], labels[0][clustered])), 3),
        "top_layer_tactic_purity": purity,
        "layer_sizes": [len(n) for n in model.topic_names_],
    }
    print(json.dumps({k: v for k, v in metrics.items() if k != "top_layer_tactic_purity"}), flush=True)

    # blind naming test, same machinery as cmd_name.py
    topics = {
        "layers": [
            {
                "names": [tidy_name(n) for n in model.topic_names_[i]],
                "summaries": model.topic_summaries_[i],
                "exemplars": [[int(j) for j in ex] for ex in layer.exemplar_indices],
            }
            for i, layer in enumerate(layers)
        ]
    }
    judged = sample.assign(session=sample["template"])
    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    cache = Cache(OUT / "honeypot_judgements.jsonl")
    plan = await judge_map("honeypot", topics, labels, judged, text_vectors, client, asyncio.Semaphore(16), cache)
    frame = pd.DataFrame(plan)
    frame["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    per_topic = frame.groupby(["mode", "layer", "topic"])["correct"].mean().reset_index()
    metrics["naming_test"] = {
        "chance": 1 / CHOICES,
        "by_layer": per_topic.groupby(["mode", "layer"])["correct"].agg(["mean", "count"]).round(3).reset_index().to_dict("records"),
        "overall": per_topic.groupby("mode")["correct"].mean().round(3).to_dict(),
    }
    print(json.dumps(metrics["naming_test"]), flush=True)

    # export for the slides
    parents = parent_map(model.cluster_tree_)
    nodes = []
    for l, layer in enumerate(layers):
        for c, raw_name in enumerate(model.topic_names_[l]):
            members = labels[l] == c
            nodes.append(
                {
                    "layer": l,
                    "cluster": c,
                    "name": tidy_name(raw_name),
                    "summary": model.topic_summaries_[l][c],
                    "size": int(members.sum()),
                    "exemplar_indices": [int(i) for i in layer.exemplar_indices[c]],
                    "parent": list(parents[(l, c)]) if (l, c) in parents else None,
                    "tactics": sample.loc[members, "tactics"].value_counts(normalize=True).head(3).round(3).to_dict(),
                    "kinds": sample.loc[members, "kind"].astype(str).value_counts(normalize=True).round(3).to_dict(),
                }
            )
    meta = {
        "n_docs": len(sample),
        "n_layers": len(layers),
        "layer_sizes": metrics["layer_sizes"],
        "objects": "SSH honeypot sessions, random names, addresses and numbers blanked",
        "corpus": "CyberLab honeynet (Sedlar et al. 2020, CC BY 4.0), as packaged by LogPrecis",
        "llm": LLM_MODEL,
        "date": time.strftime("%Y-%m-%d"),
    }
    (DATA / "honeypot_topics.json").write_text(json.dumps({"meta": meta, "nodes": nodes}, indent=1))
    np.savez_compressed(
        DATA / "honeypot_toponymy.npz",
        coords=coords.astype(np.float32),
        labels=labels,
        excerpt=sample["template"].str.slice(0, 400).to_numpy().astype(str),
        raw=sample["session"].str.slice(0, 400).to_numpy().astype(str),
        kind=kind.astype(str),
        copies=sample["copies"].to_numpy(),
        tactics=sample["tactics"].to_numpy().astype(str),
    )
    (DATA / "honeypot_metrics.json").write_text(json.dumps(metrics, indent=1, default=str))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
