"""Fit Toponymy on the UN General Debate chunks (on the chosen UMAP 0.6 map) and export the files the slides load.

Run from prep/:  .venv/bin/python fit_un.py [--umap cache/un/umap_15_0.0.npy --namer timc/claude-sonnet-5]
Writes data/un_topics.json and data/un_toponymy.npz. Names come from the TIMC gateway (URL and key from the
environment, see gateway.py; never printed). Topic names and summaries reuse the cyber pipeline's namer setup so the summaries parse.
"""

import argparse
import asyncio
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fit_20ng import clean_excerpt, name_problems, parent_map, tidy_name
from fit_cyber import PacedSemaphore, summary_templates, timc_namer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARQUET = HERE / "cache" / "un" / "ungdc-all-chunked.parquet"
EMBEDDING_MODEL = "all-mpnet-base-v2"
UN_CONCURRENCY = 8
OBJECT = "UN General Debate speech chunks (about 250 characters each)"
CLUSTERER = HERE / "cache" / "un" / "clusterer.pkl"
CORPUS = "UN General Debate transcripts, 1970 to 2015, speeches chunked by kalebr/un-general-debate-corpus-chunked"


def fitted_clusterer(coords, embeddings, base_n_clusters, delimiters, path=CLUSTERER):
    """A fresh copy of the cached clustering, so every exemplar setting names the same hierarchy."""
    from toponymy import ToponymyClusterer
    from toponymy.cluster_layer import ClusterLayerSummaryText

    if not path.exists():
        clusterer = ToponymyClusterer(min_clusters=4, base_n_clusters=base_n_clusters)
        clusterer.fit(coords, embeddings, ClusterLayerSummaryText, exemplar_delimiters=delimiters)
        path.write_bytes(pickle.dumps(clusterer))
    return pickle.loads(path.read_bytes())


def fit(text, embeddings, coords, namer_model, base_n_clusters, method="facility_location", n_exemplars=8):
    from sentence_transformers import SentenceTransformer
    from toponymy import Toponymy
    from toponymy.cluster_layer import ClusterLayerSummaryText

    llm = timc_namer(namer_model)
    llm.semaphore = PacedSemaphore(UN_CONCURRENCY, 0.0)
    llm.test_llm_connectivity()
    delimiters = ["<EXAMPLE_POST>\n", "\n</EXAMPLE_POST>\n\n"]
    clusterer = fitted_clusterer(coords, embeddings, base_n_clusters, delimiters)
    for layer in clusterer.cluster_layers_:  # Toponymy does not push its prompt_template or exemplar count onto prefit layers
        layer.prompt_template = summary_templates()
        layer.n_exemplars = n_exemplars
    model = Toponymy(
        llm_wrapper=llm,
        text_embedding_model=SentenceTransformer(EMBEDDING_MODEL),
        clusterer=clusterer,
        layer_class=ClusterLayerSummaryText,
        prompt_template=summary_templates(),
        object_description=OBJECT,
        corpus_description=CORPUS,
        exemplar_delimiters=delimiters,
        verbose=True,
    )
    model.fit(text, embeddings, coords, exemplar_method=method)
    return model


def export(model, df, namer_model, out_dir, method="facility_location", n_exemplars=8):
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = model.cluster_layers_
    labels = np.stack([layer.cluster_labels for layer in layers]).astype(np.int16)
    parents = parent_map(model.cluster_tree_)
    children = {}
    for kid, parent in parents.items():
        children.setdefault(parent, []).append(kid)
    nodes = []
    for l, layer in enumerate(layers):
        for c, raw_name in enumerate(model.topic_names_[l]):
            name = tidy_name(raw_name)
            nodes.append(
                {
                    "layer": l,
                    "cluster": c,
                    "name": name,
                    "raw_name": raw_name,
                    "problems": name_problems(name),
                    "size": int(model.topic_sizes_[l][c]),
                    "summary": model.topic_summaries_[l][c] if hasattr(model, "topic_summaries_") else "",
                    "explanation": model.topic_explanations_[l][c] if hasattr(model, "topic_explanations_") else "",
                    "keyphrases": list(layer.keyphrases[c][:12]),
                    "exemplar_indices": [int(i) for i in layer.exemplar_indices[c]],
                    "children": [list(k) for k in sorted(children.get((l, c), []))],
                    "parent": list(parents[(l, c)]) if (l, c) in parents else None,
                }
            )
    by_key = {(n["layer"], n["cluster"]): n for n in nodes}
    for node in nodes:
        node["subtopics"] = [by_key[tuple(k)]["name"] for k in node["children"] if tuple(k) in by_key]
    meta = {
        "n_docs": int(labels.shape[1]),
        "n_layers": len(layers),
        "layer_sizes": [int(len(model.topic_names_[l])) for l in range(len(layers))],
        "embedding_model": EMBEDDING_MODEL,
        "llm": namer_model,
        "exemplar_method": method,
        "n_exemplars": n_exemplars,
        "corpus": CORPUS,
        "date": time.strftime("%Y-%m-%d"),
        "name_problems": [[n["layer"], n["cluster"], n["raw_name"], n["problems"]] for n in nodes if n["problems"]],
        "summaries_present": sum(bool(n["summary"]) for n in nodes),
        "nodes_total": len(nodes),
    }
    (out_dir / "un_topics.json").write_text(json.dumps({"meta": meta, "nodes": nodes}, indent=1))
    np.savez_compressed(
        out_dir / "un_toponymy.npz",
        coords=model.clusterable_vectors_.astype(np.float32),
        labels=labels,
        year=df["year"].to_numpy().astype(np.int16),
        country=df["country"].to_numpy().astype(str),
        session=df["session"].to_numpy().astype(np.int16),
        excerpt=np.array([clean_excerpt(p) for p in df["chunk_text"]]),
    )
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--umap", default=str(HERE / "cache" / "un" / "umap_15_0.0.npy"), help="2-D map to cluster on")
    ap.add_argument("--namer", default="timc/claude-sonnet-5")
    ap.add_argument("--base-n-clusters", type=int, default=200)
    ap.add_argument("--out", default=str(ROOT / "common_resources" / "data"))
    ap.add_argument("--method", default="facility_location", choices=["facility_location", "central", "random"])
    ap.add_argument("--n-exemplars", type=int, default=8)
    args = ap.parse_args()

    df = pd.read_parquet(PARQUET, columns=["chunk_text", "year", "country", "session", "embedding"])
    text = df["chunk_text"].str.strip().tolist()
    embeddings = np.stack(df["embedding"].values).astype(np.float64)  # float64 matches the 20 Newsgroups run, whose exemplar step works
    coords = np.load(args.umap).astype(np.float32)
    started = time.time()
    model = fit(text, embeddings, coords, args.namer, args.base_n_clusters, args.method, args.n_exemplars)
    meta = export(model, df, args.namer, Path(args.out), args.method, args.n_exemplars)
    print(json.dumps(meta), f"| {time.time() - started:.0f}s")
