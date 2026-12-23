"""Fit Toponymy on the embedded 20 Newsgroups posts and export the files the slides load.

Run with the prep environment:  prep/.venv/bin/python prep/fit_20ng.py [--n 2500 --out prep/out/smoke]
Needs COHERE_API_KEY in the environment (read by CohereNamer; never printed).
"""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARQUET = HERE / "cache" / "data" / "train-00000-of-00001.parquet"
EMBEDDING_MODEL = "all-mpnet-base-v2"
LLM_MODEL = "command-a-03-2025"
NAMING_INSTRUCTIONS = (
    "Write every topic name as plain English words separated by single spaces: no underscores, "
    "no camelCase and no words run together. Keep names to at most six words and never leave a name empty."
)


def tidy_name(name):
    """Formatting-only cleanup: underscores to spaces, collapsed whitespace."""
    return re.sub(r"\s+", " ", str(name).replace("_", " ")).strip()


def name_problems(name):
    problems = []
    if not name:
        problems.append("empty")
    if " " not in name and re.search(r"[a-z][A-Z]|[A-Z]{3,}[a-z]", name):
        problems.append("run-together")
    return problems


def clean_excerpt(post, limit=260):
    """First readable lines of a post, with quotes, addresses and links removed."""
    lines = [ln.strip() for ln in post.splitlines() if ln.strip() and not ln.lstrip().startswith(">")]
    text = re.sub(r"\S+@\S+|https?://\S+|\S+\.(?:com|edu|org|net)\b\S*", "", " ".join(lines))
    text = re.sub(r"\s+", " ", text).strip()
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "\u2026"


def load(n, seed):
    df = pd.read_parquet(PARQUET)
    if n and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    text = df["post"].str.strip().tolist()
    embeddings = np.stack(df["embedding"].values)
    coords = np.stack(df["map"].values).astype(np.float32)
    return df, text, embeddings, coords


def fit(text, embeddings, coords, base_n_clusters):
    from sentence_transformers import SentenceTransformer
    from toponymy import Toponymy, ToponymyClusterer
    from toponymy.cluster_layer import ClusterLayerSummaryText
    from toponymy.llm_wrappers import AsyncCohereNamer

    # Calls have a heavy latency tail, so run them concurrently.
    llm = AsyncCohereNamer(model=LLM_MODEL, max_concurrent_requests=16, llm_specific_instructions=NAMING_INSTRUCTIONS)
    try:
        llm.test_llm_connectivity()
    except Exception as exc:
        raise SystemExit(f"LLM connectivity check failed: {type(exc).__name__}")
    model = Toponymy(
        llm_wrapper=llm,
        text_embedding_model=SentenceTransformer(EMBEDDING_MODEL),
        clusterer=ToponymyClusterer(min_clusters=4, base_n_clusters=base_n_clusters),
        layer_class=ClusterLayerSummaryText,
        object_description="newsgroup posts",
        corpus_description="20-newsgroups dataset",
        exemplar_delimiters=["<EXAMPLE_POST>\n", "\n</EXAMPLE_POST>\n\n"],
        verbose=True,
    )
    model.fit(text, embeddings, coords, exemplar_method="facility_location")
    return model


def parent_map(tree):
    """{(layer, cluster): (parent_layer, parent_cluster)} whichever direction the tree stores."""
    parents = {}
    for key, kids in tree.items():
        for kid in kids:
            low, high = sorted((tuple(key), tuple(kid)), key=lambda node: node[0])
            parents[low] = high
    return parents


def export(model, df, out_dir):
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
        "llm": LLM_MODEL,
        "corpus": "lmcinnes/20newsgroups_embedded (20 Newsgroups, 18,170 posts)",
        "date": time.strftime("%Y-%m-%d"),
        "name_problems": [[n["layer"], n["cluster"], n["raw_name"], n["problems"]] for n in nodes if n["problems"]],
        "underscore_names_tidied": sum("_" in n["raw_name"] for n in nodes),
    }
    (out_dir / "20ng_topics.json").write_text(json.dumps({"meta": meta, "nodes": nodes}, indent=1))
    np.savez_compressed(
        out_dir / "20ng_toponymy.npz",
        coords=model.clusterable_vectors_.astype(np.float32),
        labels=labels,
        newsgroup=df["newsgroup"].to_numpy().astype(str),
        excerpt=np.array([clean_excerpt(p) for p in df["post"]]),
    )
    return meta


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="subsample size for a smoke run (0 = all posts)")
    ap.add_argument("--base-n-clusters", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "common_resources" / "data"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df, text, embeddings, coords = load(args.n, args.seed)
    base = args.base_n_clusters or (200 if len(text) > 10000 else 40)
    started = time.time()
    model = fit(text, embeddings, coords, base)
    meta = export(model, df, Path(args.out))
    try:
        from toponymy.serialization import TopicModel

        TopicModel.from_toponymy(model).to_file(str(HERE / "cache" / "20ng_topicmodel.tm.zip"))
    except Exception as exc:
        print("TopicModel save skipped:", type(exc).__name__)
    print(json.dumps(meta), f"| {time.time() - started:.0f}s")
