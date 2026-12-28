"""Compute the real query results the slides show, from the files written by fit_20ng.py.

Run with the prep environment:  prep/.venv/bin/python prep/queries.py [--data data]
Writes data/20ng_queries.json. Queries are illustrative strings; every result is computed.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARQUET = HERE / "cache" / "data" / "train-00000-of-00001.parquet"
EMBEDDING_MODEL = "all-mpnet-base-v2"

DOC_QUERIES = ["ice hockey playoffs", "cheap launches to the Moon"]
TOPIC_QUERIES = ["cheap launches to the Moon", "ice hockey playoffs"]
KEYWORD_QUERIES = ["encryption", "playoff"]
THEME_GROUPS = {"hockey_baseball": ["rec.sport.hockey", "rec.sport.baseball"]}
NEIGHBOUR_KS = [100, 500, 1000, 2500]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def node_text(node):
    return " ".join([node["name"], node["summary"], " ".join(node["keyphrases"])])


def theme_scores(labels, selected, nodes):
    """Per-node p log(p/q): p is the selection's mean membership, q the corpus's (hard memberships)."""
    n = labels.shape[1]
    rows = []
    for node in nodes:
        members = labels[node["layer"]] == node["cluster"]
        p = float(members[selected].mean())
        q = float(members.mean())
        score = p * np.log(p / q) if p > 0 and q > 0 else 0.0
        rows.append({"layer": node["layer"], "cluster": node["cluster"], "p": p, "q": q, "score": float(score)})
    return rows


def main(data_dir):
    from sentence_transformers import SentenceTransformer

    topics = json.loads((data_dir / "20ng_topics.json").read_text())
    nodes = topics["nodes"]
    arrays = np.load(data_dir / "20ng_toponymy.npz")
    labels, newsgroup = arrays["labels"], arrays["newsgroup"]
    df = pd.read_parquet(PARQUET)
    embeddings = unit(np.stack(df["embedding"].values).astype(np.float32))
    model = SentenceTransformer(EMBEDDING_MODEL)
    result = {"doc_queries": {}, "topic_queries": {}, "keyword_queries": {}, "themes": {}, "neighbours": {}}
    orders = {}

    for query in DOC_QUERIES:
        qv = unit(model.encode([query])[0])
        sims = embeddings @ qv
        order = np.argsort(-sims)
        orders[query] = order[: max(NEIGHBOUR_KS)].astype(np.int32)
        result["doc_queries"][query] = {
            "top": [int(i) for i in order[:10]],
            "newsgroups": [str(newsgroup[i]) for i in order[:10]],
            "similarities": [float(sims[i]) for i in order[:10]],
        }
        # Neighbour rings versus the topic that best contains the nearest hundred.
        top100 = order[:100]
        best = max(nodes, key=lambda nd: float((labels[nd["layer"]][top100] == nd["cluster"]).mean()))
        members = labels[best["layer"]] == best["cluster"]
        result["neighbours"][query] = {
            "topic": [best["layer"], best["cluster"]],
            "rings": {str(k): float(members[order[:k]].mean()) for k in NEIGHBOUR_KS},
            "topic_size": int(members.sum()),
        }

    topic_vectors = unit(model.encode([node_text(nd) for nd in nodes]))
    for query in TOPIC_QUERIES:
        sims = topic_vectors @ unit(model.encode([query])[0])
        hits, seen = [], set()
        for i in np.argsort(-sims):
            # A child often repeats its parent's name; keep the first (highest-scoring) one.
            if nodes[i]["name"].lower() in seen:
                continue
            seen.add(nodes[i]["name"].lower())
            hits.append({"layer": nodes[i]["layer"], "cluster": nodes[i]["cluster"], "score": float(sims[i])})
            if len(hits) == 8:
                break
        result["topic_queries"][query] = hits

    for query in KEYWORD_QUERIES:
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        hits = [nd for nd in nodes if pattern.search(node_text(nd))]
        result["keyword_queries"][query] = [{"layer": nd["layer"], "cluster": nd["cluster"]} for nd in hits]

    for name, groups in THEME_GROUPS.items():
        pool = np.flatnonzero(np.isin(newsgroup, groups))
        rng = np.random.default_rng(0)
        selected = np.sort(rng.choice(pool, size=10, replace=False))
        scores = theme_scores(labels, selected, nodes)
        best = max(scores, key=lambda row: row["score"])
        result["themes"][name] = {"selected": [int(i) for i in selected], "scores": scores, "best": [best["layer"], best["cluster"]]}

    (data_dir / "20ng_queries.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(data_dir / "20ng_query_neighbours.npz", **{q.replace(" ", "_"): o for q, o in orders.items()})
    print("wrote", data_dir / "20ng_queries.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "common_resources" / "data"))
    main(Path(ap.parse_args().data))
