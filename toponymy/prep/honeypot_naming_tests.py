"""Fairer naming tests for the honeypot topics, with and without Toponymy's name disambiguation.

Same clusters as the deck (data/honeypot_toponymy.npz). "with" is the deck's fit (fit_honeypot.py);
"without" refits naming with a layer class that skips disambiguation.

Tests, judged blind by the LLM:
  decoys    four-way: pick the topic's held-out sessions from its own and three decoy topics, where
            the decoys are the nearest siblings (same parent), the nearest non-siblings (different
            parent), or random topics in the layer. Siblings are often the same behaviour, so near
            chance is expected there; non-siblings are the fair test.
  tactics   from a name (or name and summary), which MITRE tactics does the topic involve? Compared
            with the LogPrecis tactic set of the topic's sessions (Jaccard); names of other topics
            give the chance level.

Run from prep/:  .venv/bin/python honeypot_naming_tests.py     (COHERE_API_KEY from the environment)
Writes out/honeypot_topics_nodisambig.json and out/honeypot_naming_tests.json.
"""

from paths import FITS
import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cmd_name import judge, judge_prompt
from fit_20ng import LLM_MODEL, NAMING_INSTRUCTIONS, parent_map, tidy_name
from fit_honeypot import CORPUS, OBJECTS
from stats_prompt_test import Cache, chat, parse_json

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
OUT = HERE / "out"
TACTICS = ["Discovery", "Execution", "Persistence", "Defense Evasion", "Impact", "Harmless", "Other"]
TRIALS = 2
SAMPLE = 5
SHOW_CHARS = 300
SEED = 0
TACTIC_SYSTEM = (
    "You are a security analyst. Given the name of a group of SSH honeypot sessions (shell commands attackers typed), "
    f"say which MITRE ATT&CK tactics the group involves, choosing only from: {', '.join(TACTICS)}. "
    "'Harmless' means benign commands; 'Other' means none of the listed tactics. "
    'Reply only with JSON of the form {"tactics": ["<tactic>", ...]}.'
)


def fit_without(texts, vectors, coords, labels):
    from toponymy.cluster_layer import ClusterLayerSummaryText

    class ClusterLayerNoDisambiguation(ClusterLayerSummaryText):
        def disambiguate_topics(self, *args, **kwargs):
            pass  # keep the first names, even when neighbours share one

    return fit_names(texts, vectors, coords, labels, layer_class=ClusterLayerNoDisambiguation)


def fit_names(texts, vectors, coords, labels, layer_class=None, instructions=NAMING_INSTRUCTIONS):
    """Name the deck's fixed clusters; only the naming configuration varies."""
    from sentence_transformers import SentenceTransformer
    from toponymy import Toponymy
    from toponymy.cluster_layer import ClusterLayerSummaryText
    from toponymy.clustering import Clusterer, build_cluster_tree, centroids_from_labels
    from toponymy.llm_wrappers import AsyncCohereNamer

    class FixedClusterer(Clusterer):
        def fit(self, clusterable_vectors, embedding_vectors, layer_class, verbose=None, show_progress_bar=None, **layer_kwargs):
            layers = [np.asarray(l, dtype=np.int64) for l in labels]
            self.cluster_tree_ = build_cluster_tree(layers)
            self.cluster_layers_ = [
                layer_class(l, centroids_from_labels(l, embedding_vectors), layer_id=i, verbose=False, show_progress_bar=False, **layer_kwargs)
                for i, l in enumerate(layers)
            ]
            return self

        def fit_predict(self, *args, **kwargs):
            self.fit(*args, **kwargs)
            return self.cluster_layers_, self.cluster_tree_

    attempts = []
    for attempt in range(3):
        model = Toponymy(
            llm_wrapper=AsyncCohereNamer(model=LLM_MODEL, max_concurrent_requests=16, llm_specific_instructions=instructions),
            text_embedding_model=SentenceTransformer("all-mpnet-base-v2"),
            clusterer=FixedClusterer(),
            layer_class=layer_class or ClusterLayerSummaryText,
            object_description=OBJECTS,
            corpus_description=CORPUS,
            exemplar_delimiters=["<SESSION>\n", "\n</SESSION>\n\n"],
        )
        model.fit(texts, vectors, coords, exemplar_method="central")
        attempts.append(topics_from_model(model))
        empty = [k for k, t in attempts[-1].items() if not t["name"]]
        print(f"fit {attempt}: layers {[len(n) for n in model.topic_names_]}, empty names {empty}", flush=True)
        if not empty:
            break
    # LLM failures leave different topics unnamed in each attempt; fill gaps from the others
    best = dict(min(attempts, key=lambda a: sum(not t["name"] for t in a.values())))
    for key, node in best.items():
        if not node["name"]:
            best[key] = next((a[key] for a in attempts if a[key]["name"]), node)
    print("still unnamed:", [k for k, t in best.items() if not t["name"]], flush=True)
    return best


def topics_from_model(model):
    parents = parent_map(model.cluster_tree_)
    return {
        (l, c): {
            "name": tidy_name(model.topic_names_[l][c]),
            "summary": model.topic_summaries_[l][c],
            "exemplar_indices": [int(i) for i in layer.exemplar_indices[c]],
            "parent": list(parents[(l, c)]) if (l, c) in parents else None,
        }
        for l, layer in enumerate(model.cluster_layers_)
        for c in range(len(model.topic_names_[l]))
    }


def decoy_plan(topics, labels, vectors, rng):
    """For each topic and decoy kind, three decoys and TRIALS sets of held-out sessions per group."""
    centroids = {k: vectors[labels[k[0]] == k[1]].mean(axis=0) for k in topics}
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    plan = []
    for key, node in topics.items():
        layer = key[0]
        same_layer = [k for k in topics if k[0] == layer and k != key]
        by_similarity = sorted(same_layer, key=lambda k: -cos(centroids[key], centroids[k]))
        parent = node["parent"]
        kinds = {
            "nearest siblings": [k for k in by_similarity if topics[k]["parent"] == parent][:3],
            "nearest non-siblings": [k for k in by_similarity if topics[k]["parent"] != parent][:3],
            "random": list(map(tuple, rng.permutation(np.array(same_layer))[:3])) if len(same_layer) >= 3 else [],
        }
        for kind, decoys in kinds.items():
            if len(decoys) < 3:
                continue
            for trial in range(TRIALS):
                groups = []
                for k in [key, *decoys]:
                    pool = np.setdiff1d(np.flatnonzero(labels[k[0]] == k[1]), topics[k]["exemplar_indices"])
                    groups.append(rng.choice(pool, min(SAMPLE, len(pool)), replace=False))
                plan.append({"topic": key, "kind": kind, "trial": trial, "groups": groups, "order": rng.permutation(4)})
    return plan


async def tactic_guess(client, sem, cache, key, text):
    if key in cache.rows:
        return cache.rows[key]
    raw = await chat(client, sem, TACTIC_SYSTEM, text, temperature=0.0, max_tokens=100)
    guess = [t for t in parse_json(raw).get("tactics", []) if t in TACTICS]
    row = {"key": key, "tactics": guess, "raw": raw}
    cache.add(row)
    return row


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else 1.0


async def main():
    import cohere

    started = time.time()
    sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    arrays = np.load(DATA / "honeypot_toponymy.npz")
    coords, labels = arrays["coords"], arrays["labels"]
    vectors = np.load(HERE / "cache" / "cyberlab" / "honeypot_text_vectors.npy")
    texts = sample["template"].str.slice(0, 1000).tolist()

    deck = json.loads((DATA / "honeypot_topics.json").read_text())
    conditions = {"with": {(n["layer"], n["cluster"]): n for n in deck["nodes"]}}
    path = OUT / "honeypot_topics_nodisambig.json"
    if path.exists():
        conditions["without"] = {tuple(json.loads(k)): v for k, v in json.loads(path.read_text()).items()}
    else:
        conditions["without"] = fit_without(texts, vectors, coords, labels)
        path.write_text(json.dumps({json.dumps(list(k)): v for k, v in conditions["without"].items()}, indent=1))
    print(f"names ready ({time.time() - started:.0f}s)", flush=True)
    for cond, topics in conditions.items():
        names = pd.Series([t["name"] for t in topics.values()])
        print(cond, "duplicate names:", int(names.duplicated(keep=False).sum()), "of", len(names), flush=True)

    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    sem = asyncio.Semaphore(16)
    cache = Cache(OUT / "honeypot_naming_tests.jsonl")
    shown = sample["template"].str.slice(0, SHOW_CHARS).to_numpy()
    letters = "ABCD"
    plan = decoy_plan(conditions["with"], labels, vectors, np.random.default_rng(SEED))
    named = {k for k in conditions["with"] if all(c[k]["name"] for c in conditions.values())}
    print("topics named in both:", len(named), "of", len(conditions["with"]), flush=True)

    jobs, rows = [], []
    for cond, topics in conditions.items():
        for p in plan:
            key = p["topic"]
            if key not in named:
                continue
            groups = [[str(shown[i]) for i in p["groups"][j]] for j in p["order"]]
            answer = letters[int(np.flatnonzero(p["order"] == 0)[0])]
            jkey = f"decoy|{cond}|{key[0]}-{key[1]}|{p['kind']}|{p['trial']}"
            rows.append({"test": "decoy", "cond": cond, "layer": key[0], "topic": key, "kind": p["kind"], "key": jkey, "answer": answer})
            jobs.append(judge(client, sem, cache, jkey, judge_prompt(topics[key]["name"], groups, letters), letters))
        for key, node in topics.items():
            if key not in named:
                continue
            for mode, text in (("name", node["name"]), ("name+summary", f"{node['name']}\n{node['summary']}")):
                jkey = f"tactics|{cond}|{key[0]}-{key[1]}|{mode}"
                rows.append({"test": "tactics", "cond": cond, "layer": key[0], "topic": key, "mode": mode, "key": jkey})
                jobs.append(tactic_guess(client, sem, cache, jkey, text))
    await asyncio.gather(*jobs)
    print(f"{len(jobs)} judgements ({time.time() - started:.0f}s)", flush=True)

    frame = pd.DataFrame(rows)
    results = {"duplicate_names": {}, "decoys": {}, "tactics": {}}
    for cond, topics in conditions.items():
        names = pd.Series([t["name"] for t in topics.values()])
        results["duplicate_names"][cond] = int(names.duplicated(keep=False).sum())

    decoys = frame[frame["test"] == "decoy"].copy()
    decoys["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(decoys["key"], decoys["answer"])]
    per_topic = decoys.groupby(["cond", "kind", "layer", decoys["topic"].map(str)])["correct"].mean().reset_index()
    for (cond, kind, layer), g in per_topic.groupby(["cond", "kind", "layer"]):
        results["decoys"][f"{cond}|{kind}|layer {layer}"] = {"accuracy": round(float(g["correct"].mean()), 3), "topics": len(g)}

    tactic_rows = frame[frame["test"] == "tactics"].copy()
    truth = {}
    for cond_topics in conditions.values():
        for key in cond_topics:
            members = sample.loc[labels[key[0]] == key[1], "tactics"]
            truth[key] = members.value_counts().index[0].split("+")
    tactic_rows["jaccard"] = [jaccard(cache.rows[k]["tactics"], truth[t]) for k, t in zip(tactic_rows["key"], tactic_rows["topic"])]
    rng = np.random.default_rng(SEED)
    for (cond, mode), g in tactic_rows.groupby(["cond", "mode"]):
        guesses = [cache.rows[k]["tactics"] for k in g["key"]]
        shuffled = [jaccard(guesses[i], truth[t]) for i, t in zip(rng.permutation(len(g)), g["topic"])]
        results["tactics"][f"{cond}|{mode}"] = {
            "jaccard": round(float(g["jaccard"].mean()), 3),
            "exact": round(float((g["jaccard"] == 1).mean()), 3),
            "shuffled_names_jaccard": round(float(np.mean(shuffled)), 3),
            "topics": len(g),
        }
    (OUT / "honeypot_naming_tests.json").write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
