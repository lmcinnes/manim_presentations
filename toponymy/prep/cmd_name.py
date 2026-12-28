"""Honeypot command lines: name the topics with Toponymy on two maps, and judge the names.

Maps (from cmd_compare.py): sp_tuned (SentencePiece n-grams, information weight, sparse UMAP) and
mpnet (sentence-embedding UMAP). Toponymy's text side (keyphrases, exemplars) uses the mpnet vectors
in both cases, so only the map and its clusters differ.

Judge: the blind four-way test from stats_prompt_test.py. Given a topic name (or name and summary),
pick which of four groups of held-out sessions it describes; the decoys are the most similar topics
in the same layer.

Run from prep/:  .venv/bin/python cmd_name.py     (COHERE_API_KEY from the environment)
Writes out/cmd_topics_{map}.json, cache/cyberlab/topics_{map}.npz, out/cmd_name.json.
"""

import asyncio
import json
import os
import time

import numpy as np
import pandas as pd

from cmd_compare import CACHE, OUT, cluster_scores
from fit_20ng import LLM_MODEL, NAMING_INSTRUCTIONS, tidy_name
from stats_prompt_test import Cache, chat, parse_json

MAPS = ("sp_tuned", "mpnet")
MAX_CHARS = 1000
SHOW_CHARS = 300
TRIALS = 3
CHOICES = 4
SAMPLE = 5
SEED = 0
OBJECTS = "SSH honeypot sessions (the shell commands one attacker typed after logging in, separated by ' ; ')"
CORPUS = "Cowrie SSH honeypots on about 50 university and company servers in the EU and US, May 2019 to February 2020"
JUDGE_SYSTEM = (
    "You match topic descriptions to groups of SSH honeypot sessions. Each session is the attacker's shell commands, "
    "separated by ' ; ' and possibly cut short. Reply only with JSON of the form {\"choice\": \"<letter>\"}."
)


def fit(texts, vectors, coords):
    from sentence_transformers import SentenceTransformer
    from toponymy import Toponymy, ToponymyClusterer
    from toponymy.cluster_layer import ClusterLayerSummaryText
    from toponymy.llm_wrappers import AsyncCohereNamer

    model = Toponymy(
        llm_wrapper=AsyncCohereNamer(model=LLM_MODEL, max_concurrent_requests=16, llm_specific_instructions=NAMING_INSTRUCTIONS),
        text_embedding_model=SentenceTransformer("all-mpnet-base-v2"),
        clusterer=ToponymyClusterer(min_clusters=4, base_n_clusters=60),
        layer_class=ClusterLayerSummaryText,
        object_description=OBJECTS,
        corpus_description=CORPUS,
        exemplar_delimiters=["<SESSION>\n", "\n</SESSION>\n\n"],
    )
    model.fit(texts, vectors, coords, exemplar_method="facility_location")
    return model


def export(name, model):
    labels = np.stack([layer.cluster_labels for layer in model.cluster_layers_]).astype(np.int16)
    topics = {
        "layers": [
            {
                "names": [tidy_name(n) for n in model.topic_names_[i]],
                "summaries": model.topic_summaries_[i],
                "exemplars": [[int(j) for j in ex] for ex in layer.exemplar_indices],
                "sizes": [int((labels[i] == c).sum()) for c in range(len(model.topic_names_[i]))],
            }
            for i, layer in enumerate(model.cluster_layers_)
        ]
    }
    (OUT / f"cmd_topics_{name}.json").write_text(json.dumps(topics, indent=1))
    np.savez_compressed(CACHE / f"topics_{name}.npz", labels=labels)
    return topics, labels


def judge_prompt(description, groups, letters):
    parts = [f"Topic description:\n{description}\n", "Which group of sessions does this description best describe?\n"]
    for letter, sessions in zip(letters, groups):
        parts.append(f"Group {letter}:")
        parts.extend(f"  - {s}" for s in sessions)
        parts.append("")
    parts.append(f"Answer with one of {', '.join(letters)} as {{\"choice\": \"<letter>\"}}.")
    return "\n".join(parts)


async def judge_map(name, topics, labels, sample, vectors, client, sem, cache):
    rng = np.random.default_rng(SEED)
    letters = "ABCD"[:CHOICES]
    texts = sample["session"].str.slice(0, SHOW_CHARS).tolist()
    plan, jobs = [], []
    for layer, info in enumerate(topics["layers"]):
        keys = [c for c in range(len(info["names"])) if (labels[layer] == c).sum() > len(info["exemplars"][c]) + SAMPLE]
        if len(keys) < CHOICES:
            continue
        centroids = {c: vectors[labels[layer] == c].mean(axis=0) for c in keys}
        for c in keys:
            others = [k for k in keys if k != c]
            sims = [float(centroids[c] @ centroids[k] / (np.linalg.norm(centroids[c]) * np.linalg.norm(centroids[k]))) for k in others]
            rivals = [others[i] for i in np.argsort(sims)[::-1][: CHOICES - 1]]
            for trial in range(TRIALS):
                groups = []
                for k in [c, *rivals]:
                    pool = np.setdiff1d(np.flatnonzero(labels[layer] == k), info["exemplars"][k])
                    groups.append([texts[i] for i in rng.choice(pool, SAMPLE, replace=False)])
                order = rng.permutation(CHOICES)
                answer = letters[int(np.flatnonzero(order == 0)[0])]
                shown = [groups[i] for i in order]
                for mode, text in (("name", info["names"][c]), ("name+summary", f"{info['names'][c]}\n{info['summaries'][c]}")):
                    key = f"{name}|{mode}|{layer}-{c}|{trial}"
                    plan.append({"key": key, "map": name, "mode": mode, "layer": layer, "topic": f"{layer}-{c}", "answer": answer})
                    jobs.append(judge(client, sem, cache, key, judge_prompt(text, shown, letters), letters))
    await asyncio.gather(*jobs)
    return plan


async def judge(client, sem, cache, key, user, letters):
    if key in cache.rows:
        return cache.rows[key]
    text = await chat(client, sem, JUDGE_SYSTEM, user, temperature=0.0, max_tokens=50)
    choice = str(parse_json(text).get("choice", "")).strip().upper()[:1]
    row = {"key": key, "choice": choice if choice in letters else "", "raw": text}
    cache.add(row)
    return row


async def main():
    import cohere

    started = time.time()
    sample = pd.read_parquet(CACHE / "sample.parquet")
    vectors = np.load(CACHE / "rep_mpnet.npy")
    texts = sample["session"].str.slice(0, MAX_CHARS).tolist()
    fitted = {}
    for name in MAPS:
        path = OUT / f"cmd_topics_{name}.json"
        if path.exists():
            fitted[name] = (json.loads(path.read_text()), np.load(CACHE / f"topics_{name}.npz")["labels"])
        else:
            coords = np.load(CACHE / f"coords_{name}.npy")
            fitted[name] = export(name, fit(texts, vectors, coords))
        print(name, "layers", [len(l["names"]) for l in fitted[name][0]["layers"]], f"({time.time() - started:.0f}s)", flush=True)

    quality = {
        name: [cluster_scores(labels[i], sample) | {"layer": i} for i in range(len(labels))]
        for name, (_, labels) in fitted.items()
    }

    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    sem = asyncio.Semaphore(16)
    cache = Cache(OUT / "cmd_judgements.jsonl")
    plan = []
    for name, (topics, labels) in fitted.items():
        plan += await judge_map(name, topics, labels, sample, vectors, client, sem, cache)
    frame = pd.DataFrame(plan)
    frame["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    per_topic = frame.groupby(["map", "mode", "layer", "topic"])["correct"].mean().reset_index()
    accuracy = per_topic.groupby(["map", "mode"])["correct"].agg(["mean", "count"]).round(3).reset_index().to_dict("records")
    by_layer = per_topic.groupby(["map", "mode", "layer"])["correct"].agg(["mean", "count"]).round(3).reset_index().to_dict("records")
    results = {"chance": 1 / CHOICES, "accuracy": accuracy, "by_layer": by_layer, "cluster_quality": quality}
    (OUT / "cmd_name.json").write_text(json.dumps(results, indent=1, default=str))
    print(json.dumps({k: results[k] for k in ("accuracy", "by_layer")}, indent=1, default=str))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
