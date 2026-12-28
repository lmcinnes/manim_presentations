"""Honeypot names that say what sets a topic apart: an extra naming instruction, compared with the deck's names.

Same clusters (the deck's labels), disambiguation on, one added instruction passed through
llm_specific_instructions, which this Toponymy appends to every prompt (first-pass naming and
disambiguation). Judged with the decoy test from honeypot_decoy_view.py (shared recon commands
removed from the judge's view) and a count of names that carry a specific detail.

Run from prep/:  .venv/bin/python honeypot_detail_names.py     (COHERE_API_KEY from the environment)
Writes out/honeypot_topics_detail.json and out/honeypot_detail_names.json.
"""

from paths import FITS
import asyncio
import json
import os
import re
from collections import Counter

import numpy as np
import pandas as pd

from cmd_name import judge, judge_prompt
from fit_20ng import NAMING_INSTRUCTIONS
from honeypot_decoy_view import distinctive
from honeypot_naming_tests import DATA, OUT, SEED, SHOW_CHARS, decoy_plan, fit_names
from stats_prompt_test import Cache

DETAIL_INSTRUCTIONS = NAMING_INSTRUCTIONS + (
    " When the sessions share a distinctive credential pattern, username, file path or download source, include it in "
    "the name (for example a password shaped like p@<R>, or a dictionary password). When renaming similar topics, use "
    "these details to tell them apart."
)


def specific_detail(name, view_texts, corpus_share):
    """Does the name use a word common in this topic's distinctive commands but rare in the corpus?"""
    topic_share = Counter(w for t in view_texts for w in set(re.findall(r"[a-z0-9@<>./_-]{3,}", t.lower())))
    words = set(re.findall(r"[a-z0-9@<>./_-]{3,}", name.lower()))
    return any(topic_share[w] / max(len(view_texts), 1) >= 0.2 and corpus_share.get(w, 0) < 0.05 for w in words)


async def main():
    import cohere

    sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    arrays = np.load(DATA / "honeypot_toponymy.npz")
    coords, labels = arrays["coords"], arrays["labels"]
    vectors = np.load(OUT.parent / "cache" / "cyberlab" / "honeypot_text_vectors.npy")
    texts = sample["template"].str.slice(0, 1000).tolist()

    original = OUT / "honeypot_topics_deck_original.json"
    if not original.exists():
        original.write_text((DATA / "honeypot_topics.json").read_text())
    conditions = {"deck": {(n["layer"], n["cluster"]): n for n in json.loads(original.read_text())["nodes"]}}
    path = OUT / "honeypot_topics_detail.json"
    if path.exists():
        conditions["detail"] = {tuple(json.loads(k)): v for k, v in json.loads(path.read_text()).items()}
    else:
        conditions["detail"] = fit_names(texts, vectors, coords, labels, instructions=DETAIL_INSTRUCTIONS)
        path.write_text(json.dumps({json.dumps(list(k)): v for k, v in conditions["detail"].items()}, indent=1))
    named = {k for k in conditions["deck"] if all(c[k]["name"] for c in conditions.values())}
    print("topics named in both:", len(named), "of", len(conditions["deck"]), flush=True)

    view = distinctive(sample["template"])
    shown = view.str.slice(0, SHOW_CHARS).to_numpy()
    corpus_share = {w: k / len(view) for w, k in Counter(w for t in view for w in set(re.findall(r"[a-z0-9@<>./_-]{3,}", t.lower()))).items()}
    results = {"duplicate_names": {}, "names_with_specific_detail": {}, "decoys": {}}
    for cond, topics in conditions.items():
        names = pd.Series([topics[k]["name"] for k in named])
        results["duplicate_names"][cond] = int(names.duplicated(keep=False).sum())
        results["names_with_specific_detail"][cond] = int(
            sum(specific_detail(topics[k]["name"], view[labels[k[0]] == k[1]].tolist(), corpus_share) for k in named)
        )

    plan = decoy_plan(conditions["deck"], labels, vectors, np.random.default_rng(SEED))
    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    cache = Cache(OUT / "honeypot_decoy_view.jsonl")
    sem = asyncio.Semaphore(16)
    letters = "ABCD"
    rows, jobs = [], []
    for cond, topics in conditions.items():
        for p in plan:
            key = p["topic"]
            if key not in named:
                continue
            groups = [[str(shown[i]) for i in p["groups"][j]] for j in p["order"]]
            answer = letters[int(np.flatnonzero(p["order"] == 0)[0])]
            node = topics[key]
            for mode, text in (("name", node["name"]), ("name+summary", f"{node['name']}\n{node['summary']}")):
                # the deck's judgements are reused from honeypot_decoy_view.py
                prefix = "view" if cond == "deck" else "detail"
                jkey = f"{prefix}|{key[0]}-{key[1]}|{p['kind']}|{p['trial']}" + ("" if mode == "name" else "|summary")
                rows.append({"cond": cond, "mode": mode, "layer": key[0], "topic": str(key), "kind": p["kind"], "key": jkey, "answer": answer})
                jobs.append(judge(client, sem, cache, jkey, judge_prompt(text, groups, letters), letters))
    await asyncio.gather(*jobs)

    frame = pd.DataFrame(rows)
    frame["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    per_topic = frame.groupby(["cond", "mode", "kind", "layer", "topic"])["correct"].mean().reset_index()
    for (cond, mode, kind, layer), g in per_topic.groupby(["cond", "mode", "kind", "layer"]):
        results["decoys"][f"{cond}|{mode}|{kind}|layer {layer}"] = {"accuracy": round(float(g["correct"].mean()), 3), "topics": len(g)}
    (OUT / "honeypot_detail_names.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: v for k, v in results.items() if k != "decoys"}))
    for k, v in sorted(results["decoys"].items()):
        print(f"{k:52} {v}")
    examples = [(conditions["deck"][k]["name"], conditions["detail"][k]["name"]) for k in sorted(named) if k[0] == 0][:12]
    for a, b in examples:
        print(f"  {a:60} -> {b}")

    # the deck uses the detail names; clusters, map and the other checks are unchanged
    deck_path, metrics_path = DATA / "honeypot_topics.json", DATA / "honeypot_metrics.json"
    deck = json.loads(deck_path.read_text())
    for node in deck["nodes"]:
        detail = conditions["detail"][(node["layer"], node["cluster"])]
        if detail["name"]:
            node.update(name=detail["name"], summary=detail["summary"], exemplar_indices=detail["exemplar_indices"])
    deck["meta"]["naming_instructions"] = DETAIL_INSTRUCTIONS
    deck_path.write_text(json.dumps(deck, indent=1))
    metrics = json.loads(metrics_path.read_text())
    metrics["naming_test"] = {
        "chance": 0.25,
        "decoys": {k.removeprefix("detail|"): v for k, v in results["decoys"].items() if k.startswith("detail|")},
        "deck_names_before_instruction": {k.removeprefix("deck|"): v for k, v in results["decoys"].items() if k.startswith("deck|")},
        "judge_view": "commands shared by more than 30% of sessions removed",
    }
    metrics_path.write_text(json.dumps(metrics, indent=1))
    print("updated", deck_path.name, "and", metrics_path.name)


if __name__ == "__main__":
    asyncio.run(main())
