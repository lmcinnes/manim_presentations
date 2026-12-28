"""Fit Toponymy on flaws.cloud CloudTrail sessions and export the files the slides load.

Run with the prep environment (from prep/):  .venv/bin/python fit_cyber.py [--llm MODEL --prefix NAME]
Needs prep/cyber_sessions.py and the layout from the session bake-off. COHERE_API_KEY is read by CohereNamer.
--llm timc/<model> (e.g. timc/claude-haiku-5-5, timc/gpt-6-luna) names through the TIMC gateway; the gateway URL and key come from the environment (prep/gateway.py).
The fitted clustering is cached in cache/flaws/clusterer.pkl, so every naming model names the same clusters;
--prefix writes data/{prefix}_topics.json and data/{prefix}_toponymy.npz (default "cyber", the deck's files).
"""

import argparse
import asyncio
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from fit_20ng import EMBEDDING_MODEL, LLM_MODEL, NAMING_INSTRUCTIONS, name_problems, parent_map, tidy_name

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "flaws"
DATA = HERE.parent / "common_resources" / "data"
LAYOUT_KEY = "text_nn50_md0.25_pca"
CLUSTERER = CACHE / "clusterer.pkl"
DELIMITERS = ["<SESSION>\n", "\n</SESSION>\n\n"]


def fitted_clusterer(coords, vectors):
    """A fresh copy of the cached clustering; Toponymy skips clustering when given a fitted clusterer."""
    from toponymy import ToponymyClusterer
    from toponymy.cluster_layer import ClusterLayerSummaryText

    if not CLUSTERER.exists():
        clusterer = ToponymyClusterer(min_clusters=4, base_n_clusters=60)
        clusterer.fit(coords, vectors, ClusterLayerSummaryText, exemplar_delimiters=DELIMITERS)
        CLUSTERER.write_bytes(pickle.dumps(clusterer))
    return pickle.loads(CLUSTERER.read_bytes())


def thinking_settings(llm_model):
    """Thinking models (Command A+) spend output tokens reasoning first; Toponymy's 128-token default then returns empty names."""
    if "plus" not in llm_model and "reasoning" not in llm_model:
        return {"max_concurrent_requests": 16}
    return {
        "max_concurrent_requests": 4,
        "max_tokens_topic_name": 2048,
        "max_tokens_cluster_names": 4096,
        "provider_kwargs": {"thinking": {"type": "enabled", "token_budget": 1024}, "allowed_openai_params": ["thinking"]},
    }


TIMC_CONCURRENCY = 64
# Lowest reasoning setting accepted per model; fable ignores thinking=disabled, so it gets none.
TIMC_REASONING_OFF = {
    "claude-haiku-5-5": {"thinking": {"type": "disabled"}},
    "claude-sonnet-5": {"thinking": {"type": "disabled"}},
    "claude-opus-5-5": {"thinking": {"type": "disabled"}},
    "gpt-6-luna": {"reasoning_effort": "none"},
    "gpt-6.1-sol": {"reasoning_effort": "low"},
    "gpt-6-astra": {"reasoning_effort": "low"},
}


def timc_namer(llm_model):
    """Namer for a model on the TIMC APIM gateway, which wants the key in an api-key header."""
    from toponymy.llm_wrappers import AsyncLiteLLMNamer

    import gateway
    name = llm_model.removeprefix("timc/")
    provider, base = ("anthropic", "anthropic") if name.startswith("claude") else ("openai", "openai/v1")
    reasoning_off = TIMC_REASONING_OFF.get(name, {})
    only_temp_one = name.startswith("claude") or reasoning_off.get("reasoning_effort") == "low"
    return AsyncLiteLLMNamer(
        model=f"{provider}/{name}",
        api_base=gateway.base_url(base),
        api_key="NOT-USED",
        llm_specific_instructions=NAMING_INSTRUCTIONS,
        max_concurrent_requests=TIMC_CONCURRENCY,
        max_tokens_topic_name=2048,  # headroom in case a model reasons anyway; the 128-token default then returns nothing
        max_tokens_cluster_names=4096,
        temperature_override=1.0 if only_temp_one else None,  # these models reject other temperatures (Claude 5.5, GPT-6 with reasoning on)
        provider_kwargs={"extra_headers": gateway.headers(), **reasoning_off},
    )


class PacedSemaphore:
    """Stands in for the namer's asyncio.Semaphore. Toponymy runs each naming step in a fresh event loop (asyncio.run),
    and an asyncio.Semaphore that has made a request wait stays tied to its first loop, so later steps fail and leave
    names empty. This makes a semaphore per loop and starts requests at least `seconds` apart (Command A+ allows about
    20 requests a minute)."""

    def __init__(self, limit, seconds):
        self.limit, self.seconds = limit, seconds
        self._per_loop = {}

    async def __aenter__(self):
        loop = asyncio.get_running_loop()
        if loop not in self._per_loop:
            self._per_loop = {loop: (asyncio.Semaphore(self.limit), asyncio.Lock(), [0.0])}
        sem, lock, next_start = self._per_loop[loop]
        await sem.acquire()
        async with lock:
            now = loop.time()
            await asyncio.sleep(max(0.0, next_start[0] - now))
            next_start[0] = max(now, next_start[0]) + self.seconds

    async def __aexit__(self, *exc):
        self._per_loop[asyncio.get_running_loop()][0].release()


ABLATE = None  # "parents" or "all": see explanation_ablation.py


def summary_templates():
    """Toponymy 0.5.4 passes regex=None in the async summary path when a layer's prompt_template is empty (as in the
    cached clusterer), so every parse fails and only names come back from the fallback pass, with empty summaries."""
    if ABLATE:
        import explanation_ablation

        return explanation_ablation.templates(ABLATE)
    from toponymy.templates import GET_TOPIC_NAME_AND_SUMMARY_REGEX, SUMMARY_PROMPT_TEMPLATES

    layer = {**SUMMARY_PROMPT_TEMPLATES["layer"], "get_topic_name_regex": GET_TOPIC_NAME_AND_SUMMARY_REGEX}
    return {**SUMMARY_PROMPT_TEMPLATES, "layer": layer}


def fit(texts, vectors, coords, llm_model=LLM_MODEL):
    from sentence_transformers import SentenceTransformer
    from toponymy import Toponymy
    from toponymy.cluster_layer import ClusterLayerSummaryText
    from toponymy.llm_wrappers import AsyncCohereNamer

    if llm_model.startswith("timc/"):
        llm = timc_namer(llm_model)
        llm.semaphore = PacedSemaphore(TIMC_CONCURRENCY, 0.0)
    else:
        llm = AsyncCohereNamer(model=llm_model, llm_specific_instructions=NAMING_INSTRUCTIONS, **thinking_settings(llm_model))
    if "plus" in llm_model or "reasoning" in llm_model:
        llm.semaphore = PacedSemaphore(4, 3.2)
    llm.test_llm_connectivity()
    clusterer = fitted_clusterer(coords, vectors)
    for layer in clusterer.cluster_layers_:  # Toponymy does not push its prompt_template onto layers from the cached clusterer
        layer.prompt_template = summary_templates()
    model = Toponymy(
        llm_wrapper=llm,
        text_embedding_model=SentenceTransformer(EMBEDDING_MODEL),
        clusterer=clusterer,
        layer_class=ClusterLayerSummaryText,
        prompt_template=summary_templates(),
        object_description="AWS CloudTrail activity sessions (API calls from one source address and user agent)",
        corpus_description="anonymized AWS CloudTrail logs from the flaws.cloud cloud security training site, mostly attacker activity",
        exemplar_delimiters=DELIMITERS,
        verbose=True,
    )
    model.fit(texts, vectors, coords, exemplar_method="facility_location")
    return model


def export(model, sessions, coords, prefix="cyber", llm_model=LLM_MODEL):
    layers = model.cluster_layers_
    labels = np.stack([layer.cluster_labels for layer in layers]).astype(np.int16)
    parents = parent_map(model.cluster_tree_)
    children = {}
    for kid, parent in parents.items():
        children.setdefault(parent, []).append(kid)
    nodes = []
    for l, layer in enumerate(layers):
        for c, raw_name in enumerate(model.topic_names_[l]):
            members = labels[l] == c
            name = tidy_name(raw_name)
            nodes.append(
                {
                    "layer": l,
                    "cluster": c,
                    "name": name,
                    "raw_name": raw_name,
                    "problems": name_problems(name),
                    "size": int(members.sum()),
                    "summary": model.topic_summaries_[l][c],
                    "explanation": model.topic_explanations_[l][c],
                    "keyphrases": list(layer.keyphrases[c][:12]),
                    "exemplar_indices": [int(i) for i in layer.exemplar_indices[c]],
                    "children": [list(k) for k in sorted(children.get((l, c), []))],
                    "parent": list(parents[(l, c)]) if (l, c) in parents else None,
                    "stats": {
                        "sessions": int(members.sum()),
                        "api_calls": int(sessions["n_events"][members].sum()),
                        "error_share": round(float(np.average(sessions["error_share"][members], weights=sessions["n_events"][members])), 3),
                        "top_calls": sessions["top_call"][members].value_counts().head(5).to_dict(),
                        "top_errors": sessions["top_error"][members][sessions["top_error"][members] != ""].value_counts().head(3).to_dict(),
                        "identities": sessions["who"][members].value_counts().head(3).to_dict(),
                        "agents": sessions["agent"][members].value_counts().head(3).to_dict(),
                    },
                }
            )
    by_key = {(n["layer"], n["cluster"]): n for n in nodes}
    for node in nodes:
        node["subtopics"] = [by_key[tuple(k)]["name"] for k in node["children"] if tuple(k) in by_key]
    meta = {
        "n_docs": int(labels.shape[1]),
        "n_layers": len(layers),
        "layer_sizes": [len(model.topic_names_[l]) for l in range(len(layers))],
        "objects": "CloudTrail sessions: one source address and user agent, no gap over 30 minutes, at least 3 calls",
        "embedding_model": EMBEDDING_MODEL,
        "llm": llm_model,
        "ablate_explanations": ABLATE,
        "corpus": "flaws.cloud CloudTrail logs (Summit Route, anonymized, 1.94M events, 2017-2020)",
        "date": time.strftime("%Y-%m-%d"),
        "name_problems": [[n["layer"], n["cluster"], n["raw_name"], n["problems"]] for n in nodes if n["problems"]],
    }
    DATA.mkdir(exist_ok=True)
    (DATA / f"{prefix}_topics.json").write_text(json.dumps({"meta": meta, "nodes": nodes}, indent=1))
    np.savez_compressed(
        DATA / f"{prefix}_toponymy.npz",
        coords=coords.astype(np.float32),
        labels=labels,
        excerpt=sessions["text"].to_numpy().astype(str),
        who=sessions["who"].to_numpy().astype(str),
        top_call=sessions["top_call"].to_numpy().astype(str),
        top_error=sessions["top_error"].to_numpy().astype(str),
        agent=sessions["agent"].to_numpy().astype(str),
        n_events=sessions["n_events"].to_numpy(),
        error_share=sessions["error_share"].to_numpy(),
    )
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", default=LLM_MODEL, help="Cohere model, or timc/<model> for the TIMC gateway, that writes the names and summaries")
    parser.add_argument("--prefix", default="cyber", help="output files data/{prefix}_topics.json and data/{prefix}_toponymy.npz")
    parser.add_argument("--ablate", choices=["parents", "all"], help="parents: hide child explanations from parent prompts; all: also stop requesting them")
    args = parser.parse_args()
    if args.ablate:
        import explanation_ablation

        ABLATE = args.ablate
        explanation_ablation.install(args.ablate)
    started = time.time()
    sessions = pd.read_parquet(CACHE / "sessions.parquet")
    vectors = np.load(CACHE / "session_text.npy")
    coords = np.load(CACHE / "session_layouts.npz")[LAYOUT_KEY].astype(np.float32)
    model = fit(sessions["text"].tolist(), vectors, coords, args.llm)
    meta = export(model, sessions, coords, args.prefix, args.llm)
    print(json.dumps(meta), f"| {time.time() - started:.0f}s")
