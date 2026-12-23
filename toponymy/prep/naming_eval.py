"""One naming-quality battery for the three datasets in the deck: 20 Newsgroups, CloudTrail sessions, SSH honeypots.

For each dataset's fitted topics (the names shown in the deck):
  decoys    blind four-way test: given a topic's name (or name and summary, or as a ceiling five of its
            exemplars), an LLM picks which of four
            groups of held-out documents belongs to it. Decoys are three random topics in the layer, the
            three nearest topics under a different parent, or the three nearest siblings. Chance is 25%.
  labels    where the data carry independent labels (20NG newsgroups, honeypot LogPrecis tactics):
            neighbour agreement in the embedding, and per-layer cluster homogeneity and AMI.

20 Newsgroups calibrates the numbers: a familiar corpus whose topics people judge as well named.

Run from prep/:  .venv/bin/python naming_eval.py [--judge MODEL] [20ng|cloudtrail|cloudtrail_plus|honeypot ...]
The default judge is Cohere command-a (COHERE_API_KEY); --judge command-... uses that Cohere model; --judge gpt-... uses
OpenAI (OPENAI_API_KEY); --judge jev-... uses TypeSafe's Jev (TYPESAFE_API_KEY), asked as a Choice over the four groups,
keeping its probabilities. cloudtrail_plus is CloudTrail with the same clusters named by Command A+.
Writes out/naming_eval_{dataset}[_{judge}].json and out/naming_eval_summary[_{judge}].json.
"""

from paths import FITS
import argparse
import asyncio
import json
import os
import random
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from honeypot_decoy_view import distinctive
from honeypot_naming_tests import decoy_plan
from stats_prompt_test import Cache, chat, parse_json

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
OUT = HERE / "out"
SHOW_CHARS = 300
SAMPLE = 5
SEED = 0
SYSTEMS = {
    "20ng": "You match topic descriptions to groups of Usenet posts from the 20 Newsgroups collection (early 1990s). Each post is shown as a short excerpt.",
    "cloudtrail": "You match topic descriptions to groups of AWS CloudTrail activity sessions from the flaws.cloud security training site. Each session is summarised in one line.",
    "honeypot": (
        "You match topic descriptions to groups of SSH honeypot sessions. Each session lists the attacker's distinctive shell commands, "
        "separated by ' ; '; <R>, <IP> and <N> stand for random names, IP addresses and numbers."
    ),
}
SYSTEMS["cloudtrail_plus"] = SYSTEMS["cloudtrail"]
FIT = FITS


def load_fit(stem):
    """A fit in out/fits (e.g. cloudtrail06_counts) as nodes; parents are the majority topic one layer up."""
    layers = json.loads((FIT / f"{stem}_topics.json").read_text())["layers"]
    labels = np.load(FIT / f"{stem}_map.npz")["labels"]
    nodes = []
    for l, layer in enumerate(layers):
        for c, name in enumerate(layer["names"]):
            members = labels[l] == c
            parent = None
            if l + 1 < len(layers):
                up = labels[l + 1][members]
                parent = [l + 1, int(np.bincount(up[up >= 0]).argmax())] if (up >= 0).any() else None
            exemplars = layer.get("exemplars", [[]] * len(layer["names"]))[c]
            nodes.append({"layer": l, "cluster": c, "name": name, "summary": layer["summaries"][c], "parent": parent, "exemplar_indices": exemplars})
    return nodes, labels


def load(name):
    """Topics keyed by (layer, cluster), label layers, embedding vectors, shown texts, optional external labels."""
    if name == "20ng":
        topics = json.loads((DATA / "20ng_topics.json").read_text())["nodes"]
        arrays = np.load(DATA / "20ng_toponymy.npz")
        with zipfile.ZipFile(HERE / "cache" / "20ng_topicmodel.tm.zip") as z, z.open("embedding_vectors.npy") as f:
            vectors = np.load(f)
        texts, external = arrays["excerpt"], arrays["newsgroup"]
    elif name in ("cloudtrail", "cloudtrail_plus"):
        # cloudtrail_plus: the same sessions and clusters, named by Command A+ (fit_cyber.py --prefix cyber_plus)
        prefix = "cyber" if name == "cloudtrail" else "cyber_plus"
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())["nodes"]
        arrays = np.load(DATA / f"{prefix}_toponymy.npz")
        vectors = np.load(HERE / "cache" / "flaws" / "session_text.npy")
        texts, external = arrays["excerpt"], None
    elif name.startswith("cloudtrail06_"):
        # UMAP 0.6 fits (fit_cloudtrail_06.py); decoys chosen in the shared sentence vectors, so neither map is favoured
        topics, labels = load_fit(name)
        vectors = np.load(FIT / "cloudtrail_vectors.npy")
        texts, external = pd.read_parquet(FIT / "cloudtrail_sessions.parquet")["text"].to_numpy(), None
        nodes = {(n["layer"], n["cluster"]): n for n in topics}
        return nodes, labels, vectors, np.array([str(t)[:SHOW_CHARS] for t in texts]), external
    elif name == "honeypot":
        topics = json.loads((DATA / "honeypot_topics.json").read_text())["nodes"]
        arrays = np.load(DATA / "honeypot_toponymy.npz")
        vectors = np.load(HERE / "cache" / "cyberlab" / "honeypot_text_vectors.npy")
        sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
        # most sessions open with the same recon commands, so show what tells them apart
        texts, external = distinctive(sample["template"]).to_numpy(), sample["fingerprint"].to_numpy()
    else:
        raise ValueError(name)
    nodes = {(n["layer"], n["cluster"]): n for n in topics}
    labels = arrays["labels"]
    assert len(vectors) == labels.shape[1] == len(texts)
    return nodes, labels, vectors, np.array([str(t)[:SHOW_CHARS] for t in texts]), external


class Pace:
    """Start calls at least `seconds` apart, for models with a per-minute request limit."""

    def __init__(self, seconds):
        self.seconds, self.next, self.lock = seconds, 0.0, asyncio.Lock()

    async def wait(self):
        async with self.lock:
            now = asyncio.get_running_loop().time()
            await asyncio.sleep(max(0.0, self.next - now))
            self.next = max(now, self.next) + self.seconds


def judge_prompt(description, groups, letters):
    parts = [f"Topic description:\n{description}\n", "Which group does this description best describe?\n"]
    for letter, docs in zip(letters, groups):
        parts.append(f"Group {letter}:")
        parts.extend(f"  - {d}" for d in docs)
        parts.append("")
    parts.append(f'Answer with one of {", ".join(letters)} as {{"choice": "<letter>"}}.')
    return "\n".join(parts)


async def judge(ask, cache, key, system, user, letters):
    if key in cache.rows:
        return cache.rows[key]
    text = await ask(system + ' Reply only with JSON of the form {"choice": "<letter>"}.', user)
    choice = str(parse_json(text).get("choice", "")).strip().upper()[:1]
    row = {"key": key, "choice": choice if choice in letters else "", "raw": text}
    cache.add(row)
    return row


def make_judge(model):
    """An async (cache, key, system, description, groups, letters) -> row judge, and a close function."""
    if model and model.startswith("jev"):
        return make_jev(model)
    sem = asyncio.Semaphore(16)

    async def nothing():
        pass

    if model is None or model.startswith("command"):
        import cohere

        client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
        if model and "plus" in model:
            # a thinking model allowed about 20 requests a minute: cap the reasoning, leave room for the answer, pace the calls
            pace = Pace(3.2)

            async def ask(system, user):
                await pace.wait()
                return await chat(client, sem, system, user, temperature=0.0, max_tokens=1024, model=model,
                                  thinking=cohere.Thinking(type="enabled", token_budget=512))
        else:
            ask = lambda system, user: chat(client, sem, system, user, temperature=0.0, max_tokens=50, **({"model": model} if model else {}))
        return lambda cache, key, system, description, groups, letters: judge(ask, cache, key, system, judge_prompt(description, groups, letters), letters), nothing

    import openai

    client = openai.AsyncOpenAI()

    async def ask(system, user):
        async with sem:
            for attempt in range(6):
                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                        response_format={"type": "json_object"},
                        reasoning_effort="low",
                        max_completion_tokens=4000,
                    )
                    return response.choices[0].message.content or ""
                except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError):
                    await asyncio.sleep(2**attempt + random.random())
            raise RuntimeError("OpenAI kept failing")

    return lambda cache, key, system, description, groups, letters: judge(ask, cache, key, system, judge_prompt(description, groups, letters), letters), nothing


def make_jev(model):
    from typesafe_sdk import AsyncTypeSafeClient, Choice, TypeSafeError, TypeSafeRateLimitError

    client = AsyncTypeSafeClient(model=model)
    sem = asyncio.Semaphore(8)

    async def run(cache, key, system, description, groups, letters):
        if key in cache.rows:
            return cache.rows[key]
        question = Choice(
            instructions=f"{system} Which group of documents does `topic description` best describe?",
            criteria={f"Group {letter}": "\n".join(f"- {d}" for d in docs) for letter, docs in zip(letters, groups)},
        )
        async with sem:
            for attempt in range(6):
                try:
                    response = await client.system_one(state={"topic description": description}, questions={"group": question}, model=model)
                    break
                except TypeSafeRateLimitError:
                    await asyncio.sleep(2**attempt + random.random())
                except TypeSafeError as error:
                    print(f"{key}: {type(error).__name__}: {str(error)[:150]}", flush=True)
                    return None
            else:
                print(f"{key}: still rate limited", flush=True)
                return None
        answer = response.choices["group"]
        probabilities = {k.removeprefix("Group "): v for k, v in answer.probabilities.items()}
        row = {"key": key, "choice": max(probabilities, key=probabilities.get), "probabilities": probabilities,
               "confidence": answer.confidence, "model": response.model, "input_tokens": response.usage.input_tokens}
        cache.add(row)
        return row

    return run, client.aclose


def label_checks(labels, vectors, external):
    from pynndescent import NNDescent
    from sklearn.metrics import adjusted_mutual_info_score, homogeneity_score

    ids = NNDescent(vectors, metric="cosine", n_neighbors=11).neighbor_graph[0][:, 1:]
    out = {
        "neighbour_agreement@10": round(float((external[ids] == external[:, None]).mean()), 3),
        "chance": round(float((pd.Series(external).value_counts(normalize=True) ** 2).sum()), 3),
        "layers": [],
    }
    for layer in labels:
        clustered = layer >= 0
        out["layers"].append({
            "clusters": int(layer.max() + 1),
            "unclustered": round(float(1 - clustered.mean()), 3),
            "homogeneity": round(float(homogeneity_score(external[clustered], layer[clustered])), 3),
            "ami": round(float(adjusted_mutual_info_score(external[clustered], layer[clustered])), 3),
        })
    return out


async def evaluate(name, ask, suffix):
    nodes, labels, vectors, texts, external = load(name)
    plan = decoy_plan(nodes, labels, vectors, np.random.default_rng(SEED))
    cache = Cache(OUT / f"naming_eval_{name}{suffix}.jsonl")
    letters = "ABCD"
    rows, jobs = [], []
    for p in plan:
        key = p["topic"]
        node = nodes[key]
        groups = [[texts[i] for i in p["groups"][j]] for j in p["order"]]
        answer = letters[int(np.flatnonzero(p["order"] == 0)[0])]
        # ceiling: the topic's own exemplars (never in the groups) stand in for its name
        examples = "Example documents from this topic:\n" + "\n".join(f"  - {texts[i]}" for i in node["exemplar_indices"][:SAMPLE])
        modes = (("name", node["name"]), ("name+summary", f"{node['name']}\n{node['summary']}"), ("exemplars", examples))
        for mode, text in modes if node["exemplar_indices"] else modes[:2]:
            jkey = f"{mode}|{key[0]}-{key[1]}|{p['kind']}|{p['trial']}"
            rows.append({"mode": mode, "layer": key[0], "topic": str(key), "kind": p["kind"], "key": jkey, "answer": answer})
            jobs.append(ask(cache, jkey, SYSTEMS[name.split("06_")[0] if name.startswith("cloudtrail06_") else name], text, groups, letters))
    await asyncio.gather(*jobs)

    frame = pd.DataFrame(rows)
    frame = frame[frame["key"].isin(cache.rows)]
    frame["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    per_topic = frame.groupby(["mode", "kind", "layer", "topic"])["correct"].mean().reset_index()
    names = pd.Series([n["name"] for n in nodes.values()])
    result = {
        "topics": len(nodes),
        "layer_sizes": [int(l.max() + 1) for l in labels],
        "duplicate_names": int(names.duplicated(keep=False).sum()),
        "decoys": {
            f"{mode}|{kind}|layer {layer}": {"accuracy": round(float(g["correct"].mean()), 3), "topics": len(g)}
            for (mode, kind, layer), g in per_topic.groupby(["mode", "kind", "layer"])
        },
        "decoys_all_layers": {
            f"{mode}|{kind}": round(float(g["correct"].mean()), 3) for (mode, kind), g in per_topic.groupby(["mode", "kind"])
        },
    }
    if external is not None:
        result["labels"] = label_checks(labels, vectors, external)
    (OUT / f"naming_eval_{name}{suffix}.json").write_text(json.dumps(result, indent=1))
    return result


async def main(names, model):
    ask, close = make_judge(model)
    suffix = f"_{model}" if model else ""
    summary_path = OUT / f"naming_eval_summary{suffix}.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for name in names:
        result = await evaluate(name, ask, suffix)
        summary[name] = {k: v for k, v in result.items() if k != "decoys"}
        print(name, json.dumps(summary[name]), flush=True)
    summary_path.write_text(json.dumps(summary, indent=1))
    await close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("datasets", nargs="*", default=["20ng", "cloudtrail", "honeypot"])
    parser.add_argument("--judge", default=None, help="Cohere (command-...), OpenAI or Jev (jev-...) model id; default is Cohere command-a")
    args = parser.parse_args()
    asyncio.run(main(args.datasets, args.judge))
