"""Phase-1 topic-description games on a UN fit (default fl16 from un_exemplar_eval's sweep).

forward   A held-out passage, K candidate topics (one true). Descriptors: name, name+summary, keyphrases, 3 raw exemplars.
          Decoys: local (nearest by centroid), sibling (same parent first), global (random). K=8 on every layer, K=16 on layers 0-1.
reverse   One topic, eight passages (one true member, seven from other topics, local or global); pick the member.
routing   A passage descends the topic tree from the root: at each node choose among its children. Per-level accuracy
          is conditional on the earlier levels being right; end-to-end needs every level right.

Held-out passages exclude the fit's exemplars and are fixed per topic, so every descriptor and decoy kind sees the same ones.
Judge replies are cached by prompt in out/un_games/cache_<model>.jsonl, so reruns and added games only pay for new prompts.

Usage: python un_games.py [--fit fl16] [--model claude-haiku-5-5] [--games forward reverse routing] [--limit-topics N]
"""

import argparse
import hashlib
import json
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import litellm
import numpy as np
import pandas as pd

from agent_exp import completion_kwargs

HERE = Path(__file__).resolve().parent
SWEEP = HERE / "out" / "un_exemplars"
OUT = HERE / "out" / "un_games"
PARQUET = HERE / "cache" / "un" / "ungdc-all-chunked.parquet"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DESCRIPTORS = ["name", "name+summary", "keyphrases", "exemplars"]
DOCS = {0: 2, 1: 3, 2: 6, 3: 12}  # held-out passages per topic; upper layers have few topics, so more per topic
HEADER = "UN General Debate speech (1970-2015)"


def parse(text):
    text = text.strip()
    match = re.match(r"\W*\(?([A-Z])\)?(?:[.:)\s]*$|[.:)])", text) or re.search(r"\b(?:answer|letter)\s*(?:is)?\s*:?\s*\**([A-Z])\b", text, re.I)
    return match.group(1) if match else None


class Judge:
    def __init__(self, model):
        self.model = model
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / f"cache_{model}.jsonl"
        self.lock = threading.Lock()
        self.errors = {}
        self.cache = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                row = json.loads(line)
                self.cache[row["k"]] = row["v"]

    def ask(self, text, tokens=16):
        kwargs = completion_kwargs(self.model) | {"max_tokens": tokens}  # this gateway only accepts temperature=1
        for attempt in range(6):
            try:
                return litellm.completion(messages=[{"role": "user", "content": text}], **kwargs).choices[0].message.content or ""
            except Exception as exc:
                self.errors[type(exc).__name__] = self.errors.get(type(exc).__name__, 0) + 1
                time.sleep(min(2**attempt, 30) + random.random())
        return None

    def __call__(self, prompt):
        key = hashlib.sha1(prompt.encode()).hexdigest()
        if key in self.cache:
            return self.cache[key]
        reply = self.ask(prompt)
        if reply is None:
            return ""
        if parse(reply) is None:
            retry = self.ask(prompt + "\n\nReply with the single letter only, nothing else.")
            reply = retry if retry and parse(retry) else reply
        with self.lock:
            self.cache[key] = reply[:30]
            with self.path.open("a") as fh:
                fh.write(json.dumps({"k": key, "v": reply[:30]}) + "\n")
        return reply


class Fit:
    def __init__(self, name, limit=None, pool_with=()):
        blob = json.loads((SWEEP / name / "un_topics.json").read_text())
        self.name = name
        self.nodes = {(n["layer"], n["cluster"]): n for n in blob["nodes"]}
        self.avoid = {k: set(n["exemplar_indices"]) for k, n in self.nodes.items()}  # held-out passages never come from these
        for other in pool_with:
            for n in json.loads((SWEEP / other / "un_topics.json").read_text())["nodes"]:
                self.avoid[(n["layer"], n["cluster"])] |= set(n["exemplar_indices"])
        npz = np.load(SWEEP / name / "un_toponymy.npz")
        self.labels, self.excerpt = npz["labels"], npz["excerpt"]
        self.E = np.stack(pd.read_parquet(PARQUET, columns=["embedding"])["embedding"].to_numpy()).astype(np.float32)
        self.cent = {}
        for key in self.nodes:
            c = self.E[self.labels[key[0]] == key[1]].mean(axis=0)
            self.cent[key] = c / np.linalg.norm(c)
        self.keys = {l: sorted(k for k in self.nodes if k[0] == l) for l in range(self.labels.shape[0])}
        self.top = self.labels.shape[0] - 1
        if limit:
            self.keys = {l: v[:limit] for l, v in self.keys.items()}
        self.parent = {k: tuple(n["parent"]) if n["parent"] and tuple(n["parent"]) in self.nodes else None for k, n in self.nodes.items()}  # the tree's synthetic root is not a topic

    def under_top(self, key):
        while self.parent[key]:
            key = self.parent[key]
        return key[0] == self.top

    def holdout(self, key):
        """Fixed held-out passages for a topic, never an exemplar of this fit."""
        pool = np.setdiff1d(np.flatnonzero(self.labels[key[0]] == key[1]), list(self.avoid[key]))
        rng = random.Random(f"{key}")
        return [int(i) for i in rng.sample(list(pool), min(DOCS[key[0]], len(pool)))]

    def describe(self, key, mode):
        n = self.nodes[key]
        if mode == "name":
            return n["name"]
        if mode == "name+summary":
            return f"{n['name']}: {n['summary']}"
        if mode == "keyphrases":
            return "Keywords: " + ", ".join(n["keyphrases"][:8])
        return "Example passages:\n" + "\n".join(f"   - {self.excerpt[i]}" for i in n["exemplar_indices"][:3])

    def decoys(self, key, kind, k, rng):
        others = [q for q in self.nodes if q[0] == key[0] and q != key]
        ranked = sorted(others, key=lambda q: -float(self.cent[key] @ self.cent[q]))
        n = min(k - 1, len(others))
        if kind == "global":
            return rng.sample(others, n)
        if kind == "sibling" and self.parent[key]:
            sibs = [q for q in ranked if self.parent[q] == self.parent[key]]
            return (sibs + [q for q in ranked if q not in sibs])[:n]
        return ranked[:n]


def forward_items(fit, layers=None, kinds=None, ks=(8, 16)):
    items = []
    for k, k_layers in [(8, [0, 1, 2, 3]), (16, [0, 1])]:
        if k not in ks:
            continue
        for layer in k_layers:
            if layers is not None and layer not in layers:
                continue
            layer_kinds = ["local"] if layer == 3 else ["local", "sibling", "global"]  # layer 3 has seven topics, so every decoy set is the same
            for key in fit.keys[layer]:
                for kind in layer_kinds:
                    if kinds is not None and kind not in kinds:
                        continue
                    for doc in fit.holdout(key):
                        rng = random.Random(f"{key}{kind}{doc}{k}")
                        options = [key, *fit.decoys(key, kind, k, rng)]
                        rng.shuffle(options)
                        items.append({"game": "forward", "k": k, "layer": layer, "topic": key, "kind": kind, "doc": doc, "options": options, "answer": LETTERS[options.index(key)]})
    return items


def forward_prompt(fit, item, mode):
    lines = [f"{LETTERS[i]}. {fit.describe(key, mode)}" for i, key in enumerate(item["options"])]
    return (
        f"Below is one passage from a {HEADER}. It came from exactly one of the {len(lines)} topics listed. Which topic?\n\n"
        "Topics:\n" + "\n".join(lines) + f"\n\nPassage:\n{fit.excerpt[item['doc']]}\n\nAnswer with the single letter only."
    )


def reverse_items(fit):
    items = []
    for layer in [0, 1, 2, 3]:
        kinds = ["local"] if layer == 3 else ["local", "global"]
        for key in fit.keys[layer]:
            for kind in kinds:
                for doc in fit.holdout(key):
                    rng = random.Random(f"rev{key}{kind}{doc}")
                    others = fit.decoys(key, kind, 8, rng)
                    taken, passages = {doc}, []
                    while len(passages) < 7:
                        other = others[len(passages) % len(others)]
                        members = np.flatnonzero(fit.labels[other[0]] == other[1])
                        pick = int(rng.choice(list(members)))
                        if pick not in taken:
                            taken.add(pick)
                            passages.append(pick)
                    options = [doc, *passages]
                    rng.shuffle(options)
                    items.append({"game": "reverse", "k": 8, "layer": layer, "topic": key, "kind": kind, "doc": doc, "options": options, "answer": LETTERS[options.index(doc)]})
    return items


def reverse_prompt(fit, item, mode):
    lines = [f"{LETTERS[i]}. {fit.excerpt[d]}" for i, d in enumerate(item["options"])]
    return (
        f"Here is a topic from a corpus of {HEADER} passages.\n\nTopic: {fit.describe(item['topic'], mode)}\n\n"
        "Exactly one of the following eight passages belongs to this topic. Which one?\n\n" + "\n\n".join(lines) + "\n\nAnswer with the single letter only."
    )


def route(fit, judge, doc, mode):
    """Descend from the root; return one record per level actually judged."""
    path = [(0, int(fit.labels[0][doc]))]
    while fit.parent[path[-1]]:
        path.append(fit.parent[path[-1]])
    on_path = set(path)
    rng = random.Random(f"route{doc}")
    roots = sorted(k for k in fit.nodes if k[0] == fit.top)
    current, depth, records = None, 0, []
    while True:
        options = roots if current is None else [tuple(c) for c in fit.nodes[current]["children"]]
        if not options:
            break
        if len(options) == 1:
            current = options[0]
            continue
        options = sorted(options)
        rng.shuffle(options)
        where = "Pick the broad theme it falls under." if current is None else f'It falls under the topic "{fit.nodes[current]["name"]}". Pick the subtopic it belongs to.'
        lines = [f"{LETTERS[i]}. {fit.describe(key, mode)}" for i, key in enumerate(options)]
        prompt = (
            f"Below is one passage from a {HEADER}, being sorted into a topic hierarchy. {where}\n\nChoices:\n" + "\n".join(lines)
            + f"\n\nPassage:\n{fit.excerpt[doc]}\n\nAnswer with the single letter only."
        )
        letter = parse(judge(prompt))
        chosen = options[LETTERS.index(letter)] if letter and LETTERS.index(letter) < len(options) else None
        right = chosen in on_path
        records.append({"depth": depth, "n_options": len(options), "correct": bool(right)})
        if not right:
            break
        current, depth = chosen, depth + 1
    return records


def bootstrap(topic_sums, rng, n=1000):
    """95% interval for accuracy, resampling topics: topic_sums maps topic -> (hits, count)."""
    arr = np.array(list(topic_sums.values()), dtype=float)
    if len(arr) < 2:
        return None
    idx = [np.array([rng.randrange(len(arr)) for _ in arr]) for _ in range(n)]
    means = [arr[i, 0].sum() / max(arr[i, 1].sum(), 1) for i in idx]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(rows, by):
    table = {}
    for r in rows:
        key = tuple(r[b] for b in by)
        slot = table.setdefault(key, {}).setdefault(str(r["topic"]), [0, 0])
        slot[0] += r["correct"]
        slot[1] += 1
    out = []
    for key, topics in sorted(table.items(), key=lambda kv: str(kv[0])):
        hits = sum(v[0] for v in topics.values())
        count = sum(v[1] for v in topics.values())
        out.append(dict(zip(by, key)) | {"acc": hits / count, "n": count, "ci95": bootstrap({t: tuple(v) for t, v in topics.items()}, random.Random(0))})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", default="fl16")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--games", nargs="+", default=["forward", "reverse", "routing"])
    parser.add_argument("--limit-topics", type=int)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--layers", type=int, nargs="+", help="forward game: only these layers")
    parser.add_argument("--kinds", nargs="+", help="forward game: only these decoy kinds (local sibling global)")
    parser.add_argument("--ks", type=int, nargs="+", default=[8, 16])
    parser.add_argument("--descriptors", nargs="+", default=DESCRIPTORS)
    parser.add_argument("--docs-upper", type=int, help="held-out passages per topic on layers 2 and 3 (default 6 and 12)")
    parser.add_argument("--pool-fits", nargs="*", default=(), help="also keep these fits' exemplars out of the held-out passages, so the fits share test items")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    if args.docs_upper:
        DOCS.update({2: args.docs_upper, 3: args.docs_upper})

    fit = Fit(args.fit, args.limit_topics, args.pool_fits)
    judge = Judge(args.model)
    rows = []

    def run_items(items, prompter, modes):
        jobs = [(item, mode) for item in items for mode in modes]
        with ThreadPoolExecutor(args.workers) as pool:
            replies = list(pool.map(lambda j: judge(prompter(fit, j[0], j[1])), jobs))
        for (item, mode), reply in zip(jobs, replies):
            letter = parse(reply)
            rows.append({k: item[k] for k in ("game", "k", "layer", "kind")} | {"topic": list(item["topic"]), "descriptor": mode, "correct": letter == item["answer"], "unparsed": letter is None, "chance": 1 / len(item["options"])})

    if "forward" in args.games:
        run_items(forward_items(fit, args.layers, args.kinds, args.ks), forward_prompt, args.descriptors)
    if "reverse" in args.games:
        run_items(reverse_items(fit), reverse_prompt, ["name", "name+summary"])
    if "routing" in args.games:
        docs = [(key, doc) for key in fit.keys[0] if fit.under_top(key) for doc in fit.holdout(key)[:2]]
        for mode in ["name", "name+summary"]:
            with ThreadPoolExecutor(args.workers) as pool:
                paths = list(pool.map(lambda kd: route(fit, judge, kd[1], mode), docs))
            for (key, doc), steps in zip(docs, paths):
                for s in steps:
                    rows.append({"game": "routing", "k": s["n_options"], "layer": s["depth"], "kind": "tree", "topic": list(key), "descriptor": mode, "correct": s["correct"], "unparsed": False, "chance": 1 / s["n_options"]})
                rows.append({"game": "routing_end", "k": 0, "layer": -1, "kind": "tree", "topic": list(key), "descriptor": mode, "correct": bool(steps) and all(s["correct"] for s in steps) and True, "unparsed": False, "chance": float(np.prod([1 / s["n_options"] for s in steps])) if steps else 1.0})

    tag = f"{args.fit}_{args.model}".replace("/", "_").replace("..", "") + (f"_limit{args.limit_topics}" if args.limit_topics else "") + (f"_{args.tag}" if args.tag else "")
    (OUT / f"rows_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {
        "fit": args.fit, "model": args.model, "n_rows": len(rows),
        "overall": summarise(rows, ["game", "k", "descriptor", "kind"]),
        "by_layer": summarise(rows, ["game", "k", "descriptor", "kind", "layer"]),
        "unparsed": sum(r["unparsed"] for r in rows),
    }
    (OUT / f"summary_{tag}.json").write_text(json.dumps(summary, indent=1))
    df = pd.DataFrame(summary["overall"])
    print(df.assign(acc=df["acc"].round(3)).drop(columns="ci95").to_string(index=False))
    print("unparsed:", summary["unparsed"], "of", len(rows), "| API errors:", judge.errors)


if __name__ == "__main__":
    main()
