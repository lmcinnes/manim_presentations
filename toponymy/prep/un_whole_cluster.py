"""Whole-cluster naming: hand a language model every passage in a topic and ask for a name and summary.

The baseline Toponymy is meant to beat on cost: Toponymy sends a few chosen exemplars, keyphrases and subtopic names.
Every topic of the UN fit (all four layers) is named from all of its passages except a fixed held-out set, the same
passages the judge games test on (un_games.Fit.holdout, pooled over the compared fits so every arm gets identical
items). Output: out/un_whole/<model>/un_topics.json (the fl16 fit with names and summaries replaced) plus the fit's
npz, so un_games.py and un_metadata_game.py can score it with --fit ../un_whole/<model>.

Usage: python un_whole_cluster.py --model claude-haiku-5-5 [--dry-run] [--workers 8]
"""

import argparse
import json
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import litellm
import numpy as np
import pandas as pd

import un_games
from agent_exp import completion_kwargs, cost_usd

HERE = Path(__file__).resolve().parent
BASE = "fl16"  # Toponymy fit (Sonnet namer, facility location, 16 exemplars) whose clustering every arm shares
COMPARED = ["../un_namers/haiku16", "../un_whole/claude-sonnet-5", "../un_whole/claude-haiku-5-5"]
DOCS = {0: 2, 1: 3, 2: 30, 3: 30}  # held-out passages per topic, by layer (as in the namer comparison)
OUT = HERE / "out" / "un_whole"
CONTEXT = 1_000_000
TOKENIZER_MARGIN = 1.15  # Claude's tokenizer counts above cl100k; prompts past CONTEXT / margin are recorded, not sent
INSTRUCTIONS = (
    "You are naming topics in a collection of {total:,} passages from UN General Debate speeches (1970 to 2015). "
    "Below are all {n:,} passages in one group of that collection.\n\n"
    "Give the group a concise name (2 to 6 words) that says what distinguishes it from the rest of the collection, "
    "and a summary of 2 to 3 sentences describing what the passages are about."
)
ANSWER = 'Reply with JSON only, in this form: {"name": "...", "summary": "..."}'


def held_out_fit():
    """The base fit with held-out passages pooled over every compared fit (their exemplars are never test items)."""
    un_games.DOCS.update(DOCS)
    pool = [p for p in COMPARED if (un_games.SWEEP / p / "un_topics.json").exists()]
    return un_games.Fit(BASE, pool_with=pool)


def prompts(fit, text):
    held = {doc for key in fit.nodes for doc in fit.holdout(key)}
    out = {}
    for key in sorted(fit.nodes):
        members = [int(i) for i in np.flatnonzero(fit.labels[key[0]] == key[1]) if int(i) not in held]
        random.Random(f"whole{key}").shuffle(members)
        body = "\n".join(f"- {text[i]}" for i in members)
        out[key] = (
            INSTRUCTIONS.format(total=len(text), n=len(members)) + "\n\n" + ANSWER + "\n\n<PASSAGES>\n" + body + "\n</PASSAGES>\n\n"
            + INSTRUCTIONS.format(total=len(text), n=len(members)).split("\n\n")[1] + "\n" + ANSWER
        )
    return out, held


def parse(reply):
    match = re.search(r"\{.*\}", reply or "", re.S)
    if match:
        try:
            data = json.loads(match.group(0))
            if data.get("name"):
                return str(data["name"]).strip(), str(data.get("summary", "")).strip()
        except json.JSONDecodeError:
            pass
    name = re.search(r'"name"\s*:\s*"([^"]+)"', reply or "")
    summary = re.search(r'"summary"\s*:\s*"([^"]+)"', reply or "")
    return (name.group(1).strip() if name else ""), (summary.group(1).strip() if summary else "")


def name_one(model, prompt):
    kwargs = completion_kwargs(model) | {"max_tokens": 600, "timeout": 900}
    for attempt in range(4):
        try:
            started = time.time()
            response = litellm.completion(messages=[{"role": "user", "content": prompt}], **kwargs)
            reply = response.choices[0].message.content or ""
            usage = response.usage
            name, summary = parse(reply)
            if name:
                return {"name": name, "summary": summary, "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                        "cost_usd": cost_usd(model, usage.prompt_tokens, usage.completion_tokens), "seconds": round(time.time() - started, 1), "error": None}
            error = f"unparsed: {reply[:120]!r}"
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {str(exc)[:160]}"
        time.sleep(65 if "RateLimit" in error else 5 * (attempt + 1))
    return {"name": "", "summary": "", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "seconds": 0, "error": error}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dry-run", action="store_true", help="count tokens and estimate cost; no model calls")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retry", action="store_true", help="re-send only the topics whose earlier call failed (not the ones that don't fit)")
    args = parser.parse_args()

    fit = held_out_fit()
    text = pd.read_parquet(un_games.PARQUET, columns=["chunk_text"])["chunk_text"].str.strip().tolist()
    asks, held = prompts(fit, text)
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    sizes = {key: len(enc.encode(p, disallowed_special=())) for key, p in asks.items()}
    by_layer = {layer: sum(v for k, v in sizes.items() if k[0] == layer) for layer in sorted({k[0] for k in sizes})}
    estimate = sum(cost_usd(args.model, n, 150) for n in sizes.values())
    print(f"{len(asks)} topics, {len(held)} held-out passages excluded; approx input tokens by layer {by_layer}; "
          f"largest prompt {max(sizes.values()):,}; estimated cost for {args.model}: ${estimate:.2f} (cl100k count, Claude's tokenizer runs higher)")
    if args.dry_run:
        return

    too_big = {k for k, v in sizes.items() if v * TOKENIZER_MARGIN > CONTEXT}
    keys = sorted((k for k in asks if k not in too_big), key=lambda k: -sizes[k])  # biggest first, so the slow calls start early
    earlier = {}
    if args.retry:  # keep successful names; the gateway caps tokens per minute, so retries go out a few at a time
        for line in (OUT / args.model / "naming_calls.jsonl").read_text().splitlines():
            row = json.loads(line)
            earlier[(row["layer"], row["cluster"])] = {k: v for k, v in row.items() if k not in ("layer", "cluster", "approx_tokens")}
        keys = [k for k in keys if earlier[k]["error"]]
        print(f"retrying {len(keys)} failed topics", flush=True)
    print(f"{len(too_big)} topics do not fit a {CONTEXT:,}-token context and are recorded, not sent: {sorted(too_big)}", flush=True)
    with ThreadPoolExecutor(args.workers) as pool:
        results = dict(zip(keys, pool.map(lambda k: name_one(args.model, asks[k]), keys)))
    results = {**{k: v for k, v in earlier.items() if k not in results}, **results}
    for k in too_big:
        results[k] = {"name": "", "summary": "", "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "seconds": 0, "error": "does not fit context"}

    dest = OUT / args.model
    dest.mkdir(parents=True, exist_ok=True)
    blob = json.loads((un_games.SWEEP / BASE / "un_topics.json").read_text())
    for node in blob["nodes"]:
        r = results[(node["layer"], node["cluster"])]
        node.update({"name": r["name"], "raw_name": r["name"], "summary": r["summary"], "explanation": ""})
    blob["meta"].update({"llm": f"timc/{args.model}", "exemplar_method": "whole cluster (all passages except held-out)", "n_exemplars": None,
                         "date": time.strftime("%Y-%m-%d"), "summaries_present": sum(bool(r["summary"]) for r in results.values())})
    (dest / "un_topics.json").write_text(json.dumps(blob, indent=1))
    shutil.copy(un_games.SWEEP / BASE / "un_toponymy.npz", dest / "un_toponymy.npz")
    rows = [{"layer": k[0], "cluster": k[1], "approx_tokens": sizes[k], **v} for k, v in results.items()]
    (dest / "naming_calls.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    failed = [r for r in rows if r["error"]]
    print(f"named {len(rows) - len(failed)}/{len(rows)}; cost ${sum(r['cost_usd'] for r in rows):.2f}; "
          f"input tokens {sum(r['prompt_tokens'] for r in rows):,}; failures {[(r['layer'], r['cluster'], r['error']) for r in failed][:5]}")


if __name__ == "__main__":
    main()
