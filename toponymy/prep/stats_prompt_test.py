"""Does adding per-topic statistics to Toponymy's naming prompt give better cyber topic names?

Same tree, same exemplars, keyphrases and subtopics, same model; the only change is a block of
statistics in the prompt. Three conditions are judged:
  T  the names and summaries from the original fit (fit_cyber.py)
  A  Toponymy's summary prompt re-run as is
  B  the same prompt plus a compact statistics block (each figure beside the parent's)
  C  B plus evidence from the raw logs that the session sentences never carried (cyber_evidence.py)

Judge: a blind discrimination test. Given a topic's name (or name and summary), pick which of four
groups of held-out sessions it describes; the other three are the most similar topics in the same
layer. Names that pick out their own cluster score higher. The judge sees the sessions two ways:
"sentences" (what the embedding saw) and "raw-log" (the sentence plus the raw-log detail), with the
same samples and order in both.

Run from prep/:  .venv/bin/python stats_prompt_test.py   (COHERE_API_KEY from the environment)
Writes out/stats_prompt_test/{stats.json, generations.jsonl, judgements.jsonl, results.json}.
"""

import asyncio
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from cyber_evidence import attach_extras, evidence_block, evidence_profile, neighbours_in_time, render_session, session_features
from cyber_sessions import MIN_EVENTS, load_events, sessionize
from fit_20ng import LLM_MODEL, NAMING_INSTRUCTIONS
from toponymy.templates import SUMMARY_KINDS, SUMMARY_PROMPT_TEMPLATES

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "flaws"
DATA = HERE.parent / "common_resources" / "data"
OUT = HERE / "out" / "stats_prompt_test"
OBJECTS = "AWS CloudTrail activity sessions (API calls from one source address and user agent)"
CORPUS = "anonymized AWS CloudTrail logs from the flaws.cloud cloud security training site, mostly attacker activity"
CONCURRENCY = 16
TRIALS = 3
CHOICES = 4
SAMPLE = 6
SEED = 0

STATS_INSTRUCTIONS = (
    "Statistics computed over every session in the group are also given, each beside the same figure for the parent group. "
    "Treat them as the strongest evidence of what the group does and what sets it apart, and use them in the analysis and summary. "
    "Do not put numbers or percentages in the topic name."
)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def session_events():
    """Events with a row index into the fitted sessions (same rule and order as cyber_sessions.py)."""
    events = sessionize(attach_extras(load_events()))
    sizes = events.groupby("session").size()
    keep = np.asarray(sizes.index[sizes >= MIN_EVENTS])
    events = events[events["session"].isin(keep)].copy()
    events["row"] = np.searchsorted(keep, events["session"].to_numpy())
    events["weight"] = 1.0 / events.groupby("row")["row"].transform("size")
    return events, len(keep)


def profile(events, sessions, rows):
    ev = events[events["row"].isin(rows)]
    s = sessions.iloc[rows]
    # weight each session equally, so a few giant sessions don't dominate the shares
    calls = ev.groupby(ev["service"] + ":" + ev["action"])["weight"].sum() / len(rows)
    failed = ev["error"] != ""
    errors = ev[failed].groupby("error")["weight"].sum() / len(rows)
    regions = ev.groupby("row")["region"].nunique()
    return {
        "sessions": len(rows),
        "calls": len(ev),
        "median_calls": float(np.median(s["n_events"])),
        "median_minutes": float(np.median(s["minutes"])),
        "source_ips": int(ev["ip"].nunique()),
        "failure": float(ev.loc[failed, "weight"].sum() / len(rows)),
        "call_share": calls.to_dict(),
        "error_share": errors.to_dict(),
        "identity_share": s["who"].value_counts(normalize=True).to_dict(),
        "agent_share": s["agent"].value_counts(normalize=True).to_dict(),
        "multi_region": float((regions > 1).mean()),
        "years": ev["time"].dt.year.value_counts(normalize=True).sort_index().to_dict(),
    }


def pct(x):
    return f"{100 * x:.0f}%" if x >= 0.01 else "<1%" if x > 0 else "0%"


def top_with_parent(own, parent, n, min_share=0.02):
    keys = [k for k, v in sorted(own.items(), key=lambda kv: -kv[1]) if v >= min_share][:n]
    return "; ".join(f"{k} {pct(own[k])} (parent {pct(parent.get(k, 0))})" for k in keys) or "none"


def stats_block(own, parent, parent_label):
    years = {int(y): v for y, v in own["years"].items()}
    span = f"{min(years)}-{max(years)}, peak {max(years, key=years.get)}" if years else "unknown"
    lines = [
        f"Statistics over all {own['sessions']:,} sessions in this group (parent = {parent_label}):",
        f"- size: {own['sessions']:,} sessions ({pct(own['sessions'] / parent['sessions'])} of parent), {own['calls']:,} API calls, from {own['source_ips']:,} source addresses",
        f"- typical session: {own['median_calls']:.0f} calls over {own['median_minutes']:.0f} minutes (parent {parent['median_calls']:.0f} calls, {parent['median_minutes']:.0f} minutes)",
        f"- share of a session's calls that failed, averaged over sessions: {pct(own['failure'])} (parent {pct(parent['failure'])})",
        f"- most common calls, average share of a session's calls: {top_with_parent(own['call_share'], parent['call_share'], 5)}",
        f"- most common errors, average share of a session's calls: {top_with_parent(own['error_share'], parent['error_share'], 3)}",
        f"- identities, share of sessions: {top_with_parent(own['identity_share'], parent['identity_share'], 3)}",
        f"- client tools, share of sessions: {top_with_parent(own['agent_share'], parent['agent_share'], 3)}",
        f"- sessions using more than one region: {pct(own['multi_region'])} (parent {pct(parent['multi_region'])})",
        f"- active: {span}",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------
def summary_kind(layer, n_layers):
    detail = np.linspace(0.0, 1.0, n_layers)[layer]
    return SUMMARY_KINDS[int(round(detail * (len(SUMMARY_KINDS) - 1)))]


def prompt(node, nodes, excerpts, n_layers, stats=None):
    kind = summary_kind(node["layer"], n_layers)
    major = [nodes[tuple(k)]["name"] for k in node["children"]]
    params = {
        "document_type": OBJECTS,
        "corpus_description": CORPUS,
        "cluster_keywords": node["keyphrases"],
        "cluster_subtopics": {"major": major, "minor": [], "misc": []},
        "cluster_sentences": [str(excerpts[i]) for i in node["exemplar_indices"]],
        "summary_kind": kind,
        "exemplar_start_delimiter": "<SESSION>\n",
        "exemplar_end_delimiter": "\n</SESSION>\n\n",
        "is_very_specific_summary": "very specific" in kind,
        "is_general_summary": "general" in kind,
        "has_major_subtopics": bool(major),
    }
    templates = SUMMARY_PROMPT_TEMPLATES["layer"]
    system = templates["system"].render(**params) + "\n\n" + NAMING_INSTRUCTIONS
    user = templates["user"].render(**params)
    if stats is not None:
        system += "\n\n" + STATS_INSTRUCTIONS
        marker = "\nBased on this information"
        assert marker in user
        user = user.replace(marker, "\n" + stats + "\n" + marker, 1)
    return system, user


JUDGE_SYSTEM = (
    "You match topic descriptions to groups of AWS CloudTrail activity sessions from the flaws.cloud security training site. "
    "Each session is summarised in one line. Reply only with JSON of the form {\"choice\": \"<letter>\"}."
)


def judge_prompt(description, groups, letters):
    parts = [f"Topic description:\n{description}\n", "Which group of sessions does this description best describe?\n"]
    for letter, sessions in zip(letters, groups):
        parts.append(f"Group {letter}:")
        parts.extend(f"  - {s}" for s in sessions)
        parts.append("")
    parts.append(f"Answer with one of {', '.join(letters)} as {{\"choice\": \"<letter>\"}}.")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# LLM calls, cached to jsonl so reruns resume
# ---------------------------------------------------------------------------
class Cache:
    def __init__(self, path):
        self.path = path
        self.rows = {}
        if path.exists():
            for line in path.read_text().splitlines():
                row = json.loads(line)
                self.rows[row["key"]] = row

    def add(self, row):
        self.rows[row["key"]] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


async def chat(client, sem, system, user, temperature, max_tokens, model=LLM_MODEL, **extra):
    import cohere
    import httpx

    async with sem:
        for attempt in range(6):
            try:
                response = await client.chat(
                    model=model,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format={"type": "json_object"},
                    **extra,
                )
                # thinking models put a reasoning item before the text
                return next((c.text for c in response.message.content if getattr(c, "type", "text") == "text"), "")
            # 422 here is Cohere's transient "no valid response generated" in JSON mode
            except (cohere.TooManyRequestsError, cohere.ServiceUnavailableError, cohere.InternalServerError, cohere.GatewayTimeoutError, cohere.UnprocessableEntityError, httpx.TransportError, TimeoutError):
                await asyncio.sleep(2 ** attempt + random.random())
        raise RuntimeError("Cohere kept failing")


def parse_json(text):
    for candidate in (text, *re.findall(r"\{.*\}", text, re.S)):
        try:
            out = json.loads(candidate)
            return out if isinstance(out, dict) else {}
        except json.JSONDecodeError:
            pass
    return {}


async def generate(client, sem, cache, key, system, user):
    if key in cache.rows:
        return cache.rows[key]
    for _ in range(3):
        text = await chat(client, sem, system, user, temperature=0.4, max_tokens=2048)
        out = parse_json(text)
        if str(out.get("topic_name", "")).strip():
            break
    row = {"key": key, "name": str(out.get("topic_name", "")).strip(), "summary": str(out.get("topic_summary", "")).strip(), "raw": text}
    cache.add(row)
    return row


async def judge(client, sem, cache, key, user, letters):
    if key in cache.rows:
        return cache.rows[key]
    text = await chat(client, sem, JUDGE_SYSTEM, user, temperature=0.0, max_tokens=50)
    choice = str(parse_json(text).get("choice", "")).strip().upper()[:1]
    row = {"key": key, "choice": choice if choice in letters else "", "raw": text}
    cache.add(row)
    return row


# ---------------------------------------------------------------------------
def bootstrap_diff(a, b, n=5000, seed=SEED):
    """95% interval for mean(b - a), resampling topics (rows) with replacement."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(b, float) - np.asarray(a, float)
    draws = rng.integers(0, len(diff), (n, len(diff)))
    means = diff[draws].mean(axis=1)
    return float(diff.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


async def main():
    import cohere

    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    topics = json.loads((DATA / "cyber_topics.json").read_text())
    nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
    arrays = np.load(DATA / "cyber_toponymy.npz")
    labels, excerpts = arrays["labels"], arrays["excerpt"]
    n_layers = labels.shape[0]
    sessions = pd.read_parquet(CACHE / "sessions.parquet")
    vectors = np.load(CACHE / "session_text.npy")

    events, n_sessions = session_events()
    assert n_sessions == len(sessions) == labels.shape[1], (n_sessions, len(sessions), labels.shape)
    check = events.groupby("row").size().to_numpy()
    assert np.array_equal(check, sessions["n_events"].to_numpy()), "session rows do not line up"
    print(f"{len(events):,} events in {n_sessions:,} sessions, aligned ({time.time() - started:.0f}s)")

    everyone = profile(events, sessions, np.arange(n_sessions))
    profiles, blocks = {}, {}
    for key, node in nodes.items():
        rows = np.flatnonzero(labels[key[0]] == key[1])
        profiles[key] = profile(events, sessions, rows)
    for key, node in nodes.items():
        parent = tuple(node["parent"]) if node["parent"] and tuple(node["parent"]) in nodes else None
        parent_profile = profiles[parent] if parent else everyone
        parent_label = f"the broader topic '{nodes[parent]['name']}'" if parent else "all sessions"
        blocks[key] = stats_block(profiles[key], parent_profile, parent_label)
    (OUT / "stats.json").write_text(json.dumps({f"{k[0]}-{k[1]}": blocks[k] for k in nodes}, indent=1))
    print(f"statistics for {len(nodes)} topics ({time.time() - started:.0f}s)")

    feats = session_features(events, n_sessions)
    timeline = neighbours_in_time(feats, labels)
    names = {k: n["name"] for k, n in nodes.items()}
    all_rows = np.arange(n_sessions)
    evidence = {key: evidence_profile(feats, np.flatnonzero(labels[key[0]] == key[1]), key[0], timeline, names) for key in nodes}
    extra_blocks = {}
    for key, node in nodes.items():
        parent = tuple(node["parent"]) if node["parent"] and tuple(node["parent"]) in nodes else None
        extra_blocks[key] = evidence_block(evidence[key], evidence[parent] if parent else evidence_profile(feats, all_rows, key[0], timeline, names))
    (OUT / "evidence.json").write_text(json.dumps({f"{k[0]}-{k[1]}": extra_blocks[k] for k in nodes}, indent=1))
    rich = [render_session(feats.loc[i], str(excerpts[i])) for i in range(n_sessions)]
    s3 = next(k for k in nodes if k[0] == 1 and nodes[k]["name"].lower().startswith("s3 enumeration"))
    print(f"raw-log evidence ({time.time() - started:.0f}s)")
    print(blocks[s3] + "\n" + extra_blocks[s3])
    print(rich[nodes[s3]["exemplar_indices"][0]], flush=True)

    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    sem = asyncio.Semaphore(CONCURRENCY)

    gen_cache = Cache(OUT / "generations.jsonl")
    jobs = []
    for key, node in nodes.items():
        for cond, stats in (("A", None), ("B", blocks[key]), ("C", blocks[key] + "\n" + extra_blocks[key])):
            system, user = prompt(node, nodes, excerpts, n_layers, stats)
            jobs.append(generate(client, sem, gen_cache, f"{cond}|{key[0]}-{key[1]}", system, user))
    await asyncio.gather(*jobs)
    described = {}
    for key, node in nodes.items():
        described[("T", key)] = {"name": node["name"], "summary": node["summary"]}
        for cond in "ABC":
            described[(cond, key)] = gen_cache.rows[f"{cond}|{key[0]}-{key[1]}"]
    print(f"generated names ({time.time() - started:.0f}s)")

    centroids = {k: vectors[labels[k[0]] == k[1]].mean(axis=0) for k in nodes}
    rng = np.random.default_rng(SEED)
    letters = "ABCD"[:CHOICES]
    judge_cache = Cache(OUT / "judgements.jsonl")
    jobs, plan = [], []
    for key, node in nodes.items():
        same_layer = [k for k in nodes if k[0] == key[0] and k != key]
        sims = [float(centroids[key] @ centroids[k] / (np.linalg.norm(centroids[key]) * np.linalg.norm(centroids[k]))) for k in same_layer]
        rivals = [same_layer[i] for i in np.argsort(sims)[::-1][: CHOICES - 1]]
        for trial in range(TRIALS):
            groups = []
            for k in [key, *rivals]:
                pool = np.setdiff1d(np.flatnonzero(labels[k[0]] == k[1]), nodes[k]["exemplar_indices"])
                groups.append(rng.choice(pool, min(SAMPLE, len(pool)), replace=False))
            order = rng.permutation(CHOICES)
            answer = letters[int(np.flatnonzero(order == 0)[0])]
            views = {
                "sentences": [[str(excerpts[i]) for i in groups[j]] for j in order],
                "raw-log": [[rich[i] for i in groups[j]] for j in order],
            }
            for view, shown in views.items():
                for cond in "TABC":
                    d = described[(cond, key)]
                    for mode, text in (("name", d["name"]), ("name+summary", f"{d['name']}\n{d['summary']}")):
                        # the original run had only the sentence view, so its keys carry no suffix
                        jkey = f"{cond}|{mode}|{key[0]}-{key[1]}|{trial}" + ("" if view == "sentences" else "|raw")
                        plan.append({"key": jkey, "view": view, "cond": cond, "mode": mode, "layer": key[0], "topic": f"{key[0]}-{key[1]}", "trial": trial, "answer": answer})
                        jobs.append(judge(client, sem, judge_cache, jkey, judge_prompt(text, shown, letters), letters))
    await asyncio.gather(*jobs)
    print(f"{len(jobs)} judgements ({time.time() - started:.0f}s)")

    frame = pd.DataFrame(plan)
    frame["correct"] = [judge_cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    frame["unparsed"] = [judge_cache.rows[k]["choice"] == "" for k in frame["key"]]
    per_topic = frame.groupby(["view", "mode", "cond", "topic", "layer"])["correct"].mean().reset_index()
    results = {"accuracy": {}, "paired": {}, "chance": 1 / CHOICES, "unparsed": int(frame["unparsed"].sum()), "names": {}}
    for view in ("sentences", "raw-log"):
        for mode in ("name", "name+summary"):
            for layer in ["all", *range(n_layers)]:
                sub = per_topic[(per_topic["view"] == view) & (per_topic["mode"] == mode)]
                if layer != "all":
                    sub = sub[sub["layer"] == layer]
                wide = sub.pivot(index="topic", columns="cond", values="correct")
                label = f"{view}|{mode}|layer {layer}"
                results["accuracy"][label] = {c: round(float(wide[c].mean()), 3) for c in "TABC"} | {"topics": len(wide)}
                results["paired"][label] = {
                    f"{b}-{a}": [round(x, 3) for x in bootstrap_diff(wide[a], wide[b])] for a, b in (("A", "B"), ("A", "C"), ("B", "C"), ("T", "C"))
                }
    number = re.compile(r"\d+(\.\d+)?\s*%|\b\d[\d,]*\b")
    for cond in "TABC":
        names = [described[(cond, k)]["name"] for k in nodes]
        summaries = [described[(cond, k)]["summary"] for k in nodes]
        results["names"][cond] = {
            "mean_words": round(float(np.mean([len(n.split()) for n in names])), 2),
            "names_with_numbers": int(sum(bool(number.search(n)) for n in names)),
            "summaries_with_numbers": int(sum(bool(number.search(s)) for s in summaries)),
            "empty": int(sum(not n for n in names)),
            "mean_summary_words": round(float(np.mean([len(s.split()) for s in summaries])), 1),
        }
    side_by_side = [
        {"topic": f"{k[0]}-{k[1]}", "size": nodes[k]["size"], **{c: described[(c, k)]["name"] for c in "TABC"}}
        for k in sorted(nodes, key=lambda k: (-k[0], -nodes[k]["size"]))
    ]
    results["side_by_side"] = side_by_side
    results["examples"] = {
        f"{k[0]}-{k[1]}": {c: {"name": described[(c, k)]["name"], "summary": described[(c, k)]["summary"]} for c in "TABC"}
        | {"stats": blocks[k], "evidence": extra_blocks[k]}
        for k in sorted(nodes, key=lambda k: (-k[0], -nodes[k]["size"]))[:12]
    }
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    print(json.dumps({k: results[k] for k in ("accuracy", "paired", "names", "unparsed")}, indent=1))
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    asyncio.run(main())
