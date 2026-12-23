"""Re-run the honeypot decoy test with a fairer view of the sessions.

Most honeypot sessions open with the same recon commands, so the first 300 characters of four groups
look alike. Here the judge sees each session with the commands shared by more than 30% of sessions
removed, i.e. the commands that tell sessions apart. Same names (the deck's, with disambiguation),
same decoys and held-out sessions as honeypot_naming_tests.py; only the view changes.

Run from prep/ after honeypot_naming_tests.py:  .venv/bin/python honeypot_decoy_view.py
Writes out/honeypot_decoy_view.json.
"""

from paths import FITS
import asyncio
import json
import os
from collections import Counter

import numpy as np
import pandas as pd

from cmd_name import judge, judge_prompt
from honeypot_naming_tests import DATA, OUT, SEED, SHOW_CHARS, decoy_plan
from stats_prompt_test import Cache

COMMON = 0.3


def distinctive(templates):
    commands = templates.map(lambda t: [c.strip() for c in t.split(" ; ") if c.strip()])
    document_frequency = Counter(c for cs in commands for c in set(cs))
    common = {c for c, k in document_frequency.items() if k / len(templates) > COMMON}
    return commands.map(lambda cs: " ; ".join(dict.fromkeys(c for c in cs if c not in common)))


async def main():
    import cohere

    sample = pd.read_parquet(FITS / "honeypot_sessions.parquet")
    labels = np.load(DATA / "honeypot_toponymy.npz")["labels"]
    vectors = np.load(OUT.parent / "cache" / "cyberlab" / "honeypot_text_vectors.npy")
    topics = {(n["layer"], n["cluster"]): n for n in json.loads((DATA / "honeypot_topics.json").read_text())["nodes"]}
    shown = distinctive(sample["template"]).str.slice(0, SHOW_CHARS).to_numpy()
    print("example view:", shown[0][:200])

    plan = decoy_plan(topics, labels, vectors, np.random.default_rng(SEED))
    client = cohere.AsyncClientV2(api_key=os.environ["COHERE_API_KEY"])
    cache = Cache(OUT / "honeypot_decoy_view.jsonl")
    letters = "ABCD"
    sem = asyncio.Semaphore(16)
    rows, jobs = [], []
    for p in plan:
        key = p["topic"]
        groups = [[str(shown[i]) for i in p["groups"][j]] for j in p["order"]]
        answer = letters[int(np.flatnonzero(p["order"] == 0)[0])]
        node = topics[key]
        for mode, text in (("name", node["name"]), ("name+summary", f"{node['name']}\n{node['summary']}")):
            # name-only keys predate the summary mode, so they carry no suffix
            jkey = f"view|{key[0]}-{key[1]}|{p['kind']}|{p['trial']}" + ("" if mode == "name" else "|summary")
            rows.append({"mode": mode, "layer": key[0], "topic": str(key), "kind": p["kind"], "key": jkey, "answer": answer})
            jobs.append(judge(client, sem, cache, jkey, judge_prompt(text, groups, letters), letters))
    await asyncio.gather(*jobs)

    frame = pd.DataFrame(rows)
    frame["correct"] = [cache.rows[k]["choice"] == a for k, a in zip(frame["key"], frame["answer"])]
    per_topic = frame.groupby(["mode", "kind", "layer", "topic"])["correct"].mean().reset_index()
    results = {
        f"{mode}|{kind}|layer {layer}": {"accuracy": round(float(g["correct"].mean()), 3), "topics": len(g)}
        for (mode, kind, layer), g in per_topic.groupby(["mode", "kind", "layer"])
    }
    (OUT / "honeypot_decoy_view.json").write_text(json.dumps(results, indent=1))
    for k, v in sorted(results.items()):
        print(f"{k:45} {v}")


if __name__ == "__main__":
    asyncio.run(main())
