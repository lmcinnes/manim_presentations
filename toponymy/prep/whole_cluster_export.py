"""Deck data for the whole-cluster slides: data/naming_cost.json and data/whole_cluster_test.json. No model calls.

naming_cost        tokens to name every 20 Newsgroups topic from all its posts (at every layer) against Toponymy's
                   evidence (exemplars, keyphrases, subtopic names, about 500 tokens of instructions per prompt).
whole_cluster_test UN General Debate: names from the whole cluster (un_whole_cluster.py) against Toponymy's names on
                   the same hierarchy, scored by un_games.py (--tag whole) and un_metadata_game.py; paired by topic
                   over topics both arms named, with 95% intervals from resampling topics; plus the token counts.

Run from prep/ after fit_20ng.py, and after the UN steps in README.md:  .venv/bin/python whole_cluster_export.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
OUT = HERE / "out"
GAMES = OUT / "un_games"
WHOLE = OUT / "un_whole"
OVERHEAD = 500  # instructions and template per naming prompt, roughly
ARMS = {
    "Toponymy|Sonnet": "fl16",
    "Toponymy|Haiku": "_un_namers_haiku16",
    "Whole|Sonnet": "_un_whole_claude-sonnet-5",
    "Whole|Haiku": "_un_whole_claude-haiku-5-5",
}


def encoder():
    import tiktoken

    return tiktoken.get_encoding("cl100k_base")


def naming_cost():
    from fit_20ng import PARQUET

    enc = encoder()
    posts = pd.read_parquet(PARQUET, columns=["post"])["post"].str.strip().tolist()
    tok = np.array([len(t) for t in enc.encode_batch(posts, num_threads=16)])
    nodes = json.loads((DATA / "20ng_topics.json").read_text())["nodes"]
    labels = np.load(DATA / "20ng_toponymy.npz")["labels"]
    naive = topo = 0
    biggest = (0, "", 0, 0)
    for n in nodes:
        members = labels[n["layer"]] == n["cluster"]
        whole = int(tok[members].sum())
        naive += whole
        if whole > biggest[0]:
            biggest = (whole, n["name"], int(members.sum()), n["layer"])
        extras = len(enc.encode(", ".join(n["keyphrases"]) + "; " + ", ".join(n.get("subtopics", []))))
        topo += int(tok[n["exemplar_indices"]].sum()) + extras + OVERHEAD
    space = next(n for n in nodes if n["size"] == 794)
    in_space = labels[space["layer"]] == space["cluster"]
    return {
        "corpus_posts": len(posts), "corpus_tokens": int(tok.sum()), "topics": len(nodes),
        "naive_tokens": naive, "toponymy_tokens": topo, "ratio": round(naive / topo, 1),
        "biggest_topic": {"tokens": biggest[0], "name": biggest[1], "posts": biggest[2], "layer": biggest[3]},
        "space_topic": {"name": space["name"], "posts": int(in_space.sum()), "naive_tokens": int(tok[in_space].sum()),
                        "toponymy_tokens": int(tok[space["exemplar_indices"]].sum()) + OVERHEAD},
        "exemplars_per_topic": int(np.median([len(n["exemplar_indices"]) for n in nodes])),
        "tokenizer": "cl100k_base", "overhead_per_prompt": OVERHEAD,
    }


def ci(groups, rng, n=3000):
    groups = [np.asarray(g, float) for g in groups]
    est = float(np.concatenate(groups).mean())
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return [round(est, 4), round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def load_arms():
    named = set()
    for model in ("claude-sonnet-5", "claude-haiku-5-5"):
        for n in json.loads((WHOLE / model / "un_topics.json").read_text())["nodes"]:
            if n["name"]:
                named.add((n["layer"], n["cluster"]))
    frames = []
    for arm, tag in ARMS.items():
        games = pd.read_json(GAMES / f"rows_{tag}_claude-haiku-5-5_whole.jsonl", lines=True)
        meta = pd.read_json(GAMES / f"metadata_{tag}_claude-haiku-5-5.jsonl", lines=True).assign(game="metadata", kind="decade")
        frames.append(pd.concat([games, meta], ignore_index=True).assign(arm=arm))
    rows = pd.concat(frames, ignore_index=True)
    rows["key"] = rows.topic.map(tuple)
    return rows[rows.key.isin(named)]


def paired(rows, rng):
    out = []
    for game, kinds in (("forward", ("local", "global")), ("reverse", ("local", "global")), ("metadata", ("decade",))):
        for kind in kinds:
            for desc in ("name", "name+summary"):
                sub = rows[(rows.game == game) & (rows.kind == kind) & (rows.descriptor == desc)]
                for model in ("Sonnet", "Haiku"):
                    t = sub.groupby(["key", "arm"]).correct.mean().unstack()[[f"Whole|{model}", f"Toponymy|{model}"]].dropna()
                    diff = (t.iloc[:, 0] - t.iloc[:, 1]).to_numpy()
                    boot = [rng.choice(diff, len(diff)).mean() for _ in range(3000)]
                    out.append({"game": game, "kind": kind, "desc": desc, "namer": model, "whole": round(t.iloc[:, 0].mean(), 3),
                                "toponymy": round(t.iloc[:, 1].mean(), 3), "diff": round(diff.mean(), 3),
                                "lo": round(float(np.percentile(boot, 2.5)), 3), "hi": round(float(np.percentile(boot, 97.5)), 3), "topics": len(t)})
    return out


def tokens():
    enc = encoder()
    text = pd.read_parquet(HERE / "cache" / "un" / "ungdc-all-chunked.parquet", columns=["chunk_text"])["chunk_text"].str.strip().tolist()
    tok = np.array([len(t) for t in enc.encode_batch(text, num_threads=16)])
    nodes = json.loads((OUT / "un_exemplars" / "fl16" / "un_topics.json").read_text())["nodes"]
    labels = np.load(OUT / "un_exemplars" / "fl16" / "un_toponymy.npz")["labels"]
    calls = {m: [json.loads(line) for line in (WHOLE / m / "naming_calls.jsonl").read_text().splitlines()] for m in ("claude-sonnet-5", "claude-haiku-5-5")}
    topo = whole = 0
    for n in nodes:
        topo += int(tok[n["exemplar_indices"]].sum()) + len(enc.encode(", ".join(n["keyphrases"]) + "; " + ", ".join(n.get("subtopics", [])))) + OVERHEAD
        whole += int(tok[labels[n["layer"]] == n["cluster"]].sum())
    return {
        "toponymy_tokens_cl100k": topo, "whole_tokens_cl100k_all_topics": whole, "ratio": round(whole / topo, 1),
        "whole_sent_claude_tokens": {m: sum(r["prompt_tokens"] for r in c) for m, c in calls.items()},
        "whole_cost_usd": {m: round(sum(r["cost_usd"] for r in c), 2) for m, c in calls.items()},
        "unnamed_by_layer": {l: sum(1 for r in calls["claude-sonnet-5"] if r["layer"] == l and r["error"]) for l in range(4)},
        "topics_by_layer": {l: sum(1 for n in nodes if n["layer"] == l) for l in range(4)},
        "largest_prompt_claude_tokens": max(r["prompt_tokens"] for r in calls["claude-sonnet-5"]),
    }


def whole_cluster_test():
    rows = load_arms()
    rng = np.random.default_rng(0)
    out = {"forward_local_name_summary": {}, "forward_global_name_summary": {}}
    for arm in ARMS:  # arm, then decoy kind: the order the published intervals were drawn in
        for kind in ("local", "global"):
            sub = rows[(rows.game == "forward") & (rows.kind == kind) & (rows.descriptor == "name+summary") & (rows.arm == arm)]
            out[f"forward_{kind}_name_summary"][arm] = ci([g.correct.to_numpy() for _, g in sub.groupby("key")], rng)
    out["n_topics_forward"] = int(rows[rows.game == "forward"].key.nunique())
    out["comparison"] = paired(rows, np.random.default_rng(0))
    out["tokens"] = tokens()
    return out


if __name__ == "__main__":
    (DATA / "naming_cost.json").write_text(json.dumps(naming_cost(), indent=1))
    (DATA / "whole_cluster_test.json").write_text(json.dumps(whole_cluster_test(), indent=1))
    print("wrote data/naming_cost.json and data/whole_cluster_test.json")
