"""Numbers for the IGNITE deck's preliminary-results slides, from saved experiment outputs (no model calls).

Run from prep/:  .venv/bin/python ignite_results_export.py   ->  data/ignite_results.json
Every value is [mean, low, high]: a 95% bootstrap interval over topics (judge games) or tasks (agent runs).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
DATA = HERE.parent / "common_resources" / "data"
TREE_ARMS = ["tree_ctx", "topic_search", "toponymy", "full"]


def ci(groups, n=4000, seed=0):
    """Mean of the pooled observations, with an interval from resampling groups."""
    rng = np.random.default_rng(seed)
    groups = [np.asarray(g, dtype=float) for g in groups if len(g)]
    est = float(np.concatenate(groups).mean())
    draws = [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]).mean() for _ in range(n)]
    return [round(est, 4), round(float(np.percentile(draws, 2.5)), 4), round(float(np.percentile(draws, 97.5)), 4)]


def by_topic(frame):
    return [g["correct"].to_numpy() for _, g in frame.groupby(frame["topic"].map(tuple))]


def by_task(frame):
    return [g["score"].to_numpy() for _, g in frame.groupby("task")]


def judge_games():
    out = {}
    for judge, path in [("haiku", OUT / "un_games" / "rows_fl16_claude-haiku-5-5.jsonl"), ("sonnet", OUT / "un_games" / "rows_fl16_claude-sonnet-5_sonnetjudge.jsonl")]:
        rows = pd.read_json(path, lines=True)
        fwd = rows[(rows.game == "forward") & (rows.k == 8)]
        out[judge] = {
            # layers 0-2 only: the top layer has seven topics, so it has no random-decoy items to compare with
            "decoys": {f"{kind}|{d}": ci(by_topic(fwd[(fwd.kind == kind) & (fwd.descriptor == d) & (fwd.layer <= 2)])) for kind in ("global", "local") for d in ("name", "name+summary", "keyphrases", "exemplars")},
            "decoy_topics": int(fwd[fwd.layer <= 2].topic.map(tuple).nunique()),
            "unparsed": int(rows.unparsed.sum()),
            "n": int(len(rows)),
        }
        local = fwd[fwd.kind == "local"]
        out[judge]["by_layer"] = {
            f"{layer}|{d}": ci(by_topic(local[(local.layer == layer) & (local.descriptor == d)]))
            for layer in sorted(local.layer.unique())
            for d in ("name", "name+summary", "keyphrases", "exemplars")
        }
        out[judge]["topics_per_layer"] = {int(l): int(local[local.layer == l].topic.map(tuple).nunique()) for l in sorted(local.layer.unique())}
    return out


def agents():
    load = lambda name: pd.read_json(OUT / "agent_exp" / name, lines=True).assign(type=lambda d: d.task.str.extract(r"^(find|cmp|after)")[0])
    models = {"Haiku": "v2_claude-haiku-5-5_planted.jsonl", "Sonnet": "v2_claude-sonnet-5_planted.jsonl", "Luna": "v2_gpt-6-luna_planted.jsonl"}
    out = {"by_model": {}, "cost_usd": {}, "repeats": {}}
    for model, name in models.items():
        d = load(name)
        out["by_model"][model] = {arm: ci(by_task(d[d.arm == arm])) for arm in ["none", "keyword", "semantic", "toponymy", *TREE_ARMS[:2], "full", "oracle"]}
        per = d.groupby(["task", "arm"]).score.mean().unstack()
        out["by_model"][model]["toponymy_minus_semantic"] = ci([np.array([v]) for v in (per["toponymy"] - per["semantic"]).dropna()])
        out["cost_usd"][model] = round(float(d.cost_usd.sum()), 2)
        out["repeats"][model] = int(d["repeat"].nunique())
    real, shuffled = load(models["Haiku"]), load("v2_claude-haiku-5-5_planted_shuffled.jsonl")
    out["shuffled"] = {}
    for label, types in [("find", ["find"]), ("count", ["cmp", "after"])]:
        for which, frame in [("real", real), ("shuffled", shuffled)]:
            sub = frame[frame.arm.isin(TREE_ARMS) & frame.type.isin(types)]
            out["shuffled"][f"{label}|{which}"] = ci(by_task(sub))
        out["shuffled"][f"{label}|tasks"] = int(real[real.type.isin(types)].task.nunique())
    out["n_tasks"] = int(real.task.nunique())
    out["task_counts"] = real.groupby("type").task.nunique().to_dict()
    return out


if __name__ == "__main__":
    result = {"judge_games": judge_games(), "agents": agents()}
    (DATA / "ignite_results.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
