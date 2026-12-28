"""Compare two naming-test judges on the trials both have answered: finest-layer accuracy side by side, and agreement,
with 95% bootstrap intervals over topics (resampled with their trials, so no new judge calls are needed).

Run from prep/ after naming_eval.py for both judges:  .venv/bin/python naming_eval_judges.py gpt-5.5-2026-04-23
Writes out/naming_eval_ci_{judge}.json.
"""

import json
import sys

import numpy as np
import pandas as pd

from honeypot_naming_tests import decoy_plan
from naming_eval import OUT, SEED, load

RESAMPLES = 10000


def choices(path):
    return {row["key"]: row["choice"] for row in map(json.loads, path.read_text().splitlines())}


def bootstrap(per_topic, rng):
    """Mean and 95% percentile interval of a per-topic score, resampling topics."""
    values = per_topic.to_numpy()
    means = values[rng.integers(0, len(values), (RESAMPLES, len(values)))].mean(axis=1)
    return [round(float(values.mean()), 3), *np.round(np.percentile(means, [2.5, 97.5]), 3).tolist()]


def intervals(frame, other):
    rng = np.random.default_rng(SEED)
    out = {}
    for (name, kind), g in frame.groupby(["dataset", "decoys"]):
        topic = g.groupby(["mode", "topic"])[["cohere", other]].mean()
        cell = {}
        for judge in ("cohere", other):
            for mode in ("name", "name+summary", "exemplars"):
                cell[f"{judge}|{mode}"] = bootstrap(topic.loc[mode][judge], rng)
            cell[f"{judge}|summary gain"] = bootstrap(topic.loc["name+summary"][judge] - topic.loc["name"][judge], rng)
        for mode in ("name", "name+summary", "exemplars"):
            cell[f"judge gap|{mode}"] = bootstrap(topic.loc[mode][other] - topic.loc[mode]["cohere"], rng)
        out[f"{name}|{kind}"] = cell
    return out


def main(other):
    rows = []
    for name in ("20ng", "cloudtrail", "honeypot"):
        nodes, labels, vectors, _, _ = load(name)
        answers = {}
        for p in decoy_plan(nodes, labels, vectors, np.random.default_rng(SEED)):
            for mode in ("name", "name+summary", "exemplars"):
                answers[f"{mode}|{p['topic'][0]}-{p['topic'][1]}|{p['kind']}|{p['trial']}"] = "ABCD"[int(np.flatnonzero(p["order"] == 0)[0])]
        a, b = choices(OUT / f"naming_eval_{name}.jsonl"), choices(OUT / f"naming_eval_{name}_{other}.jsonl")
        shared = sorted(a.keys() & b.keys() & answers.keys())
        print(f"{name}: {len(shared)} shared trials; judges pick the same group in {np.mean([a[k] == b[k] for k in shared]):.0%}")
        for k in shared:
            mode, topic, kind, _ = k.split("|")
            if topic.startswith("0-"):
                rows.append({"dataset": name, "decoys": kind, "mode": mode, "topic": topic, "cohere": a[k] == answers[k], other: b[k] == answers[k]})
    frame = pd.DataFrame(rows)
    table = frame.groupby(["decoys", "mode", "dataset"])[["cohere", other]].mean().unstack("dataset")
    print("\nFinest layer, accuracy on shared trials")
    print(table.round(3).to_string())
    ci = intervals(frame, other)
    (OUT / f"naming_eval_ci_{other}.json").write_text(json.dumps(ci, indent=1))
    print("\nFinest layer, random decoys: mean [95% bootstrap interval over topics]")
    for key, cell in ci.items():
        if key.endswith("|random"):
            print(key.split("|")[0])
            for label, (mean, lo, hi) in cell.items():
                print(f"  {label:32s} {mean:6.3f}  [{lo:.3f}, {hi:.3f}]")


if __name__ == "__main__":
    main(sys.argv[1])
