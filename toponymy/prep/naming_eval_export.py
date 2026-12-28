"""Export the naming-test figures and one real 20 Newsgroups trial for the deck's evaluation teaser.

Run from prep/ after naming_eval.py (all judges) and naming_eval_judges.py for GPT-5.5 and Jev:  .venv/bin/python naming_eval_export.py
Writes data/naming_eval.json.
"""

import json

import numpy as np

from honeypot_naming_tests import decoy_plan
from naming_eval import DATA, OUT, SEED, load

TOPIC = (0, 39)  # orbiting billboards, shown in the Beyond section
KIND, TRIAL = "random", 0
SHOWN = 3
MODES = ("name", "name+summary", "exemplars")
JUDGES = {"cohere": "Cohere command-a", "gpt-5.5-2026-04-23": "GPT-5.5", "jev-1.14.0": "Jev"}


def main():
    # each comparison file holds Cohere plus one other judge
    ci = {judge: json.loads((OUT / f"naming_eval_ci_{judge}.json").read_text()) for judge in list(JUDGES)[1:]}
    ci["cohere"] = ci["gpt-5.5-2026-04-23"]
    results = {}
    for name in ("20ng", "cloudtrail", "honeypot"):
        decoys = json.loads((OUT / f"naming_eval_{name}.json").read_text())["decoys"]
        results[name] = {"topics": decoys["name|random|layer 0"]["topics"]}
        for judge, label in JUDGES.items():
            # [mean, low, high]: 95% bootstrap interval over topics
            results[name][label] = {mode: ci[judge][f"{name}|{KIND}"][f"{judge}|{mode}"] for mode in MODES}

    nodes, labels, vectors, texts, _ = load("20ng")
    plan = decoy_plan(nodes, labels, vectors, np.random.default_rng(SEED))
    trial = next(p for p in plan if p["topic"] == TOPIC and p["kind"] == KIND and p["trial"] == TRIAL)
    cache = {}
    for line in (OUT / "naming_eval_20ng.jsonl").read_text().splitlines():
        row = json.loads(line)
        cache[row["key"]] = row["choice"]
    node = nodes[TOPIC]
    example = {
        "name": node["name"],
        "summary": node["summary"],
        "exemplars": [str(texts[i]) for i in node["exemplar_indices"][:SHOWN]],
        "groups": [[t for t in (str(texts[i]) for i in trial["groups"][j]) if t.strip()][:SHOWN] for j in trial["order"]],
        "answer": int(np.flatnonzero(trial["order"] == 0)[0]),
        "choices": {m: "ABCD".index(cache[f"{m}|{TOPIC[0]}-{TOPIC[1]}|{KIND}|{TRIAL}"]) for m in MODES},
    }
    out = {"chance": 0.25, "layer": "finest", "decoys": KIND, "results": results, "example": example}
    (DATA / "naming_eval.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(results, indent=1), example["answer"], example["choices"])


if __name__ == "__main__":
    main()
