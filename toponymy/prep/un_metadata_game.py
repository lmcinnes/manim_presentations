"""Metadata-prediction game: from a topic's description alone, in which decade is it most over-represented?

Truth is the decade where the topic's share of passages is highest relative to the corpus (lift), computed from the speech years.
Only topics with a clear peak count: lift at least 1.4 and the runner-up decade at most 85% of the peak. The judge sees a
description (name, name+summary or keywords) and five decades, so chance is 20%.

Usage: python un_metadata_game.py [--fit fl16] [--model claude-haiku-5-5]
"""

import argparse
import json
import random

import numpy as np

from un_games import DESCRIPTORS, LETTERS, OUT, Fit, Judge, parse
from un_games import SWEEP  # noqa: F401  (fits live under out/un_exemplars or out/un_namers)

DECADES = ["1970s", "1980s", "1990s", "2000s", "2010s"]


def peaked_topics(fit, years, layers=(0, 1, 2)):
    decade = np.clip((years - 1970) // 10, 0, 4)
    base = np.bincount(decade, minlength=5) / len(decade)
    out = {}
    for layer in layers:
        for key in fit.keys[layer]:
            members = fit.labels[layer] == key[1]
            if members.sum() < 30:
                continue
            lift = np.bincount(decade[members], minlength=5) / members.sum() / base
            order = np.argsort(-lift)
            if lift[order[0]] >= 1.4 and lift[order[1]] <= 0.85 * lift[order[0]]:
                out[key] = int(order[0])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", default="fl16")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    fit = Fit(args.fit)
    years = np.load(SWEEP / args.fit / "un_toponymy.npz")["year"].astype(int)
    truth = peaked_topics(fit, years)
    judge = Judge(args.model)
    jobs = []
    for key, answer in truth.items():
        for descriptor in DESCRIPTORS[:3]:  # raw exemplars carry no name to judge from at this task's level, so they are left out
            rng = random.Random(f"{key}{descriptor}")
            order = list(range(5))
            rng.shuffle(order)
            lines = "\n".join(f"{LETTERS[i]}. {DECADES[d]}" for i, d in enumerate(order))
            prompt = (
                f"Here is a topic from a corpus of UN General Debate speech passages (1970-2015).\n\nTopic: {fit.describe(key, descriptor)}\n\n"
                f"In which decade were speeches on this topic most over-represented, compared with how much the corpus has from each decade?\n\n{lines}\n\nAnswer with the single letter only."
            )
            jobs.append((key, descriptor, prompt, LETTERS[order.index(answer)]))
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(args.workers) as pool:
        replies = list(pool.map(lambda j: judge(j[2]), jobs))
    rows = [{"topic": list(k), "layer": k[0], "descriptor": d, "correct": parse(r) == a, "unparsed": parse(r) is None, "chance": 0.2} for (k, d, _, a), r in zip(jobs, replies)]
    tag = f"{args.fit}_{args.model}".replace("/", "_").replace("..", "")
    (OUT / f"metadata_{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for d in DESCRIPTORS[:3]:
        sub = [r["correct"] for r in rows if r["descriptor"] == d]
        print(f"{d:14s} {np.mean(sub):.3f} over {len(sub)} topics (chance 0.2)")
    print("topics with a clear peak:", len(truth), "| API errors:", judge.errors)


if __name__ == "__main__":
    main()
