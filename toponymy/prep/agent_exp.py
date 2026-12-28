"""Experiment 1: can an agent find what matters in a collection nobody has read?

One agent, one question set, three ways to explore the flaws.cloud CloudTrail sessions:
  keyword   keyword search over the session text
  semantic  embedding search over the session text (plain RAG)
  toponymy  semantic search plus the Toponymy hierarchy (topics, summaries, statistics, evidence)
The toponymy arm contains the semantic arm's tool, so any gain comes from the hierarchy.

Each task asks for up to 10 session ids matching a behaviour described in plain words. Ground truth is a
predicate over the session's own fields, so scoring needs no judge. Only ids the agent actually saw in a tool
result count. Base rates are 0.04% to 3.8% of 9,739 sessions, so a random answer scores about zero.

Caveat: the session text shows the identity (for example "IAMUser user backup"), so this tests how efficiently
an agent finds a behaviour, not detection of hidden signals.

Run from prep/ (gateway URL and key come from the environment, see gateway.py; never printed):
  .venv/bin/python agent_exp.py --selftest
  .venv/bin/python agent_exp.py --model claude-haiku-5-5 --arms keyword semantic toponymy --repeats 2 --tag pilot
"""

import argparse
import json
import os
import random
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
CACHE = HERE / "cache" / "flaws"
OUT = HERE / "out" / "agent_exp"

REASONING_OFF = {
    "claude-haiku-5-5": {"thinking": {"type": "disabled"}},
    "claude-sonnet-5": {"thinking": {"type": "disabled"}},
    "gpt-6-luna": {"reasoning_effort": "none"},
    "gpt-6.1-sol": {"reasoning_effort": "low"},
}
# USD per 1M tokens (input, output, (tier threshold, tier input, tier output)); a tier reprices the whole request.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50, (100_000, 0.50, 2.50)),
    "claude-sonnet-5": (2.0, 10.0, None),
    "gpt-6-luna": (0.10, 0.50, (272_000, 0.20, 0.75)),
    "gpt-6.1-sol": (2.0, 10.0, (272_000, 4.0, 15.0)),
}
MAX_CHARS = 4000  # cap on one tool result, about 1K tokens
ANSWER_SIZE = 10

TASKS = {
    "snapshot_shared": (
        "Find sessions where a storage snapshot was shared with, or copied to, another AWS account. "
        "This is activity recorded on the AWS side, not someone running commands.",
        lambda c: c.matches(r"SharedSnapshot(VolumeCreated|CopyInitiated)"),
    ),
    "console_login": (
        "Find sessions where a person signed in through the AWS web console.",
        lambda c: c.matches(r"ConsoleLogin"),
    ),
    "foreign_probe": (
        "Find sessions where a different AWS account (not the owner's) probed the settings of storage buckets "
        "and was mostly refused.",
        lambda c: (c.who == "AWSAccount") & c.matches(r"GetBucket") & (c.error_share >= 0.5),
    ),
    "serverless_recon": (
        "Find sessions that enumerate serverless resources, both Lambda functions and API Gateway, with read-only calls.",
        lambda c: c.matches(r"\(lambda\)") & c.matches(r"\(apigateway\)"),
    ),
    "root_activity": (
        "Find sessions where the account's root user was active.",
        lambda c: c.who == "Root root",
    ),
    "role_from_cli": (
        "Find sessions where temporary credentials belonging to a role (not a user) were used from a command-line "
        "tool or script, rather than by an AWS service.",
        lambda c: np.array([w.startswith("AssumedRole") for w in c.who]) & np.isin(c.agent, ["aws-cli", "Boto3", "Boto", "kali"]),
    ),
    # Harder: the question's words do not match the data's vocabulary.
    "bulk_single_api": (
        "Find sessions that call one single API hundreds of times, which looks like automated scraping or brute force.",
        lambda c: (c.n_events >= 100) & (c.first_call_share() >= 0.9),
    ),
    "kali_refused": (
        "Find sessions that came from a penetration-testing toolkit and where most calls were refused.",
        lambda c: (c.agent == "kali") & (c.error_share >= 0.5),
    ),
    "iam_write_denied": (
        "Find sessions that tried to create, change or delete identity and permission settings, not just read them, "
        "and were refused at least once.",
        lambda c: c.matches(r"(Create|Update|Put|Attach|Delete|Add|Set)\w* \(iam\)") & (c.error_share > 0),
    ),
    "all_refused": (
        "Find sessions with at least 20 calls where every single call was refused.",
        lambda c: (c.n_events >= 20) & (c.error_share >= 0.99),
    ),
    "audit_services": (
        "Find sessions that query audit and compliance services: activity logging, configuration tracking or threat detection.",
        lambda c: c.matches(r"\((cloudtrail|config|guardduty)\)"),
    ),
    # Discovery: no single target; scored by how many different actors the answer covers.
    "actor_coverage": (
        "Find sessions that are as different from one another as possible: each should show a different kind of actor "
        "or activity, so that together they cover everything that is going on in the collection.",
        None,
    ),
}
IDENTITY_TASKS = {"foreign_probe", "root_activity", "role_from_cli", "actor_coverage"}  # need the identity, so not asked when it is redacted

# Plain-language questions about 20 Newsgroups; the answer key is the newsgroup a post was filed in.
NEWSGROUP_TASKS = {
    "for_sale": ("Find posts where someone is trying to sell something or hoping to buy something.", lambda c: c.in_groups("misc.forsale")),
    "space": ("Find posts about spaceflight and what is up in the sky.", lambda c: c.in_groups("sci.space")),
    "middle_east": ("Find posts debating politics and conflict in the Middle East.", lambda c: c.in_groups("talk.politics.mideast")),
    "privacy": ("Find posts about keeping messages and data private and secure.", lambda c: c.in_groups("sci.crypt")),
    "firearms": ("Find posts about firearms and the laws around them.", lambda c: c.in_groups("talk.politics.guns")),
    "health": ("Find posts about illness, treatment and staying healthy.", lambda c: c.in_groups("sci.med")),
    "vehicles": ("Find posts about cars and motorcycles.", lambda c: c.in_groups("rec.autos", "rec.motorcycles")),
    "team_sports": ("Find posts about professional team sports.", lambda c: c.in_groups("rec.sport.hockey", "rec.sport.baseball")),
    "religion": ("Find posts about religion, faith and belief.", lambda c: c.in_groups("alt.atheism", "soc.religion.christian", "talk.religion.misc")),
    "electronics": ("Find posts about building or fixing electronic circuits.", lambda c: c.in_groups("sci.electronics")),
    "apple_macs": ("Find posts about Apple Macintosh computers.", lambda c: c.in_groups("comp.sys.mac.hardware")),
    "topic_coverage": (
        "Find posts that are as different from one another as possible, so that together they show everything "
        "people in this collection talk about.",
        None,
    ),
}
IDENTITY_WORDS = re.compile(
    r"\b(IAMUser|AssumedRole|AWSService|AWSAccount|Root|backup|Level\d|flaws|SecurityMonkey|SecurityMokey|SummitRouteAudit|piper|Cloudsplosit|aws:ec2-instance)\b",
    re.I,
)

SYSTEM = (
    "You are analysing a collection of {n} documents: {blurb} You cannot read the whole collection, so use the tools "
    "to explore it.\n\n"
    "Task: {question}\n\n"
    "{ending}You have at most {budget} tool calls. When you are done, call submit_answer.{extra}"
)
ENDINGS = {
    "find": "Submit up to {k} document ids that match, using only ids you have seen in tool results. ",
    "estimate": "Submit a single percentage between 0 and 100. ",
    "rank": "Submit the items as a ranking from the most documents to the fewest, using the names exactly as written. ",
    "choice": "Submit exactly one of the options, written exactly as given. ",
    "mix": "Submit a percentage for each part, using the names exactly as written; they should add up to 100. ",
}
# What an MCP server would advertise to its client; sent only with --advertise, and only to arms that have topic tools.
SERVER_INSTRUCTIONS = (
    "\n\nA topic tree built over this collection is available. It is the best source for broad questions about the "
    "whole collection (what it contains, how large each subject is, how subjects relate). Use search to find "
    "specific documents."
)


def share(mask_fn):
    """Percentage of all documents selected by a mask function."""
    return lambda c: 100.0 * float(np.mean(mask_fn(c)))


def shares(**masks):
    return lambda c: {name: 100.0 * float(np.mean(fn_(c))) for name, fn_ in masks.items()}


def starts(prefix):
    return lambda c: np.char.startswith(np.asarray(c.groups, dtype=str), prefix)


NEWSGROUP_TASKS.update({
    # Collection-level: only counts, which a topic tree carries and a document search does not.
    "share_computers": (
        "What percentage of all the posts are about computers: hardware, software, graphics and operating systems? "
        "Give your best estimate.",
        ("estimate", share(starts("comp."))),
    ),
    "share_sports": ("What percentage of all the posts are about team sports? Give your best estimate.", ("estimate", share(lambda c: c.in_groups("rec.sport.hockey", "rec.sport.baseball")))),
    "share_politics": ("What percentage of all the posts are about politics and government? Give your best estimate.", ("estimate", share(starts("talk.politics")))),
    "share_religion": ("What percentage of all the posts are about religion, faith and belief? Give your best estimate.", ("estimate", share(lambda c: c.in_groups("alt.atheism", "soc.religion.christian", "talk.religion.misc")))),
    "rank_areas": (
        "Rank these subjects from the one with the most posts to the one with the fewest: computers; science and "
        "medicine; politics; religion; team sports; buying and selling.",
        ("rank", shares(**{
            "computers": starts("comp."),
            "science and medicine": starts("sci."),
            "politics": starts("talk.politics"),
            "religion": lambda c: c.in_groups("alt.atheism", "soc.religion.christian", "talk.religion.misc"),
            "team sports": lambda c: c.in_groups("rec.sport.hockey", "rec.sport.baseball"),
            "buying and selling": lambda c: c.in_groups("misc.forsale"),
        })),
    ),
})
TASKS.update({
    "share_services": (
        "What percentage of the sessions are run by AWS's own automated services rather than by a person, a script or another account? Give your best estimate.",
        ("estimate", share(lambda c: np.char.startswith(np.asarray(c.who, dtype=str), "AWSService"))),
    ),
    "share_refused": (
        "What percentage of the sessions had more than half of their calls refused? Give your best estimate.",
        ("estimate", share(lambda c: c.error_share > 0.5)),
    ),
    "rank_actors": (
        "Rank these actors from the one with the most sessions to the one with the fewest: the backup user; the Level6 user; "
        "AWS services; the root user; other AWS accounts.",
        ("rank", shares(**{
            "the backup user": lambda c: c.who == "IAMUser user backup",
            "the Level6 user": lambda c: c.who == "IAMUser user Level6",
            "AWS services": lambda c: np.char.startswith(np.asarray(c.who, dtype=str), "AWSService"),
            "the root user": lambda c: c.who == "Root root",
            "other AWS accounts": lambda c: c.who == "AWSAccount",
        })),
    ),
})
IDENTITY_TASKS |= {"share_services", "rank_actors"}

SUBJECTS = {
    "encryption and security": ("sci.crypt",),
    "medicine and health": ("sci.med",),
    "space and astronomy": ("sci.space",),
    "electronics": ("sci.electronics",),
    "Middle East politics": ("talk.politics.mideast",),
    "firearms and gun laws": ("talk.politics.guns",),
    "general politics": ("talk.politics.misc",),
    "PC hardware and Windows": ("comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware"),
    "team sports": ("rec.sport.hockey", "rec.sport.baseball"),
    "buying and selling": ("misc.forsale",),
}
TREND_OPTIONS = ["encryption and security", "medicine and health", "space and astronomy", "Middle East politics", "firearms and gun laws", "PC hardware and Windows"]
PEAK_OPTIONS = ["2003", "2007", "2011", "2015", "2019"]


def subject_mask(c, name):
    return c.in_groups(*SUBJECTS[name])


def yearly(c, name):
    return np.array([int(((c.year == y) & subject_mask(c, name)).sum()) for y in range(2000, 2024)])


def top_region(name):
    return lambda c: max("ABCD", key=lambda r: int(((c.region == r) & subject_mask(c, name)).sum()))


def within(*names):
    return lambda c: {n: 100.0 * int(subject_mask(c, n).sum()) / sum(int(subject_mask(c, m).sum()) for m in names) for n in names}


def options(items):
    return " Options: " + "; ".join(items) + "."


PLANTED_TASKS = {k: NEWSGROUP_TASKS[k] for k in ("share_computers", "share_sports", "share_politics", "share_religion", "rank_areas", "topic_coverage")}
PLANTED_TASKS.update({
    "share_science": (
        "What percentage of all the posts are about science and medicine: encryption, space, electronics and medicine? Give your best estimate.",
        ("estimate", share(starts("sci."))),
    ),
    "recent_subject": (
        "Which of these subjects only started to appear in recent years, with no posts at all before 2012?" + options(TREND_OPTIONS),
        ("choice", lambda c: max(TREND_OPTIONS, key=lambda o: int(c.year[subject_mask(c, o)].min()))),
    ),
    "declining_subject": (
        "Which of these subjects lost the most posts between the first half of the period (2000 to 2011) and the second half (2012 to 2023)?" + options(TREND_OPTIONS),
        ("choice", lambda c: max(TREND_OPTIONS, key=lambda o: int(yearly(c, o)[:12].sum() - yearly(c, o)[12:].sum()))),
    ),
    "rising_subject": (
        "Which of these subjects was discussed more and more, year after year, across the whole period 2000 to 2023?" + options(TREND_OPTIONS),
        ("choice", lambda c: max(TREND_OPTIONS, key=lambda o: float(np.corrcoef(np.arange(24), yearly(c, o))[0, 1]))),
    ),
    "peak_year": (
        "In which year was Middle East politics discussed the most?" + options(PEAK_OPTIONS),
        ("choice", lambda c: min(PEAK_OPTIONS, key=lambda o: abs(int(o) - (2000 + int(np.argmax(yearly(c, "Middle East politics"))))))),
    ),
    "region_selling": ("Which region contributes the most posts about buying and selling?" + options(list("ABCD")), ("choice", top_region("buying and selling"))),
    "region_crypto": ("Which region contributes the most posts about encryption and security?" + options(list("ABCD")), ("choice", top_region("encryption and security"))),
    "region_sports": ("Which region contributes the most posts about team sports?" + options(list("ABCD")), ("choice", top_region("team sports"))),
    "region_guns": ("Which region contributes the most posts about firearms and gun laws?" + options(list("ABCD")), ("choice", top_region("firearms and gun laws"))),
    "mix_science": (
        "Within the posts about science and medicine, what share belongs to each of these parts: encryption and security; medicine and health; space and astronomy; electronics?",
        ("mix", within("encryption and security", "medicine and health", "space and astronomy", "electronics")),
    ),
    "mix_politics": (
        "Within the posts about politics, what share belongs to each of these parts: firearms and gun laws; Middle East politics; general politics?",
        ("mix", within("firearms and gun laws", "Middle East politics", "general politics")),
    ),
})


def kind_of(coll, task):
    spec = coll.tasks[task][1]
    return "coverage" if spec is None else spec[0] if isinstance(spec, tuple) else "find"


def task_truth(coll, task):
    spec = coll.tasks[task][1]
    if spec is None:
        return None
    return spec[1](coll) if isinstance(spec, tuple) else spec(coll)


def render_tree(coll):
    """The whole hierarchy as indented text: id, name, size, and a short summary for the broadest two layers."""
    lines = []

    def walk(node, depth):
        summary = (node.get("summary") or "")[:140]
        tail = f": {summary}" if summary and node["layer"] >= coll.n_layers - 2 else ""
        lines.append(f"{'  ' * depth}{topic_id(node)} {node['name']} ({node['size']} documents){tail}")
        for a, b in node["children"]:
            walk(coll.nodes[(a, b)], depth + 1)

    for top in sorted((n for n in coll.nodes.values() if n["layer"] == coll.n_layers - 1), key=lambda n: -n["size"]):
        walk(top, 0)
    return "\n".join(lines)


class Collection:
    blurb = "AWS CloudTrail sessions. A session is one source address and user agent with no gap over 30 minutes."
    detail = None  # longer text for get_document; the CloudTrail excerpt is already the whole session

    def __init__(self, prefix="cyber", blind=False, strip=False):
        self.prefix, self.blind = prefix, blind
        self.tasks = TASKS
        arrays = np.load(DATA / f"{prefix}_toponymy.npz", allow_pickle=True)
        self.original = arrays["excerpt"]  # ground truth is always computed on the untouched text
        self.text = self.original
        self.who = arrays["who"]
        self.groups = self.who
        self.agent = arrays["agent"]
        self.error_share = arrays["error_share"]
        self.n_events = arrays["n_events"]
        self.layers = arrays["labels"]  # (layers, sessions): finest first, -1 for noise
        self.n = len(self.text)
        self.vectors = np.load(CACHE / "session_text.npy")
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())
        self.nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
        self.n_layers = topics["meta"]["n_layers"]
        for (layer, cluster), node in self.nodes.items():
            assert int((self.layers[layer] == cluster).sum()) == node["size"], (layer, cluster)
        assert self.vectors.shape[0] == self.n
        self._regex = {}
        if blind:
            self._redact()
        finish_nodes(self, strip)
        self.lower = np.char.lower(self.text)

    def _redact(self):
        """Hide who acted in everything the agent can see; the topic text is redacted by word list, so approximately."""
        self.text = np.array([re.sub(r"by (.+?) via ", "by [identity] via ", t) for t in self.original])
        path = CACHE / "session_text_blind.npy"
        if not path.exists():
            np.save(path, Embedder.encode_many(list(self.text)))
        self.vectors = np.load(path)
        for node in self.nodes.values():
            for key in ("name", "summary", "explanation"):
                node[key] = IDENTITY_WORDS.sub("[identity]", node[key])
            node["keyphrases"] = [IDENTITY_WORDS.sub("[identity]", k) for k in node["keyphrases"]]
            node.get("stats", {}).pop("identities", None)

    def first_call_share(self):
        first = np.array([int(m.group(1)) if (m := re.search(r"Calls: [^x]*? x(\d+)", t)) else 0 for t in self.original])
        return first / np.maximum(self.n_events, 1)

    def matches(self, pattern):
        if pattern not in self._regex:
            rx = re.compile(pattern)
            self._regex[pattern] = np.array([bool(rx.search(t)) for t in self.original])
        return self._regex[pattern]

    def truth(self, task):
        return task_truth(self, task)


class Newsgroups:
    """The 20 Newsgroups posts, fitted by fit_20ng.py. Ground truth is the post's newsgroup."""

    blurb = "posts from 20 Usenet newsgroups from the early 1990s, on every kind of subject."

    def __init__(self, prefix="20ng", blind=False, strip=False):
        import pandas as pd

        from fit_20ng import PARQUET, clean_excerpt

        assert not blind, "blind applies to CloudTrail only"
        self.prefix, self.blind = prefix, False
        self.tasks = NEWSGROUP_TASKS
        arrays = np.load(DATA / f"{prefix}_toponymy.npz", allow_pickle=True)
        self.original = self.text = arrays["excerpt"]
        self.groups = arrays["newsgroup"]
        self.layers = arrays["labels"]
        self.n = len(self.text)
        frame = pd.read_parquet(PARQUET, columns=["post", "embedding"])
        assert len(frame) == self.n
        self.vectors = np.stack(frame["embedding"].values).astype(np.float32)
        self.detail = np.array([clean_excerpt(p.strip(), 900) for p in frame["post"]])
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())
        self.nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
        self.n_layers = topics["meta"]["n_layers"]
        for (layer, cluster), node in self.nodes.items():
            assert int((self.layers[layer] == cluster).sum()) == node["size"], (layer, cluster)
        finish_nodes(self, strip)
        self.lower = np.char.lower(self.text)

    def in_groups(self, *names):
        return np.isin(self.groups, names)

    def truth(self, task):
        return task_truth(self, task)


def finish_nodes(coll, strip):
    """Optionally blank summaries and explanations (names-only ablation); record how many topics have a summary."""
    if strip:
        for node in coll.nodes.values():
            node["summary"] = node["explanation"] = ""
    coll.strip = strip
    coll.summary_share = round(float(np.mean([bool((n.get("summary") or "").strip()) for n in coll.nodes.values()])), 3)


class Planted(Newsgroups):
    """Skewed 20 Newsgroups subsample with planted years and regions (planted_20ng.py)."""

    blurb = "posts from 20 Usenet newsgroups, each tagged with a year (2000 to 2023) and a region (A, B, C or D)."
    has_meta = True
    has_region = True

    def __init__(self, prefix="planted", blind=False, strip=False):
        import pandas as pd

        from fit_20ng import PARQUET, clean_excerpt

        assert not blind, "blind applies to CloudTrail only"
        self.prefix, self.blind = prefix, False
        self.tasks = PLANTED_TASKS
        arrays = np.load(DATA / f"{prefix}_toponymy.npz", allow_pickle=True)
        self.original = self.text = arrays["excerpt"]
        self.groups = arrays["newsgroup"]
        self.layers = arrays["labels"]
        self.year, self.region = arrays["year"], arrays["region"]
        self.n = len(self.text)
        frame = pd.read_parquet(PARQUET, columns=["post", "embedding"]).iloc[arrays["source_index"]]
        self.vectors = np.stack(frame["embedding"].values).astype(np.float32)
        self.detail = np.array([clean_excerpt(p.strip(), 900) for p in frame["post"]])
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())
        self.nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
        self.n_layers = topics["meta"]["n_layers"]
        for (layer, cluster), node in self.nodes.items():
            assert int((self.layers[layer] == cluster).sum()) == node["size"], (layer, cluster)
        finish_nodes(self, strip)
        self.lower = np.char.lower(self.text)


class Planted2(Planted):
    """The planted corpus with generated task instances along difficulty axes; truth is newsgroup, year and region only.

    find_*  find posts from one newsgroup, described in plain words with its jargon left out (20 groups, 120 to 900 posts)
    cmp_*   which of two subjects has more posts in one region or one period (counting, which search cannot do)
    after_* which region contributes the most posts about a subject since 2012 (two filters combined)
    """

    def __init__(self, prefix="planted", blind=False, strip=False):
        super().__init__(prefix, blind, strip)
        self.tasks = planted_v2_tasks(self)


GROUP_WORDS = {
    "alt.atheism": "arguments about whether gods exist and what follows if they do not",
    "comp.graphics": "producing, converting and displaying pictures and animations by computer",
    "comp.os.ms-windows.misc": "getting Microsoft's early-1990s desktop operating system to behave: crashes, settings and drivers",
    "comp.sys.ibm.pc.hardware": "choosing and troubleshooting the physical parts of a personal computer: drives, cards and memory",
    "comp.sys.mac.hardware": "buying, upgrading and repairing Apple's desktop and laptop computers",
    "comp.windows.x": "programming and configuring the windowing system used on Unix workstations",
    "rec.autos": "buying, driving and maintaining cars",
    "rec.motorcycles": "riding and maintaining two-wheeled motor vehicles",
    "rec.sport.baseball": "games, players and statistics of the summer bat-and-ball sport",
    "rec.sport.hockey": "games, teams and players of the winter ice sport played with sticks and a puck",
    "sci.crypt": "keeping messages secret from eavesdroppers, and the debates over who should hold the keys",
    "sci.electronics": "building and repairing circuits and electronic gadgets",
    "sci.med": "symptoms, treatments and medical advice from patients and people with training",
    "sci.space": "rockets, satellites, planets and space missions",
    "talk.politics.guns": "laws and arguments about owning weapons for self-defence",
    "talk.politics.mideast": "the conflicts and history of the countries around Israel and the Gulf",
    "talk.politics.misc": "general arguments about government, taxes and public policy",
    "soc.religion.christian": "Christian faith, scripture and church life",
    "talk.religion.misc": "arguments over religions and sects, especially fringe or contested movements",
    "misc.forsale": "people offering items for sale and haggling over prices",
}


def planted_v2_tasks(coll, seed=0):
    rng = random.Random(seed)
    tasks = {}
    for group, words in GROUP_WORDS.items():
        tasks["find_" + group.replace(".", "_")] = (f"Find posts from the discussion about {words}.", lambda c, g=group: c.in_groups(g))
    names = list(SUBJECTS)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    rng.shuffle(pairs)
    made = {"region": 0, "period": 0}
    for a, b in pairs:
        kind = "region" if made["region"] <= made["period"] else "period"
        if kind == "region":
            where = rng.choice("ABCD")
            mask = coll.region == where
            phrase = f"region {where}"
        else:
            lo, hi = rng.choice([(2000, 2011), (2012, 2023)])
            mask = (coll.year >= lo) & (coll.year <= hi)
            phrase = f"{lo} to {hi}"
        na, nb = int((subject_mask(coll, a) & mask).sum()), int((subject_mask(coll, b) & mask).sum())
        if min(na, nb) < 25 or max(na, nb) < 1.4 * min(na, nb) or made[kind] >= 8:
            continue
        made[kind] += 1
        tasks[f"cmp_{kind}_{made[kind]}"] = (
            f"Among the posts from {phrase}, which subject has more posts: {a} or {b}?" + options([a, b]),
            ("choice", lambda c, a=a, b=b, mask=mask: a if (subject_mask(c, a) & mask).sum() > (subject_mask(c, b) & mask).sum() else b),
        )
    for name in names:
        late = coll.year >= 2012
        counts = sorted(((int((subject_mask(coll, name) & late & (coll.region == r)).sum()), r) for r in "ABCD"), reverse=True)
        if counts[0][0] < 1.25 * max(counts[1][0], 1):
            continue
        tasks["after_" + name.split()[0].lower()] = (
            f"Since 2012, which region contributes the most posts about {name}?" + options(list("ABCD")),
            ("choice", lambda c, name=name: max("ABCD", key=lambda r: int((subject_mask(c, name) & (c.year >= 2012) & (c.region == r)).sum()))),
        )
    return tasks


def shuffle_names(coll, seed=0):
    """Control: permute names, summaries and keyphrases among the topics of each layer. Each topic keeps its documents,
    size and place in the tree, so any gain left over comes from the tree's structure rather than what the names say."""
    rng = random.Random(seed)
    fields = ("name", "summary", "explanation", "keyphrases")
    for layer in range(coll.n_layers):
        keys = sorted(k for k in coll.nodes if k[0] == layer)
        order = keys[:]
        rng.shuffle(order)
        saved = {k: {f: coll.nodes[k].get(f) for f in fields} for k in keys}
        for key, src in zip(keys, order):
            coll.nodes[key].update({f: saved[src][f] for f in fields if f in saved[src]})
    for node in coll.nodes.values():
        if "subtopics" in node:
            node["subtopics"] = [coll.nodes[tuple(k)]["name"] for k in node["children"] if tuple(k) in coll.nodes]
    coll.shuffled = True


class UNDebate(Newsgroups):
    """UN General Debate speeches, 1970 to 2015, in chunks of about 250 characters (fit_un.py). Metadata: year only."""

    blurb = "chunks of UN General Debate speeches, about 250 characters each, from 1970 to 2015; each chunk is tagged with its year."
    has_meta = True
    has_region = False

    def __init__(self, prefix="un", blind=False, strip=False):
        import pandas as pd

        from fit_un import PARQUET

        assert not blind, "blind applies to CloudTrail only"
        self.prefix, self.blind = prefix, False
        self.tasks = UN_TASKS
        arrays = np.load(DATA / f"{prefix}_toponymy.npz", allow_pickle=True)
        self.original = self.text = arrays["excerpt"]
        self.groups = arrays["country"]
        self.layers = arrays["labels"]
        self.year = arrays["year"]
        self.n = len(self.text)
        self.vectors = np.stack(pd.read_parquet(PARQUET, columns=["embedding"])["embedding"].to_numpy()).astype(np.float32)
        assert len(self.vectors) == self.n
        self.detail = None
        topics = json.loads((DATA / f"{prefix}_topics.json").read_text())
        self.nodes = {(n["layer"], n["cluster"]): n for n in topics["nodes"]}
        self.n_layers = topics["meta"]["n_layers"]
        for (layer, cluster), node in self.nodes.items():
            assert int((self.layers[layer] == cluster).sum()) == node["size"], (layer, cluster)
        finish_nodes(self, strip)
        self.lower = np.char.lower(self.text)
        self._regex = {}

    def matches(self, pattern):
        if pattern not in self._regex:
            rx = re.compile(pattern, re.IGNORECASE)
            self._regex[pattern] = np.array([bool(rx.search(t)) for t in self.original])
        return self._regex[pattern]


UN_DECADES = ["1970s", "1980s", "1990s", "2000s", "2010s"]


def decade_peak(pattern):
    def truth(c):
        hits = c.matches(pattern)
        return max(UN_DECADES, key=lambda d: int((hits & (c.year // 10 * 10 == int(d[:4]))).sum()))

    return truth


UN_TASKS = {
    "apartheid_early": ("Find speeches from 1970 to 1989 that mention apartheid.", lambda c: c.matches(r"apartheid") & (c.year <= 1989)),
    "climate_late": ("Find speeches from 1989 onward that mention climate change or global warming.", lambda c: c.matches(r"climate change|global warming") & (c.year >= 1989)),
    "disarmament": ("Find speeches that mention nuclear disarmament.", lambda c: c.matches(r"nuclear disarmament")),
    "share_development": (
        "What percentage of the speech passages mention development? Give your best estimate.",
        ("estimate", share(lambda c: c.matches(r"development"))),
    ),
    "rank_themes": (
        "Rank these themes from the most often mentioned to the least: apartheid; nuclear disarmament; climate change; HIV or AIDS.",
        ("rank", shares(**{
            "apartheid": lambda c: c.matches(r"apartheid"),
            "nuclear disarmament": lambda c: c.matches(r"nuclear disarmament"),
            "climate change": lambda c: c.matches(r"climate change|global warming"),
            "HIV or AIDS": lambda c: c.matches(r"\bHIV\b|\bAIDS\b"),
        })),
    ),
    "decade_climate": (
        "In which decade were climate change or global warming mentioned most often?" + options(UN_DECADES),
        ("choice", decade_peak(r"climate change|global warming")),
    ),
}


COLLECTIONS = {"cyber": Collection, "20ng": Newsgroups, "planted": Planted, "planted2": Planted2, "un": UNDebate}


def topic_id(node):
    return f"L{node['layer']}C{node['cluster']}"


def parse_topic(text):
    m = re.fullmatch(r"L(\d+)C(\d+)", str(text).strip())
    if not m:
        raise ValueError(f"topic id must look like L1C4, got {text!r}")
    return int(m.group(1)), int(m.group(2))


class Embedder:
    _lock = threading.Lock()
    _model = None

    @classmethod
    def encode(cls, text):
        with cls._lock:
            if cls._model is None:
                from sentence_transformers import SentenceTransformer

                cls._model = SentenceTransformer("all-mpnet-base-v2", device="cpu")
            return cls._model.encode([text], normalize_embeddings=True)[0].astype(np.float32)

    @classmethod
    def encode_many(cls, texts):
        cls.encode("warm up")
        with cls._lock:
            return cls._model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True).astype(np.float32)


def topic_index(coll):
    """Name, summary and keyphrases of every topic as searchable text, plus embeddings (built once per collection)."""
    if not hasattr(coll, "_topic_index"):
        keys = sorted(coll.nodes)
        texts = [" ".join([coll.nodes[k]["name"], coll.nodes[k].get("summary") or "", " ".join(coll.nodes[k]["keyphrases"][:8])]) for k in keys]
        if getattr(coll, "topic_vectors", "text") == "centroid":
            # each topic's mean document vector, in the same space as the query, instead of an embedding of its text
            vectors = np.stack([coll.vectors[coll.layers[k[0]] == k[1]].mean(axis=0) for k in keys])
            vectors = (vectors / np.linalg.norm(vectors, axis=1, keepdims=True)).astype(np.float32)
        else:
            vectors = Embedder.encode_many(texts)
        coll._topic_index = (keys, [t.lower() for t in texts], vectors)
    return coll._topic_index


class Toolbox:
    """The tools one run can call; `seen` records every document id the agent has been shown."""

    def __init__(self, coll):
        self.c = coll
        self.seen = set()

    def _session(self, i, chars=300):
        self.seen.add(int(i))
        row = {"id": int(i), "text": self.c.text[i][:chars]}
        if getattr(self.c, "has_meta", False):
            row["year"] = int(self.c.year[i])
            if getattr(self.c, "has_region", False):
                row["region"] = str(self.c.region[i])
        return row

    def _filter(self, year_from=None, year_to=None, region=None):
        """Boolean mask for the optional year and region filters, or None when no filter is given."""
        if year_from is None and year_to is None and region is None:
            return None
        mask = np.ones(self.c.n, dtype=bool)
        if year_from is not None:
            mask &= self.c.year >= int(year_from)
        if year_to is not None:
            mask &= self.c.year <= int(year_to)
        if region is not None:
            mask &= self.c.region == str(region).strip().upper()
        return mask

    def get_document(self, doc_id):
        i = int(doc_id)
        if not 0 <= i < self.c.n:
            return {"error": "no such document"}
        self.seen.add(i)
        return {"id": i, "text": (self.c.detail[i] if self.c.detail is not None else self.c.text[i])[:900]}

    def keyword_search(self, query, limit=10, year_from=None, year_to=None, region=None):
        terms = query.lower().split()
        if not terms:
            return {"error": "empty query"}
        mask = np.ones(self.c.n, dtype=bool)
        for t in terms:
            mask &= np.char.find(self.c.lower, t) >= 0
        allowed = self._filter(year_from, year_to, region)
        if allowed is not None:
            mask &= allowed
        hits = np.flatnonzero(mask)
        limit = min(int(limit), 15)
        picks = hits[np.linspace(0, len(hits) - 1, limit).astype(int)] if len(hits) > limit else hits
        return {"total_matches": int(len(hits)), "shown": [self._session(i) for i in dict.fromkeys(picks.tolist())]}

    def _nearest(self, query, k, allowed=None):
        sims = self.c.vectors @ Embedder.encode(query)
        if allowed is not None:
            sims = np.where(allowed, sims, -np.inf)
            k = min(k, int(allowed.sum()))
        if k <= 0:
            return np.array([], dtype=int), sims
        top = np.argpartition(-sims, k - 1)[:k]
        return top[np.argsort(-sims[top])], sims

    def semantic_search(self, query, limit=10, year_from=None, year_to=None, region=None):
        limit = min(int(limit), 15)
        top, sims = self._nearest(query, limit, self._filter(year_from, year_to, region))
        return {"shown": [{**self._session(i), "similarity": round(float(sims[i]), 3)} for i in top]}

    def list_topics(self, parent=None):
        if parent:
            nodes = [self.c.nodes[tuple(ch)] for ch in self.c.nodes[parse_topic(parent)]["children"]]
        else:
            nodes = [n for n in self.c.nodes.values() if n["layer"] == self.c.n_layers - 1]
        nodes = sorted(nodes, key=lambda n: -n["size"])
        return {"topics": [{"id": topic_id(n), "name": n["name"], "documents": n["size"], "summary": n["summary"]} for n in nodes]}

    def get_topic(self, topic_id_):
        node = self.c.nodes[parse_topic(topic_id_)]
        stats = node.get("stats", {})
        out = {
            "id": topic_id(node),
            "name": node["name"],
            "documents": node["size"],
            "summary": node["summary"],
            "explanation": node["explanation"][:600],
            "keyphrases": node["keyphrases"][:8],
        }
        for key, keep in (("top_calls", 6), ("top_errors", 4), ("identities", 5), ("agents", 5)):  # statistics exist for CloudTrail only
            if stats.get(key):
                out[key] = dict(list(stats[key].items())[:keep])
        if stats.get("error_share") is not None:
            out["error_share"] = stats["error_share"]
        out["subtopics"] = [{"id": f"L{a}C{b}", "name": self.c.nodes[(a, b)]["name"]} for a, b in node["children"]]
        return out

    def sample_documents(self, topic_id_, n=5):
        node = self.c.nodes[parse_topic(topic_id_)]
        return {"representative_documents": [self._session(i) for i in node["exemplar_indices"][: min(int(n), 8)]]}

    def find_topic(self, doc_id):
        i = int(doc_id)
        chain = []
        for layer in range(self.c.n_layers):
            cluster = int(self.c.layers[layer][i])
            if cluster >= 0:
                chain.append({"id": f"L{layer}C{cluster}", "name": self.c.nodes[(layer, cluster)]["name"]})
        return {"topics_fine_to_broad": chain}

    def _topic_row(self, node):
        return {"id": topic_id(node), "level": node["layer"], "name": node["name"], "documents": node["size"], "summary": (node.get("summary") or "")[:200]}

    def keyword_topics(self, query, limit=10, level=None):
        keys, lower, _ = topic_index(self.c)
        terms = query.lower().split()
        hits = sorted((k for k, t in zip(keys, lower) if all(w in t for w in terms) and (level is None or k[0] == int(level))), key=lambda k: -self.c.nodes[k]["size"])
        return {"total_matches": len(hits), "topics": [self._topic_row(self.c.nodes[k]) for k in hits[: min(int(limit), 15)]]}

    def semantic_topics(self, query, limit=8, level=None):
        keys, _, vectors = topic_index(self.c)
        sims = vectors @ Embedder.encode(query)
        order = [i for i in np.argsort(-sims) if level is None or keys[i][0] == int(level)]
        return {"topics": [{**self._topic_row(self.c.nodes[keys[i]]), "similarity": round(float(sims[i]), 3)} for i in order[: min(int(limit), 15)]]}

    def topic_breakdown(self, topic_id_=None, by="year"):
        if by == "region" and not getattr(self.c, "has_region", False):
            return {"error": "this collection has no region metadata; use by='year'"}
        if topic_id_:
            layer, cluster = parse_topic(topic_id_)
            members = self.c.layers[layer] == cluster
            label = topic_id(self.c.nodes[(layer, cluster)])
        else:
            members, label = np.ones(self.c.n, dtype=bool), "whole collection"
        values = self.c.year[members] if by == "year" else self.c.region[members]
        counts = Counter(values.tolist())
        return {"topic": label, "documents": int(members.sum()), "by": by, "counts": {str(k): counts[k] for k in sorted(counts)}}

    def oracle_table(self, by="year"):
        """Upper-bound control: the exact count of posts per newsgroup by year or region."""
        key = self.c.year if by == "year" else self.c.region
        table = {}
        for group in sorted(set(self.c.groups.tolist())):
            counts = Counter(key[self.c.groups == group].tolist())
            table[group] = {str(k): counts[k] for k in sorted(counts)}
        return table

    def search_topics(self, query, limit=5):
        top, sims = self._nearest(query, 100)
        counts = Counter(int(c) for c in self.c.layers[0][top] if c >= 0)
        out = []
        for cluster, hits in counts.most_common(min(int(limit), 8)):
            node = self.c.nodes[(0, cluster)]
            best = [int(i) for i in top if self.c.layers[0][i] == cluster][:2]
            out.append({"id": topic_id(node), "name": node["name"], "documents": node["size"], "hits_in_top_100": hits, "examples": [self._session(i) for i in best]})
        return {"closest_topics": out}


def fn(name, description, props=None, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {"type": "object", "properties": props or {}, "required": list(required)}}}


Q = {"query": {"type": "string"}}
SCHEMAS = {
    "get_document": fn("get_document", "Read more of one document's text by id.", {"doc_id": {"type": "integer"}}, ["doc_id"]),
    "keyword_search": fn(
        "keyword_search",
        "Case-insensitive search of the document text. All words must appear. Returns the total match count and up to 15 matching documents spread across the matches.",
        {**Q, "limit": {"type": "integer"}},
        ["query"],
    ),
    "semantic_search": fn("semantic_search", "Find the documents whose text is closest in meaning to the query. Returns up to 15 documents.", {**Q, "limit": {"type": "integer"}}, ["query"]),
    "list_topics": fn("list_topics", "List topics with names, sizes and one-line summaries. Without a parent: the broadest topics. With a parent id: its subtopics.", {"parent": {"type": "string", "description": "topic id such as L2C3"}}),
    "get_topic": fn("get_topic", "Details of one topic: summary, explanation, keyphrases, any statistics about its documents, and subtopics.", {"topic_id": {"type": "string"}}, ["topic_id"]),
    "sample_documents": fn("sample_documents", "Representative documents of a topic, chosen to cover it.", {"topic_id": {"type": "string"}, "n": {"type": "integer"}}, ["topic_id"]),
    "find_topic": fn("find_topic", "The topics, finest to broadest, that contain one document.", {"doc_id": {"type": "integer"}}, ["doc_id"]),
    "search_topics": fn("search_topics", "Find the finest topics closest in meaning to the query, with example documents.", {**Q, "limit": {"type": "integer"}}, ["query"]),
    "keyword_topics": fn("keyword_topics", "Keyword search over topic names, summaries and keyphrases in the topic tree. All words must appear. Returns topics with their level and document counts. Topics nest: a topic's documents are also counted in its parent topics, so never add counts across levels. Optionally restrict to one level (0 is the finest).", {**Q, "limit": {"type": "integer"}, "level": {"type": "integer"}}, ["query"]),
    "semantic_topics": fn("semantic_topics", "Find the topics whose name and summary are closest in meaning to the query. Returns topics with their level and document counts. Topics nest: a topic's documents are also counted in its parent topics, so never add counts across levels. Optionally restrict to one level (0 is the finest).", {**Q, "limit": {"type": "integer"}, "level": {"type": "integer"}}, ["query"]),
    "topic_breakdown": fn("topic_breakdown", "Number of documents in a topic (or the whole collection if no topic is given) for each year or each region.", {"topic_id": {"type": "string"}, "by": {"type": "string", "enum": ["year", "region"]}}),
    "oracle_table": fn("oracle_table", "Control tool: the exact number of documents per source newsgroup for each year or each region.", {"by": {"type": "string", "enum": ["year", "region"]}}),
}
FILTER_PROPS = {"year_from": {"type": "integer"}, "year_to": {"type": "integer"}, "region": {"type": "string", "description": "A, B, C or D"}}
SUBMIT = fn(
    "submit_answer",
    "Submit the final answer: the matching document ids.",
    {"doc_ids": {"type": "array", "items": {"type": "integer"}}, "rationale": {"type": "string"}},
    ["doc_ids"],
)
SUBMITS = {
    "find": SUBMIT,
    "estimate": fn("submit_answer", "Submit the estimate as a percentage between 0 and 100.", {"percent": {"type": "number"}, "rationale": {"type": "string"}}, ["percent"]),
    "rank": fn("submit_answer", "Submit the ranking, most documents first.", {"ranking": {"type": "array", "items": {"type": "string"}}, "rationale": {"type": "string"}}, ["ranking"]),
    "choice": fn("submit_answer", "Submit your choice of one option.", {"choice": {"type": "string"}, "rationale": {"type": "string"}}, ["choice"]),
    "mix": fn("submit_answer", "Submit the percentage for each part.", {"shares": {"type": "object", "additionalProperties": {"type": "number"}}, "rationale": {"type": "string"}}, ["shares"]),
}
TOPIC_TOOLS = ["list_topics", "get_topic", "sample_documents", "search_topics", "find_topic"]
ARMS = {
    "none": [],  # control: no search at all, so the answer comes from the model's prior knowledge
    "oracle": ["oracle_table", "get_document"],  # control: the exact label table, an upper bound (planted corpus only)
    "keyword": ["keyword_search", "get_document"],
    "semantic": ["semantic_search", "get_document"],
    "tree_ctx": ["semantic_search", "get_document"],  # the tree is in the prompt instead of behind tools
    "topic_search": ["semantic_search", "keyword_topics", "semantic_topics", "get_topic", "sample_documents", "get_document"],
    "toponymy": ["semantic_search", *TOPIC_TOOLS, "get_document"],
    "full": ["semantic_search", *TOPIC_TOOLS, "keyword_topics", "semantic_topics", "get_document"],
}
BREAKDOWN_ARMS = {"topic_search", "toponymy", "full"}  # arms with the tree get per-topic counts by year and region when the corpus has them
TREE_IN_PROMPT = {"tree_ctx", "full"}
HAS_TREE = TREE_IN_PROMPT | {"topic_search", "toponymy"}


def schemas_for(coll, arm):
    import copy

    meta = getattr(coll, "has_meta", False)
    regions = getattr(coll, "has_region", False)
    names = list(ARMS[arm]) + (["topic_breakdown"] if meta and arm in BREAKDOWN_ARMS else [])
    out = []
    for name in names:
        schema = copy.deepcopy(SCHEMAS[name])
        if meta and name in ("keyword_search", "semantic_search") and getattr(coll, "search_filters", True):
            props = {k: v for k, v in FILTER_PROPS.items() if regions or k != "region"}
            schema["function"]["parameters"]["properties"].update(props)
            schema["function"]["description"] += f" Optional filters: {', '.join(props)}."
        if name == "topic_breakdown" and not regions:
            schema["function"]["parameters"]["properties"]["by"] = {"type": "string", "enum": ["year"]}
            schema["function"]["description"] = schema["function"]["description"].replace("for each year or each region", "for each year")
        out.append(schema)
    return out


def run_tool(box, name, arguments):
    try:
        args = json.loads(arguments or "{}")
        if "topic_id" in args:
            args["topic_id_"] = args.pop("topic_id")
        result = getattr(box, name)(**args)
    except Exception as e:  # tool errors go back to the agent, as they would in production
        result = {"error": f"{type(e).__name__}: {e}"}
    text = json.dumps(result)
    limit = 20000 if name == "oracle_table" else MAX_CHARS  # the control's full table must not be cut
    return text if len(text) <= limit else text[:limit] + " ...[truncated]"


def cost_usd(model, prompt_tokens, completion_tokens):
    price_in, price_out, tier = PRICES[model]
    if tier and prompt_tokens > tier[0]:
        price_in, price_out = tier[1], tier[2]
    return (prompt_tokens * price_in + completion_tokens * price_out) / 1e6


def completion_kwargs(model):
    import gateway

    claude = model.startswith("claude")
    kwargs = dict(
        model=f"{'anthropic' if claude else 'openai'}/{model}",
        api_base=gateway.base_url("anthropic" if claude else "openai/v1"),
        api_key="NOT-USED",
        extra_headers=gateway.headers(),
        max_tokens=1500,
        num_retries=3,
        timeout=120,
        _skip_mcp_handler=True,  # tools= otherwise imports litellm's mcp support, which is not installed
        **REASONING_OFF.get(model, {}),
    )
    if claude or REASONING_OFF.get(model, {}).get("reasoning_effort") == "low":
        kwargs["temperature"] = 1  # these models reject other temperatures
    return kwargs


def run_agent(coll, model, arm, task, budget, advertise=False):
    import litellm

    box = Toolbox(coll)
    kind = kind_of(coll, task)
    submit = SUBMITS["find" if kind == "coverage" else kind]
    schemas = schemas_for(coll, arm) + [submit]
    extra = ""
    if arm in TREE_IN_PROMPT:
        extra += "\n\nTopic tree of the collection (topic id, name, number of documents, and a short summary for the broadest topics):\n" + render_tree(coll)
    if advertise and arm in HAS_TREE:
        extra += SERVER_INSTRUCTIONS
    ending = ENDINGS["find" if kind == "coverage" else kind].format(k=ANSWER_SIZE)
    messages = [
        {"role": "system", "content": SYSTEM.format(n=coll.n, blurb=coll.blurb, question=coll.tasks[task][0], ending=ending, budget=budget, extra=extra)},
        {"role": "user", "content": "Begin."},
    ]
    kwargs = completion_kwargs(model)
    used = Counter()
    calls = steps = nudges = prompt_tokens = completion_tokens = 0
    cost, submitted, error, t0 = 0.0, None, None, time.time()
    try:
        while submitted is None and nudges < 3 and steps < budget + 6:
            final = calls >= budget
            if final:
                messages.append({"role": "user", "content": "Tool budget used up. Call submit_answer now."})
            response = litellm.completion(
                messages=messages,
                tools=[submit] if final else schemas,
                tool_choice="required" if final or not ARMS[arm] else "auto",
                **kwargs,
            )
            steps += 1
            usage = response.usage
            prompt_tokens += usage.prompt_tokens
            completion_tokens += usage.completion_tokens
            cost += cost_usd(model, usage.prompt_tokens, usage.completion_tokens)
            msg = response.choices[0].message
            messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                nudges += 1
                messages.append({"role": "user", "content": "Use the tools to explore, then call submit_answer."})
                continue
            for call in msg.tool_calls:
                if call.function.name == "submit_answer":
                    try:
                        args = json.loads(call.function.arguments)
                        if kind in ("find", "coverage"):
                            submitted = [int(x) for x in args["doc_ids"]]
                        elif kind == "estimate":
                            submitted = float(args["percent"])
                        elif kind == "choice":
                            submitted = str(args["choice"])
                        elif kind == "mix":
                            submitted = {str(k): float(v) for k, v in args["shares"].items()}
                        else:
                            submitted = [str(x) for x in args["ranking"]]
                    except Exception:
                        error, nudges = "unreadable answer", 3
                    break
                calls += 1
                used[call.function.name] += 1
                messages.append({"role": "tool", "tool_call_id": call.id, "content": run_tool(box, call.function.name, call.function.arguments)})
    except Exception as e:
        error = f"{type(e).__name__}: {str(e)[:200]}"
    return {
        "submitted": submitted,
        "seen": sorted(box.seen),
        "calls": calls,
        "tools": dict(used),
        "first_tool": next(iter(used), None),
        "steps": steps,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost,
        "seconds": round(time.time() - t0, 1),
        "error": error,
        "answered": submitted is not None,
    }, messages


def score(coll, task, result):
    truth = coll.truth(task)
    kind, answer = kind_of(coll, task), result["submitted"]
    if kind == "estimate":  # full marks for the exact share, none at 10 points or more off
        error = 100.0 if answer is None else abs(answer - truth)
        return {"hits": round(error, 2), "score": max(0.0, 1 - error / 10), "n_submitted": int(answer is not None), "unseen": 0, "truth_size": round(truth, 2)}
    if kind == "choice":
        right = answer is not None and answer.strip().lower() == truth.lower()
        return {"hits": int(right), "score": float(right), "n_submitted": int(answer is not None), "unseen": 0, "truth_size": truth}
    if kind == "mix":  # one minus twice the total-variation distance between the stated and true shares
        said = {k: max(0.0, (answer or {}).get(k, 0.0)) for k in truth}
        total = sum(said.values()) or 1.0
        tv = 0.5 * sum(abs(100 * said[k] / total - truth[k]) for k in truth) / 100
        return {"hits": round(tv, 3), "score": max(0.0, 1 - 2 * tv), "n_submitted": len(answer or {}), "unseen": 0, "truth_size": len(truth)}
    if kind == "rank":  # Spearman correlation with the true order, rescaled to 0 to 1
        items = sorted(truth, key=lambda k: -truth[k])
        said = [a for a in (answer or []) if a in truth]
        said = list(dict.fromkeys(said)) + [k for k in items if k not in said]
        d = [said.index(k) - items.index(k) for k in items]
        rho = 1 - 6 * sum(x * x for x in d) / (len(items) * (len(items) ** 2 - 1))
        return {"hits": round(rho, 3), "score": (rho + 1) / 2, "n_submitted": len(answer or []), "unseen": 0, "truth_size": len(items)}
    ids = list(dict.fromkeys(i for i in (answer or []) if 0 <= i < coll.n))[:ANSWER_SIZE]
    seen = set(result["seen"])
    valid = [i for i in ids if i in seen]
    if truth is None:  # coverage: distinct actors among the sessions shown to the agent
        hits = len({coll.groups[i] for i in valid})
        return {"hits": hits, "score": hits / ANSWER_SIZE, "n_submitted": len(ids), "unseen": len(ids) - len(valid), "truth_size": len(set(coll.groups))}
    hits = int(sum(truth[i] for i in valid))
    return {
        "hits": hits,
        "score": hits / min(ANSWER_SIZE, int(truth.sum())),
        "n_submitted": len(ids),
        "unseen": len(ids) - len(valid),
        "truth_size": int(truth.sum()),
    }


def one_run(coll, model, arm, task, repeat, budget, tag, advertise=False):
    result, messages = run_agent(coll, model, arm, task, budget, advertise)
    row = {"model": model, "arm": arm, "task": task, "repeat": repeat, "prefix": coll.prefix, "blind": coll.blind, "strip": coll.strip, "advertised": advertise, "summary_share": coll.summary_share, **score(coll, task, result), **{k: v for k, v in result.items() if k not in ("seen", "submitted")}, "submitted": result["submitted"]}
    folder = OUT / tag / "transcripts"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{model}_{coll.prefix}_{arm}_{task}_{repeat}.json").write_text(json.dumps({"row": row, "messages": messages}, default=str))
    return row


def bootstrap(df, arm_a, arm_b=None, draws=4000, seed=0):
    """Mean score of an arm (or arm_a minus arm_b) with a 95% interval: resample tasks, then repeats within each task."""
    rng = np.random.default_rng(seed)
    by_task = {t: {a: g[g.arm == a]["score"].to_numpy() for a in (arm_a, arm_b) if a} for t, g in df.groupby("task")}
    tasks = [t for t in by_task if all(len(v) for v in by_task[t].values())]
    stats = []
    for _ in range(draws):
        means = []
        for t in rng.choice(tasks, len(tasks)):
            m = {a: rng.choice(v, len(v)).mean() for a, v in by_task[t].items()}
            means.append(m[arm_a] - m[arm_b] if arm_b else m[arm_a])
        stats.append(np.mean(means))
    point = np.mean([np.mean(by_task[t][arm_a]) - (np.mean(by_task[t][arm_b]) if arm_b else 0) for t in tasks])
    return point, *np.percentile(stats, [2.5, 97.5])


def uses_tree(tools):
    return isinstance(tools, dict) and bool(({"keyword_topics", "semantic_topics"} | set(TOPIC_TOOLS)) & set(tools))


def summarise(rows):
    import pandas as pd

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\nMean score by arm and task (hits / min(10, matches); coverage: distinct actors / 10):")
    print(df.pivot_table(index="arm", columns="task", values="score", aggfunc="mean").round(2).T.to_string())
    print("\nBy arm, mean over tasks with 95% interval (tasks, then repeats, resampled):")
    for arm in [a for a in ARMS if a in set(df.arm)]:
        m, lo, hi = bootstrap(df, arm)
        g = df[df.arm == arm]
        tree_use = f"  topic tools used in {g.tools.map(uses_tree).mean():.0%} of runs" if "tools" in g else ""
        print(f"  {arm:12s} {m:.2f} [{lo:.2f}, {hi:.2f}]  calls {g.calls.mean():4.1f}  prompt tokens {g.prompt_tokens.mean():8.0f}  cost ${g.cost_usd.mean():.4f}  unseen ids {g.unseen.mean():.2f}  unanswered {int((~g.answered).sum())}  errors {int(g.error.notna().sum())}{tree_use}")
    if "toponymy" in set(df.arm):
        for other in [a for a in ARMS if a != "toponymy" and a in set(df.arm)]:
            m, lo, hi = bootstrap(df, "toponymy", other)
            print(f"  toponymy minus {other}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
    print(f"\nTotal cost: ${df['cost_usd'].sum():.2f} over {len(df)} runs")


def analyse(paths):
    import pandas as pd

    df = pd.concat([pd.read_json(p, lines=True) for p in paths])
    for column, default in (("strip", False), ("advertised", False), ("summary_share", float("nan"))):
        if column not in df:
            df[column] = default
    df[["strip", "advertised"]] = df[["strip", "advertised"]].fillna(False)
    for key, g in df.groupby(["model", "prefix", "blind", "strip", "advertised"]):
        print(f"\n===== model {key[0]}, hierarchy {key[1]} (summaries on {g.summary_share.iloc[0]:.0%} of topics), identity redacted: {key[2]}, summaries stripped: {key[3]}, tree advertised: {key[4]}, {len(g)} runs =====")
        summarise(g.to_dict("records"))


def selftest(collection, prefix, blind=False, strip=False):
    coll = COLLECTIONS[collection](prefix, blind, strip)
    print(f"{coll.n} documents, {len(coll.nodes)} topics, blind={blind}, summaries on {coll.summary_share:.0%} of topics")
    for t in coll.tasks:
        truth = coll.truth(t)
        kind = kind_of(coll, t)
        detail = {"coverage": f"{len(set(coll.groups))} groups", "estimate": f"truth {truth:.1f}%" if kind == "estimate" else "", "rank": json.dumps({k: round(v, 1) for k, v in truth.items()}) if kind == "rank" else "", "find": f"{int(truth.sum()) if kind == 'find' else 0} matches", "choice": f"truth {truth}" if kind == "choice" else "", "mix": json.dumps({k: round(v, 1) for k, v in truth.items()}) if kind == "mix" else ""}[kind]
        print(f"  {t} [{kind}]: {detail}")
    print(f"  topic tree in prompt: {len(render_tree(coll))} characters")
    box = Toolbox(coll)
    probe = {
        "cyber": ("snapshot shared", "someone copied a disk snapshot to another account", 8989),
        "20ng": ("hockey", "people arguing about whether God exists", 100),
        "planted": ("encryption", "people arguing about whether God exists", 100),
    }[collection]
    for name, args in [
        ("keyword_search", {"query": probe[0]}),
        ("semantic_search", {"query": probe[1]}),
        ("list_topics", {}),
        ("list_topics", {"parent": f"L{coll.n_layers - 1}C0"}),
        ("get_topic", {"topic_id": "L1C0"}),
        ("sample_documents", {"topic_id_": "L0C0"}),
        ("find_topic", {"doc_id": probe[2]}),
        ("search_topics", {"query": probe[1]}),
        ("keyword_topics", {"query": probe[0]}),
        ("semantic_topics", {"query": probe[1]}),
        ("get_document", {"doc_id": 5}),
        ("get_topic", {"topic_id": "nonsense"}),
    ]:
        out = run_tool(box, name, json.dumps(args))
        print(f"\n{name}({args}) -> {len(out)} chars\n{out[:260]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--arms", nargs="+", default=None, choices=list(ARMS), help="default: every arm, except oracle on corpora without region metadata")
    parser.add_argument("--collection", default="cyber", choices=list(COLLECTIONS))
    parser.add_argument("--tasks", nargs="+", default=None, help="default: all tasks, or the ones not needing identity with --blind")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--budget", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--prefix", default=None, help="hierarchy to use: data/<prefix>_topics.json and _toponymy.npz (default: cyber or 20ng)")
    parser.add_argument("--blind", action="store_true", help="CloudTrail only: redact who acted from the text, embeddings and topic text")
    parser.add_argument("--strip-summaries", action="store_true", help="blank topic summaries and explanations, leaving names and keyphrases")
    parser.add_argument("--no-search-filters", action="store_true", help="remove the year and region filters from keyword and semantic search, so counting questions need the tree's breakdown tool")
    parser.add_argument("--topic-vectors", default="text", choices=["text", "centroid"], help="what semantic topic search matches a query against: an embedding of the topic's text, or its centroid")
    parser.add_argument("--shuffle-names", action="store_true", help="control: permute topic names, summaries and keyphrases within each layer")
    parser.add_argument("--advertise", action="store_true", help="tell arms with a topic tree that it is the best source for broad questions, as an MCP server's instructions would")
    parser.add_argument("--tag", default="pilot")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--analyse", nargs="+", metavar="JSONL", help="summarise existing result files and exit")
    args = parser.parse_args()
    args.prefix = args.prefix or args.collection
    if args.analyse:
        return analyse(args.analyse)
    if args.selftest:
        return selftest(args.collection, args.prefix, args.blind, args.strip_summaries)
    coll = COLLECTIONS[args.collection](args.prefix, args.blind, args.strip_summaries)
    if args.shuffle_names:
        shuffle_names(coll)
    coll.search_filters = not args.no_search_filters
    coll.topic_vectors = args.topic_vectors
    tasks = args.tasks or [t for t in coll.tasks if not (args.blind and t in IDENTITY_TASKS)]
    assert all(t in coll.tasks for t in tasks), f"unknown task for {args.collection}: {tasks}"
    arms = args.arms or [a for a in ARMS if a != "oracle" or getattr(coll, "has_region", False)]
    assert "oracle" not in arms or getattr(coll, "has_region", False), "the oracle arm needs the planted corpus"
    jobs = [(arm, task, r) for r in range(args.repeats) for task in tasks for arm in arms]
    print(f"{len(jobs)} runs of {args.model}, budget {args.budget} calls, hierarchy {args.prefix}, blind {args.blind}, advertise {args.advertise}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    topic_index(coll)
    path = OUT / f"{args.tag}_{args.model}_{args.prefix}{'_blind' if args.blind else ''}{'_nosummary' if args.strip_summaries else ''}{'_shuffled' if args.shuffle_names else ''}{'_nofilters' if args.no_search_filters else ''}{'_centroid' if args.topic_vectors == 'centroid' else ''}{'_adv' if args.advertise else ''}.jsonl"
    rows = []
    with ThreadPoolExecutor(args.workers) as pool, path.open("w") as sink:
        futures = [pool.submit(one_run, coll, args.model, arm, task, r, args.budget, args.tag, args.advertise) for arm, task, r in jobs]
        for f in futures:
            row = f.result()
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(f"  {row['arm']:9s} {row['task']:16s} r{row['repeat']} score {row['score']:.2f} calls {row['calls']:2d} ${row['cost_usd']:.3f} {row['error'] or ''}", flush=True)
    summarise(rows)
    print(f"\nrows: {path}")


if __name__ == "__main__":
    main()
