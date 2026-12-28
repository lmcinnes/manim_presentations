"""CloudTrail sessions from the public flaws.cloud logs: download, sessionise, describe, embed, map, and name with Toponymy.

Data: Summit Route, Public dataset of CloudTrail logs from flaws.cloud (1.94M anonymized API calls, 2017-2020,
about 240 MB): https://summitroute.com/blog/2020/10/09/public_dataset_of_cloudtrail_logs_from_flaws_cloud/

1. Sessions: one source address and user agent, split at any gap over 30 minutes, at least 3 calls.
2. Each session described in one templated sentence (calls, minutes, identity, tool, top calls, errors).
3. The usual text pipeline: sentence-transformer embeddings, UMAP, Toponymy with Cohere command-a.

Run from prep/ (COHERE_API_KEY in the environment):  .venv/bin/python cloudtrail_fit.py
Writes out/fits/cloudtrail_{topics.json,map.npz,vectors.npy,sessions.parquet,events.parquet,map_static.png}, which
the CloudTrail map experiments (wasserstein_counts.py, fair_umap.py, fit_cloudtrail_06.py, naming_eval.py, ...) read.
"""

import gzip
import json
import re
import tarfile
import urllib.request
from collections import Counter

from paths import CACHE, FITS

import numpy as np
import pandas as pd

DATA_DIR = CACHE / "flaws_logs"   # the logs are downloaded and unpacked here
OUT_DIR = FITS                     # topic names, labels and session tables are saved here
URL = "https://summitroute.com/downloads/flaws_cloudtrail_logs.tar"

SESSION_GAP = pd.to_timedelta(30, unit="min")
MIN_CALLS = 3
EMBEDDING_MODEL = "all-mpnet-base-v2"
LLM_MODEL = "command-a-03-2025"
SEED = 0


# ## 1. Download the logs


log_dir = DATA_DIR / "flaws_cloudtrail_logs"
if not log_dir.exists():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tar_path = DATA_DIR / "flaws_cloudtrail_logs.tar"
    if not tar_path.exists():
        urllib.request.urlretrieve(URL, tar_path)
    with tarfile.open(tar_path) as tar:
        tar.extractall(DATA_DIR, filter="data")

files = sorted(log_dir.glob("*.json.gz"))
print(f"{len(files)} log files")


# ## 2. One row per API call
# 
# Keep the fields that describe behaviour: when, from where, with what tool, which call, whether it
# failed, and who made it. User agents are reduced to a tool family and operating system.


def tool_family(ua):
    ua = (ua or "").lstrip("[")
    if not ua:
        return "unknown"
    if "kali" in ua.lower():
        return "kali"
    if ua.endswith(".amazonaws.com"):
        return ua.split(".")[0] + " service"
    if ua.startswith("Mozilla") or "console" in ua.lower():
        return "web console"
    return re.split(r"[/ ]", ua)[0]


def operating_system(ua):
    ua = (ua or "").lower()
    return next((name for name in ("linux", "darwin", "windows") if name in ua), "")


def who(record):
    identity = record.get("userIdentity") or {}
    kind, arn = identity.get("type", "unknown"), identity.get("arn") or ""
    if ":user/" in arn:
        return f"{kind} user {arn.split(':user/')[-1]}"
    if ":assumed-role/" in arn:
        return f"{kind} role {arn.split(':assumed-role/')[-1].split('/')[0]}"
    if kind == "Root":
        return "Root root"
    if kind == "AWSService":
        return f"{kind} {identity.get('invokedBy', 'service')}"
    return kind


rows = []
for path in files:
    for rec in json.load(gzip.open(path))["Records"]:
        ua = rec.get("userAgent") or ""
        rows.append({
            "time": rec.get("eventTime", ""),
            "ip": rec.get("sourceIPAddress") or "",
            "ua": ua[:200],
            "service": (rec.get("eventSource") or "").replace(".amazonaws.com", ""),
            "action": rec.get("eventName", ""),
            "error": rec.get("errorCode") or "",
            "who": who(rec),
            "tool": tool_family(ua),
            "os": operating_system(ua),
            "region": rec.get("awsRegion", ""),
        })
events = pd.DataFrame(rows)
events["time"] = pd.to_datetime(events["time"], utc=True)
del rows
print(f"{len(events):,} API calls")


# ## 3. Group calls into sessions
# 
# A session is one source address and user agent with no gap over 30 minutes. Very short sessions
# carry too little behaviour to name, so keep those with at least three calls.


events = events.sort_values(["ip", "ua", "time"]).reset_index(drop=True)
new_actor = (events["ip"] != events["ip"].shift()) | (events["ua"] != events["ua"].shift())
long_gap = events["time"].diff() > SESSION_GAP
events["session"] = (new_actor | long_gap).cumsum() - 1

sizes = events.groupby("session").size()
events = events[events["session"].isin(sizes.index[sizes >= MIN_CALLS])]
print(f"{events['session'].nunique():,} sessions with at least {MIN_CALLS} calls")


# ## 4. Describe each session in one sentence
# 
# This is the hand-crafted step. The template carries the facts that separate one kind of activity
# from another; the same facts are kept as columns for the statistics later.


def describe(calls):
    call_counts = Counter(calls["action"] + " (" + calls["service"] + ")")
    failed = calls["error"] != ""
    error_counts = Counter(calls.loc[failed, "error"])
    minutes = (calls["time"].iloc[-1] - calls["time"].iloc[0]).total_seconds() / 60
    identity = calls["who"].value_counts().index[0]
    tool, os_name = calls["tool"].iloc[0], calls["os"].iloc[0]
    regions = calls["region"].nunique()
    top_calls = ", ".join(f"{c} x{n:,}" for c, n in call_counts.most_common(6))
    top_errors = ", ".join(f"{e} x{n:,}" for e, n in error_counts.most_common(3)) or "none"
    sentence = (
        f"{len(calls):,} API calls over {minutes:.0f} minutes by {identity} "
        f"via {tool}{' on ' + os_name if os_name else ''} in {regions} region{'s' if regions != 1 else ''}. "
        f"Calls: {top_calls}. Errors ({failed.mean():.0%} of calls): {top_errors}."
    )
    return {
        "text": sentence,
        "n_calls": len(calls),
        "minutes": minutes,
        "who": identity,
        "tool": tool,
        "regions": regions,
        "error_share": failed.mean(),
        "top_call": (calls["service"] + ":" + calls["action"]).value_counts().index[0],
        "top_error": error_counts.most_common(1)[0][0] if error_counts else "",
        "identities": ", ".join(sorted(set(calls["who"]))),
        "start": calls["time"].iloc[0],
    }


sessions = pd.DataFrame([describe(calls) for _, calls in events.groupby("session", sort=True)])
for text in sessions["text"].sample(3, random_state=SEED):
    print(text, "\n")


# ## 5. Embed and map
# 
# An off-the-shelf sentence model is enough once the sessions are sentences. More neighbours and a
# PCA start give UMAP a map with readable regions rather than scattered dust.


from sentence_transformers import SentenceTransformer
import umap

embedder = SentenceTransformer(EMBEDDING_MODEL)
vectors = embedder.encode(sessions["text"].tolist(), batch_size=128, normalize_embeddings=True, show_progress_bar=True)
coords = umap.UMAP(n_neighbors=50, min_dist=0.25, metric="cosine", init="pca").fit_transform(vectors)


# ## 6. Cluster and name with Toponymy
# 
# The two descriptions tell the LLM what it is looking at. The rest is Toponymy's default text
# pipeline: a hierarchy of clusters, keyphrases, exemplar sessions, and a name and summary per topic.


from toponymy import Toponymy, ToponymyClusterer
from toponymy.cluster_layer import ClusterLayerSummaryText
from toponymy.llm_wrappers import AsyncCohereNamer

llm = AsyncCohereNamer(
    model=LLM_MODEL,
    max_concurrent_requests=16,
    llm_specific_instructions=(
        "Write every topic name as plain English words separated by single spaces: no underscores, "
        "no camelCase and no words run together. Keep names to at most six words and never leave a name empty."
    ),
)
topic_model = Toponymy(
    llm_wrapper=llm,
    text_embedding_model=embedder,
    clusterer=ToponymyClusterer(min_clusters=4, base_n_clusters=60),
    layer_class=ClusterLayerSummaryText,
    object_description="AWS CloudTrail activity sessions (API calls from one source address and user agent)",
    corpus_description="anonymized AWS CloudTrail logs from the flaws.cloud cloud security training site, mostly attacker activity",
    exemplar_delimiters=["<SESSION>\n", "\n</SESSION>\n\n"],
)
from toponymy.llm_wrappers import FailFastLLMError

# Cohere occasionally answers "no valid response generated", which Toponymy treats as fatal; try again
for attempt in range(3):
    try:
        topic_model.fit(sessions["text"].tolist(), vectors, coords, exemplar_method="facility_location")
        break
    except FailFastLLMError as error:
        print(f"attempt {attempt + 1} failed: {str(error)[:120]}")
else:
    raise RuntimeError("naming failed three times")
print("topics per layer:", [len(names) for names in topic_model.topic_names_])


# ## 7. Save the fit
# 
# Names, summaries, labels and map coordinates, plus what the exploration notebook needs to check them:
# the sentence embeddings, the per-session facts, and the per-call table (identity, service, action,
# error, client tool, OS, region) used to work out each session's flaws.cloud stage and to build count vectors. The same files let a run of the refactored
# Toponymy, with statistics annotators, be compared against this one on the same sessions.


OUT_DIR.mkdir(parents=True, exist_ok=True)
labels = np.stack([layer.cluster_labels for layer in topic_model.cluster_layers_])
result = {
    "embedding_model": EMBEDDING_MODEL,
    "llm": LLM_MODEL,
    "n_sessions": len(sessions),
    "layers": [
        {
            "names": topic_model.topic_names_[i],
            "summaries": topic_model.topic_summaries_[i],
            "sizes": [int((labels[i] == c).sum()) for c in range(len(topic_model.topic_names_[i]))],
        }
        for i in range(len(labels))
    ],
}
(OUT_DIR / "cloudtrail_topics.json").write_text(json.dumps(result, indent=1))
np.savez_compressed(OUT_DIR / "cloudtrail_map.npz", coords=coords, labels=labels)
np.save(OUT_DIR / "cloudtrail_vectors.npy", vectors)
# sessions were built by grouping on the sorted session ids, so this lines them up with the call table
sessions.assign(session=np.sort(events["session"].unique())).to_parquet(OUT_DIR / "cloudtrail_sessions.parquet")
events[["session", "who", "service", "action", "error", "tool", "os", "region"]].to_parquet(OUT_DIR / "cloudtrail_events.parquet")
print("saved to", OUT_DIR)
print("broadest topics:", topic_model.topic_names_[-1])


# ## 8. A first look
# 
# A static map of the broadest topics, as a quick check that the fit looks sensible. The interactive
# version, with every layer, hover text and colour-by menus, is in the exploration notebook.


import datamapplot

# the LLM occasionally returns no name; show that rather than a blank label
names = [name or "(naming failed)" for name in topic_model.topic_names_[-1]]
broadest = np.array(names + ["Unlabelled"], dtype=object)[labels[-1]]
fig, ax = datamapplot.create_plot(
    coords,
    broadest,
    title="flaws.cloud CloudTrail sessions",
    sub_title=f"{len(coords):,} sessions; the broadest of Toponymy's topics",
    label_font_size=11,
    font_family="DejaVu Sans",  # ships with matplotlib, so no missing-font warnings
)
fig.savefig(OUT_DIR / "cloudtrail_map_static.png", dpi=150, bbox_inches="tight")

