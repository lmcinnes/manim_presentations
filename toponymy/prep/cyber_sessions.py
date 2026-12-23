"""Turn the flaws.cloud CloudTrail events into actor sessions and compare session embeddings.

A session is one source IP and user agent with no gap over 30 minutes: a bag of API calls that
reads as a behaviour (bucket brute force, IAM recon, instance spam), which clusters and names far
better than single events.

Run with the prep environment:  prep/.venv/bin/python prep/cyber_sessions.py
Writes prep/cache/flaws/sessions.parquet, session vectors, and prep/out/sessions_bakeoff.{json,png}.
"""

import glob
import gzip
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from cyber_prep import agent_family, agent_os, identity

HERE = Path(__file__).resolve().parent
RAW = HERE / "cache" / "flaws" / "flaws_cloudtrail_logs"
CACHE = HERE / "cache" / "flaws"
OUT = HERE / "out"
GAP = pd.Timedelta(minutes=30)
MIN_EVENTS = 3
MAX_SESSIONS = 30000
SEED = 0


def load_events():
    path = CACHE / "events_v2.parquet"
    if path.exists():
        return pd.read_parquet(path)
    rows = []
    for f in sorted(glob.glob(str(RAW / "*.json.gz"))):
        for rec in json.load(gzip.open(f))["Records"]:
            kind, name = identity(rec)
            ua = rec.get("userAgent") or ""
            rows.append(
                (
                    rec.get("eventTime", ""),
                    rec.get("sourceIPAddress") or "",
                    ua[:200],
                    (rec.get("eventSource") or "").replace(".amazonaws.com", ""),
                    rec.get("eventName", ""),
                    rec.get("errorCode") or "",
                    kind,
                    name,
                    agent_family(ua),
                    agent_os(ua),
                    rec.get("awsRegion", ""),
                )
            )
    df = pd.DataFrame(rows, columns=["time", "ip", "ua", "service", "action", "error", "identity_type", "identity", "agent", "os", "region"])
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.to_parquet(path)
    return df


def sessionize(df):
    df = df.sort_values(["ip", "ua", "time"]).reset_index(drop=True)
    new_actor = (df["ip"] != df["ip"].shift()) | (df["ua"] != df["ua"].shift())
    gap = df["time"].diff() > GAP
    df["session"] = (new_actor | gap).cumsum() - 1
    return df


def fmt_count(n):
    return f"{n:,}"


def summarise(g):
    """One session as tokens (for the sparse embedding) and as text (for the LLM and the text embedding)."""
    calls = Counter(g["service"] + ":" + g["action"])
    call_errors = Counter((g["service"] + ":" + g["action"] + "!" + g["error"])[g["error"] != ""])
    errors = Counter(g["error"][g["error"] != ""])
    who = Counter((g["identity_type"] + " " + g["identity"]).str.strip())
    tokens = Counter()
    tokens.update(calls)
    tokens.update(call_errors)
    tokens.update({f"error:{k}": v for k, v in errors.items()})
    tokens.update({f"who:{k}": v for k, v in who.items()})
    agent, os_name = g["agent"].iloc[0], g["os"].iloc[0]
    tokens[f"agent:{agent}"] += len(g)
    if os_name:
        tokens[f"os:{os_name}"] += len(g)
    n_regions = g["region"].nunique()
    tokens[f"regions:{'one' if n_regions == 1 else 'few' if n_regions <= 3 else 'many'}"] += len(g)

    minutes = (g["time"].iloc[-1] - g["time"].iloc[0]).total_seconds() / 60
    err_share = (g["error"] != "").mean()
    top_calls = ", ".join(f"{k.split(':')[1]} ({k.split(':')[0]}) x{fmt_count(v)}" for k, v in calls.most_common(6))
    top_errors = ", ".join(f"{k} x{fmt_count(v)}" for k, v in errors.most_common(3)) or "none"
    text = (
        f"{fmt_count(len(g))} API calls over {minutes:.0f} minutes by {who.most_common(1)[0][0]} "
        f"via {agent}{' on ' + os_name if os_name else ''} in {n_regions} region{'s' if n_regions != 1 else ''}. "
        f"Calls: {top_calls}. Errors ({err_share:.0%} of calls): {top_errors}."
    )
    return tokens, text, {
        "n_events": len(g),
        "minutes": round(minutes, 1),
        "error_share": round(float(err_share), 3),
        "top_call": calls.most_common(1)[0][0],
        "top_error": errors.most_common(1)[0][0] if errors else "",
        "who": who.most_common(1)[0][0],
        "agent": agent,
        "regions": n_regions,
        "start": str(g["time"].iloc[0]),
        "distinct_calls": len(calls),
    }


def evaluate(name, vectors, sessions, metric="cosine"):
    import fast_hdbscan
    import umap
    from sklearn.metrics import normalized_mutual_info_score

    coords = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.05, metric=metric, random_state=SEED).fit_transform(vectors)
    labels = fast_hdbscan.HDBSCAN(min_cluster_size=40, min_samples=10).fit_predict(coords)
    clustered = labels >= 0

    def purity(target):
        total = sum(pd.Series(target[labels == c]).value_counts().iloc[0] for c in np.unique(labels[clustered]))
        return round(total / max(clustered.sum(), 1), 3)

    behaviour = (sessions["top_call"] + "!" + sessions["top_error"]).to_numpy()
    stats = {
        "embedding": name,
        "clusters": int(labels.max() + 1),
        "noise": round(float(1 - clustered.mean()), 3),
        "purity_top_call": purity(sessions["top_call"].to_numpy()),
        "purity_behaviour": purity(behaviour),
        "purity_who": purity(sessions["who"].to_numpy()),
        "nmi_behaviour": round(float(normalized_mutual_info_score(behaviour[clustered], labels[clustered])), 3),
    }
    return stats, coords.astype(np.float32), labels


def plot(results, sessions, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    service = sessions["top_call"].str.split(":").str[0]
    top = service.value_counts().index[:9]
    colour = service.where(service.isin(top), "other")
    palette = dict(zip(list(top) + ["other"], plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 7))
    for ax, (stats, coords, _) in zip(axes, results):
        ax.scatter(coords[:, 0], coords[:, 1], s=1, c=[palette[c] for c in colour], alpha=0.6)
        ax.set_title(f"{stats['embedding']}: {stats['clusters']} clusters, behaviour purity {stats['purity_behaviour']}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[-1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in palette.items()], loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    start = time.time()
    events = sessionize(load_events())
    print(f"{len(events)} events, {events['session'].nunique()} sessions in {time.time() - start:.0f}s")
    sizes = events.groupby("session").size()
    keep = sizes.index[sizes >= MIN_EVENTS]
    if len(keep) > MAX_SESSIONS:
        keep = np.sort(np.random.default_rng(SEED).choice(keep, MAX_SESSIONS, replace=False))
    events = events[events["session"].isin(keep)]
    token_rows, texts, meta = [], [], []
    for _, g in events.groupby("session", sort=True):
        tokens, text, info = summarise(g)
        token_rows.append(tokens)
        texts.append(text)
        meta.append(info)
    sessions = pd.DataFrame(meta)
    sessions["text"] = texts
    sessions.to_parquet(CACHE / "sessions.parquet")
    print(f"{len(sessions)} sessions with >= {MIN_EVENTS} events, summarised in {time.time() - start:.0f}s")

    from sklearn.feature_extraction import DictVectorizer
    from sklearn.preprocessing import normalize
    from vectorizers.transformers import InformationWeightTransformer
    from sentence_transformers import SentenceTransformer

    counts = DictVectorizer().fit_transform(token_rows).tocsr()
    weighted = normalize(InformationWeightTransformer().fit_transform(counts).tocsr().astype(np.float32))
    text_vectors = SentenceTransformer("all-mpnet-base-v2").encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
    combined = (sp.hstack([sp.csr_matrix(text_vectors), weighted]) / np.sqrt(2)).tocsr()
    sp.save_npz(CACHE / "session_tokens.npz", weighted)
    np.save(CACHE / "session_text.npy", text_vectors)

    results = [
        evaluate("session tokens (counts + information weight)", weighted, sessions),
        evaluate("session text (all-mpnet-base-v2)", text_vectors, sessions),
        evaluate("tokens + text", combined, sessions),
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "sessions_bakeoff.json").write_text(json.dumps([r[0] for r in results], indent=1))
    np.savez_compressed(CACHE / "sessions_bakeoff.npz", **{f"coords{i}": r[1] for i, r in enumerate(results)}, **{f"labels{i}": r[2] for i, r in enumerate(results)})
    plot(results, sessions, OUT / "sessions_bakeoff.png")
    for stats, _, _ in results:
        print(stats)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
