"""Sample the public flaws.cloud CloudTrail logs and compare embeddings for clustering.

Run with the prep environment:  prep/.venv/bin/python prep/cyber_prep.py
Data: Summit Route, "Public dataset of CloudTrail logs from flaws.cloud" (anonymized, 1.94M events, 2017-2020).
Writes prep/cache/flaws/sample.parquet, embeddings, and prep/out/cyber_bakeoff.{json,png}.
"""

import glob
import gzip
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
RAW = HERE / "cache" / "flaws" / "flaws_cloudtrail_logs"
CACHE = HERE / "cache" / "flaws"
OUT = HERE / "out"
CAP_PER_SIGNATURE = 12
TARGET = 25000
SEED = 0


def agent_family(ua):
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


def agent_os(ua):
    ua = (ua or "").lower()
    for os_name in ("linux", "darwin", "windows"):
        if os_name in ua:
            return os_name
    return ""


def identity(rec):
    uid = rec.get("userIdentity") or {}
    kind = uid.get("type", "unknown")
    arn = uid.get("arn") or ""
    name = ""
    if ":user/" in arn:
        name = "user " + arn.split(":user/")[-1]
    elif ":assumed-role/" in arn:
        name = "role " + arn.split(":assumed-role/")[-1].split("/")[0]
    elif kind == "Root":
        name = "root"
    elif kind == "AWSService":
        name = uid.get("invokedBy", "service")
    return kind, name


def params_text(params, limit=160):
    if not isinstance(params, dict):
        return ""
    parts = []
    for key, value in params.items():
        value = json.dumps(value, separators=(",", ":")) if not isinstance(value, str) else value
        parts.append(f"{key}={value[:40]}")
    return "; ".join(parts)[:limit]


def load_events():
    rows = []
    for path in sorted(glob.glob(str(RAW / "*.json.gz"))):
        for rec in json.load(gzip.open(path))["Records"]:
            kind, name = identity(rec)
            ua = rec.get("userAgent", "")
            rows.append(
                {
                    "time": rec.get("eventTime", ""),
                    "service": (rec.get("eventSource") or "").replace(".amazonaws.com", ""),
                    "action": rec.get("eventName", ""),
                    "error": rec.get("errorCode") or "",
                    "message": (rec.get("errorMessage") or "")[:120],
                    "identity_type": kind,
                    "identity": name,
                    "agent": agent_family(ua),
                    "os": agent_os(ua),
                    "region": rec.get("awsRegion", ""),
                    "readonly": str(rec.get("readOnly", "")),
                    "params": params_text(rec.get("requestParameters")),
                }
            )
    return pd.DataFrame(rows)


def sample(df):
    signature = df[["service", "action", "error", "identity_type", "agent"]].astype(str).agg("|".join, axis=1)
    df = df.assign(signature=signature)
    capped = df.groupby("signature", group_keys=False).apply(
        lambda g: g.sample(min(len(g), CAP_PER_SIGNATURE), random_state=SEED)
    )
    if len(capped) > TARGET:
        capped = capped.sample(TARGET, random_state=SEED)
    counts = df["signature"].value_counts()
    capped["signature_count"] = capped["signature"].map(counts).astype(int)
    return capped.reset_index(drop=True)


def describe(row):
    """One event as text, used both for embedding and as an exemplar the LLM reads."""
    who = f"{row.identity_type} {row.identity}".strip()
    agent = row.agent + (f" on {row.os}" if row.os else "")
    text = f"{row.service} {row.action} by {who} via {agent} in {row.region}"
    if row.error:
        text += f"; error {row.error}"
        if row.message:
            text += f": {row.message}"
    else:
        text += "; succeeded"
    if row.params:
        text += f"; parameters {row.params}"
    return text


def tokens(row):
    toks = [
        f"service={row.service}",
        f"action={row.action}",
        f"verb={re.match(r'[A-Z][a-z]+', row.action).group(0) if re.match(r'[A-Z][a-z]+', row.action) else row.action}",
        f"error={row.error or 'none'}",
        f"identity_type={row.identity_type}",
        f"identity={row.identity or 'none'}",
        f"agent={row.agent}",
        f"os={row.os or 'none'}",
        f"readonly={row.readonly}",
    ]
    toks += [f"param={kv.split('=')[0].strip()}" for kv in row.params.split(";") if "=" in kv]
    return toks


def embed_text(texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-mpnet-base-v2")
    return model.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True)


def embed_tokens(token_lists):
    """Sparse count matrix of event tokens, re-weighted by information weight (kept sparse for UMAP)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    from vectorizers.transformers import InformationWeightTransformer

    counts = CountVectorizer(analyzer=lambda toks: toks, min_df=2).fit_transform(token_lists)
    weighted = InformationWeightTransformer().fit_transform(counts)
    return normalize(weighted.tocsr().astype(np.float32)), "counts + information weight, sparse"


def evaluate(name, vectors, df):
    import umap
    import fast_hdbscan
    from sklearn.metrics import normalized_mutual_info_score

    coords = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.05, metric="cosine", random_state=SEED).fit_transform(vectors)
    labels = fast_hdbscan.HDBSCAN(min_cluster_size=40, min_samples=10).fit_predict(coords)
    clustered = labels >= 0
    action_error = (df["action"] + "|" + df["error"]).to_numpy()

    def purity(target):
        total = 0
        for c in np.unique(labels[clustered]):
            members = target[labels == c]
            total += pd.Series(members).value_counts().iloc[0]
        return total / max(clustered.sum(), 1)

    stats = {
        "embedding": name,
        "clusters": int(labels.max() + 1),
        "noise": round(float(1 - clustered.mean()), 3),
        "purity_action": round(purity(df["action"].to_numpy()), 3),
        "purity_action_error": round(purity(action_error), 3),
        "purity_service": round(purity(df["service"].to_numpy()), 3),
        "nmi_action_error": round(
            float(normalized_mutual_info_score(action_error[clustered], labels[clustered])), 3
        ),
    }
    return stats, coords.astype(np.float32), labels


def plot(results, df, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = df["service"].value_counts().index[:9]
    colour = df["service"].where(df["service"].isin(top), "other")
    palette = dict(zip(list(top) + ["other"], plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, len(results), figsize=(7 * len(results), 7))
    for ax, (stats, coords, labels) in zip(axes, results):
        ax.scatter(coords[:, 0], coords[:, 1], s=1, c=[palette[c] for c in colour], alpha=0.6)
        ax.set_title(f"{stats['embedding']}: {stats['clusters']} clusters, purity {stats['purity_action_error']}")
        ax.set_xticks([])
        ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in palette.items()]
    axes[-1].legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=80)


def main():
    start = time.time()
    events_path = CACHE / "events.parquet"
    if events_path.exists():
        df = pd.read_parquet(events_path)
    else:
        df = load_events()
        df.to_parquet(events_path)
    print(f"{len(df)} events loaded in {time.time() - start:.0f}s")
    sample_df = sample(df)
    sample_df["text"] = [describe(r) for r in sample_df.itertuples()]
    sample_df.to_parquet(CACHE / "sample.parquet")
    print(f"{len(sample_df)} sampled events, {sample_df['signature'].nunique()} signatures")

    text_vectors = embed_text(sample_df["text"].tolist())
    token_vectors, token_method = embed_tokens([tokens(r) for r in sample_df.itertuples()])
    combined = (sp.hstack([sp.csr_matrix(text_vectors), token_vectors]) / np.sqrt(2)).tocsr()
    np.save(CACHE / "text_vectors.npy", text_vectors)
    sp.save_npz(CACHE / "token_vectors.npz", token_vectors)

    results = [
        evaluate("text (all-mpnet-base-v2)", text_vectors, sample_df),
        evaluate(f"tokens ({token_method})", token_vectors, sample_df),
        evaluate("text + tokens", combined, sample_df),
    ]
    OUT.mkdir(exist_ok=True)
    (OUT / "cyber_bakeoff.json").write_text(json.dumps([r[0] for r in results], indent=1))
    np.savez_compressed(CACHE / "bakeoff_coords.npz", **{f"coords{i}": r[1] for i, r in enumerate(results)}, **{f"labels{i}": r[2] for i, r in enumerate(results)})
    plot(results, sample_df, OUT / "cyber_bakeoff.png")
    for stats, _, _ in results:
        print(stats)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
