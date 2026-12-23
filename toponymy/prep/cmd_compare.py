"""Honeypot command lines: compare representations for mapping and clustering sessions.

Representations of the same 40,000 sessions (from cmd_prep.py):
  sp_iw       SentencePiece pieces, counted, information-weighted; UMAP straight on the sparse matrix
              (pynndescent 0.7 handles sparse cosine quickly, so no TruncatedSVD step)
  sp_iw_svd   the same with TruncatedSVD(256) first, the older recipe, for timing and quality
  sp_tuned    SentencePiece piece 1-3-grams, information-weighted, Hellinger-style scaling (cmd_sp_variants.py)
  mpnet       all-mpnet-base-v2 sentence embedding of the command text
  shellbert   SecureShellBert (LogPrecis's Unix-shell-adapted RoBERTa), mean-pooled

Quality is judged against two references that no representation saw:
  template     the session with random names, addresses and numbers blanked (one bot script = one template)
  fingerprint  LogPrecis's sequence of MITRE tactics for the session
measured on the high-dimensional representation (nearest neighbours), on the 2D map, and on the
clusters ToponymyClusterer finds in the map.

Run from prep/:  .venv/bin/python cmd_compare.py
Writes cache/cyberlab/{sp.model, rep_*.npy|npz, coords_*.npy} and out/cmd_compare.{json,png}.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "cyberlab"
OUT = HERE / "out"
SEED = 0
VOCAB = 8000
K = 10
MAX_CHARS = 2000


# ---------------------------------------------------------------------------
# Representations
# ---------------------------------------------------------------------------
def sentencepiece_model(all_sessions):
    import sentencepiece as spm

    path = CACHE / "sp.model"
    if not path.exists():
        rng = np.random.default_rng(SEED)
        lines = rng.choice(all_sessions, min(100000, len(all_sessions)), replace=False)
        corpus = CACHE / "sp_train.txt"
        corpus.write_text("\n".join(s[:4000].replace("\n", " ") for s in lines))
        spm.SentencePieceTrainer.train(
            input=str(corpus), model_prefix=str(CACHE / "sp"), vocab_size=VOCAB, model_type="unigram",
            character_coverage=1.0, max_sentence_length=20000, num_threads=32, minloglevel=2,
        )
    return spm.SentencePieceProcessor(model_file=str(path))


def sp_iw(texts, all_sessions):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    from vectorizers.transformers import InformationWeightTransformer

    sp_model = sentencepiece_model(all_sessions)
    counts = CountVectorizer(analyzer=lambda s: sp_model.encode(s, out_type=str)).fit_transform(texts)
    weighted = InformationWeightTransformer().fit_transform(counts)
    return normalize(sp.csr_matrix(weighted, dtype=np.float32)), sp_model


def sp_tuned(texts, all_sessions):
    """Piece 1-3-grams, information weight, then sqrt of the L1-normalised row (cosine on it is Hellinger)."""
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.preprocessing import normalize
    from vectorizers.transformers import InformationWeightTransformer

    sp_model = sentencepiece_model(all_sessions)

    def ngrams(text):
        p = sp_model.encode(text, out_type=str)
        return p + [" ".join(p[i : i + k]) for k in (2, 3) for i in range(len(p) - k + 1)]

    counts = CountVectorizer(analyzer=ngrams, min_df=5).fit_transform(texts)
    weighted = sp.csr_matrix(InformationWeightTransformer().fit_transform(counts), dtype=np.float32)
    return sp.csr_matrix(np.sqrt(normalize(weighted, norm="l1")))


def mpnet(texts):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-mpnet-base-v2")
    return model.encode([t[:MAX_CHARS] for t in texts], batch_size=64, normalize_embeddings=True, show_progress_bar=True)


def shellbert(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("SmartDataPolito/SecureShellBert")
    model = AutoModel.from_pretrained("SmartDataPolito/SecureShellBert").eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(texts), 64):
            batch = tok([t[:MAX_CHARS] for t in texts[i : i + 64]], padding=True, truncation=True, max_length=384, return_tensors="pt")
            hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            out.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
            if i % 6400 == 0:
                print(f"  shellbert {i:,}/{len(texts):,}", flush=True)
    return np.vstack(out)


def cached(name, build):
    dense, sparse = CACHE / f"rep_{name}.npy", CACHE / f"rep_{name}.npz"
    if dense.exists():
        return np.load(dense), 0.0
    if sparse.exists():
        return sp.load_npz(sparse), 0.0
    started = time.time()
    rep = build()
    seconds = time.time() - started
    if sp.issparse(rep):
        sp.save_npz(sparse, rep)
    else:
        np.save(dense, rep)
    return rep, seconds


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def neighbours(rep, k=K):
    from pynndescent import NNDescent

    index = NNDescent(rep, metric="cosine" if rep.shape[1] > 2 else "euclidean", n_neighbors=k + 1, random_state=SEED, n_jobs=-1)
    ids, _ = index.neighbor_graph
    return ids[:, 1:]


def neighbour_scores(ids, sample):
    template = sample["template_id"].to_numpy()
    finger = sample["fingerprint"].to_numpy()
    tactics = sample["tactics"].to_numpy()
    mates = pd.Series(template).map(pd.Series(template).value_counts()).to_numpy() - 1
    has = mates > 0
    same_t = template[ids] == template[:, None]
    recall = same_t[has].sum(1) / np.minimum(mates[has], ids.shape[1])

    def agreement(labels):
        hit = (labels[ids] == labels[:, None]).mean()
        p = pd.Series(labels).value_counts(normalize=True).to_numpy()
        return float(hit), float((p**2).sum())

    f_hit, f_chance = agreement(finger)
    t_hit, t_chance = agreement(tactics)
    return {
        "template_recall@10": round(float(recall.mean()), 3),
        "fingerprint_agreement@10": round(f_hit, 3),
        "fingerprint_chance": round(f_chance, 3),
        "tactic_set_agreement@10": round(t_hit, 3),
        "tactic_set_chance": round(t_chance, 3),
    }


def cluster_scores(labels, sample):
    from sklearn.metrics import adjusted_mutual_info_score, homogeneity_completeness_v_measure

    clustered = labels >= 0
    template = sample["template_id"].to_numpy()
    repeated = pd.Series(template).map(pd.Series(template).value_counts()).to_numpy() > 1
    keep = clustered & repeated
    h_t, c_t, v_t = homogeneity_completeness_v_measure(template[keep], labels[keep])
    finger = sample["fingerprint"].to_numpy()
    h_f, c_f, _ = homogeneity_completeness_v_measure(finger[clustered], labels[clustered])
    # share of repeated templates that land wholly in one cluster
    whole = pd.DataFrame({"t": template[repeated], "c": labels[repeated]}).groupby("t")["c"].nunique().eq(1).mean()
    return {
        "clusters": int(labels.max() + 1),
        "noise": round(float(1 - clustered.mean()), 3),
        "template_homogeneity": round(h_t, 3),
        "template_completeness": round(c_t, 3),
        "templates_kept_whole": round(float(whole), 3),
        "fingerprint_homogeneity": round(h_f, 3),
        "fingerprint_completeness": round(c_f, 3),
        "fingerprint_ami": round(float(adjusted_mutual_info_score(finger[clustered], labels[clustered])), 3),
    }


def main():
    import umap
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    from toponymy import ToponymyClusterer

    OUT.mkdir(exist_ok=True)
    sample = pd.read_parquet(CACHE / "sample.parquet")
    texts = sample["session"].tolist()
    all_sessions = pd.read_csv(CACHE / "cyberlab_data.csv")["session"].astype(str).drop_duplicates().to_numpy()

    reps, build_seconds = {}, {}
    reps["sp_iw"], build_seconds["sp_iw"] = cached("sp_iw", lambda: sp_iw(texts, all_sessions)[0])
    print(f"sp_iw {reps['sp_iw'].shape}, nnz/row {reps['sp_iw'].nnz / reps['sp_iw'].shape[0]:.0f}", flush=True)
    reps["sp_iw_svd"], build_seconds["sp_iw_svd"] = cached(
        "sp_iw_svd", lambda: normalize(TruncatedSVD(256, random_state=SEED).fit_transform(reps["sp_iw"])).astype(np.float32)
    )
    reps["sp_tuned"], build_seconds["sp_tuned"] = cached("sp_tuned", lambda: sp_tuned(texts, all_sessions))
    reps["mpnet"], build_seconds["mpnet"] = cached("mpnet", lambda: mpnet(texts))
    print("mpnet done", flush=True)
    reps["shellbert"], build_seconds["shellbert"] = cached("shellbert", lambda: shellbert(texts))
    print("shellbert done", flush=True)

    results = {}
    for name, rep in reps.items():
        row = {"dimensions": int(rep.shape[1]), "sparse": bool(sp.issparse(rep)), "build_seconds": round(build_seconds[name], 1)}
        started = time.time()
        row["high_dim"] = neighbour_scores(neighbours(rep), sample)
        row["knn_seconds"] = round(time.time() - started, 1)
        coords_path = CACHE / f"coords_{name}.npy"
        started = time.time()
        if coords_path.exists():
            coords = np.load(coords_path)
        else:
            coords = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", init="pca" if not sp.issparse(rep) else "spectral").fit_transform(rep)
            np.save(coords_path, coords)
        row["umap_seconds"] = round(time.time() - started, 1)
        row["map"] = neighbour_scores(neighbours(coords), sample)
        clusterer = ToponymyClusterer(min_clusters=4, base_n_clusters=200, verbose=False)
        clusterer.fit(coords, coords)
        layers = [layer.cluster_labels for layer in clusterer.cluster_layers_]
        sizes = [int(l.max() + 1) for l in layers]
        mid = int(np.argmin([abs(s - 30) for s in sizes]))
        row["layer_sizes"] = sizes
        row["clusters_fine"] = cluster_scores(layers[0], sample)
        row["clusters_coarse"] = cluster_scores(layers[mid], sample)
        np.save(CACHE / f"labels_{name}.npy", np.stack(layers[: mid + 1]))
        results[name] = row
        print(name, json.dumps(row), flush=True)
    (OUT / "cmd_compare.json").write_text(json.dumps(results, indent=1))
    plot(sample)


def plot(sample):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = ["sp_iw", "sp_iw_svd", "sp_tuned", "mpnet", "shellbert"]
    tactic = sample["tactics"]
    top = tactic.value_counts().index[:7]
    colour = tactic.where(tactic.isin(top), "other")
    palette = dict(zip(list(top) + ["other"], plt.cm.tab10.colors))
    fig, axes = plt.subplots(1, 5, figsize=(35, 7))
    for ax, name in zip(axes, names):
        xy = np.load(CACHE / f"coords_{name}.npy")
        ax.scatter(xy[:, 0], xy[:, 1], s=0.5, c=[palette[c] for c in colour], alpha=0.6)
        ax.set_title(name)
        ax.set_xticks([])
        ax.set_yticks([])
    axes[-1].legend(handles=[plt.Line2D([], [], marker="o", ls="", color=v, label=k) for k, v in palette.items()], loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "cmd_compare.png", dpi=70)


if __name__ == "__main__":
    main()
