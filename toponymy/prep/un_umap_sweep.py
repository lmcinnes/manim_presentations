"""UMAP 0.6 parameter sweep on the UN General Debate chunks, against the dataset's precomputed 2-D map.

Each setting is scored like umap06_test.py: neighbour preservation (share of each chunk's 15 nearest
neighbours in the 768-d embeddings that stay neighbours in the 2-D map) and dispersion (extent ratio and
share of far-flung chunks). Maps are saved so the chosen one can be named without recomputing.

Run from prep/:  .venv/bin/python un_umap_sweep.py
Writes out/un_umap_sweep.json and cache/un/umap_<n>_<min_dist>.npy.
"""

import json
import time

import numpy as np
import pandas as pd
import umap

from umap06_test import dispersion, neighbours, preservation
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARQUET = HERE / "cache" / "un" / "ungdc-all-chunked.parquet"
CACHE = HERE / "cache" / "un"
OUT = HERE / "out" / "un_umap_sweep.json"

N_NEIGHBORS = [15, 50, 100]
MIN_DIST = [0.0, 0.25]


def score(name, high, coords):
    ratio, far = dispersion(coords)
    return {"setting": name, "preservation": round(preservation(high, coords), 4),
            "extent_ratio": round(float(ratio), 2), "far_share": round(far, 4)}


def main():
    df = pd.read_parquet(PARQUET, columns=["embedding", "reduced"])
    vectors = np.stack(df["embedding"].values).astype(np.float32)
    precomputed = np.stack(df["reduced"].values).astype(np.float32)
    high = neighbours(vectors)  # embeddings are unit length, so Euclidean order matches cosine

    rows = [score("precomputed (dataset)", high, precomputed)]
    print(rows[-1], flush=True)
    for n in N_NEIGHBORS:
        for md in MIN_DIST:
            started = time.time()
            coords = umap.UMAP(n_neighbors=n, min_dist=md, metric="cosine", compatibility_layout=False).fit_transform(vectors)
            np.save(CACHE / f"umap_{n}_{md}.npy", coords.astype(np.float32))
            rows.append(score(f"n_neighbors={n} min_dist={md}", high, coords))
            print(rows[-1], f"({time.time() - started:.0f}s)", flush=True)
    OUT.write_text(json.dumps(rows, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
