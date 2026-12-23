"""Planted corpus: a skewed 20 Newsgroups subsample with synthetic years and regions, fitted with Toponymy.

Real posts keep the text realistic; the statistics are set here, so share, trend and region questions have exact
answers that a model's prior knowledge of 20 Newsgroups cannot supply. Planted effects:
  sci.crypt rises steadily 2000-2023, concentrated in region D
  PC hardware and Windows decline steadily
  talk.politics.mideast spikes around 2011
  sci.med does not exist before 2012
  misc.forsale is mostly region A, the sport groups region C, talk.politics.guns region B
Group sizes are skewed, so the shares differ from the balanced original.

Run from prep/ (COHERE_API_KEY is read by the namer, never printed):  .venv/bin/python planted_20ng.py
Writes data/planted_topics.json and data/planted_toponymy.npz; the deck's 20ng_* files are not touched.
"""

import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import fit_20ng as base

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "common_resources" / "data"
YEARS = np.arange(2000, 2024)
REGIONS = np.array(["A", "B", "C", "D"])
COUNTS = {
    "comp.graphics": 150, "comp.os.ms-windows.misc": 250, "comp.sys.ibm.pc.hardware": 250, "comp.sys.mac.hardware": 120, "comp.windows.x": 130,
    "rec.autos": 700, "rec.motorcycles": 500, "rec.sport.baseball": 300, "rec.sport.hockey": 200,
    "sci.crypt": 900, "sci.electronics": 250, "sci.med": 700, "sci.space": 400,
    "talk.politics.guns": 800, "talk.politics.mideast": 900, "talk.politics.misc": 400,
    "alt.atheism": 350, "soc.religion.christian": 500, "talk.religion.misc": 250,
    "misc.forsale": 600,
}


def year_weights(group):
    w = np.ones(len(YEARS))
    if group == "sci.crypt":
        w = np.linspace(1, 8, len(YEARS))
    elif group in ("comp.sys.ibm.pc.hardware", "comp.os.ms-windows.misc"):
        w = np.linspace(8, 1, len(YEARS))
    elif group == "talk.politics.mideast":
        w = 1 + 10 * np.exp(-(((YEARS - 2011) / 1.5) ** 2))
    elif group == "sci.med":
        w = (YEARS >= 2012).astype(float)
    return w / w.sum()


def region_weights(group):
    heavy = {"misc.forsale": 0, "rec.sport.baseball": 2, "rec.sport.hockey": 2, "talk.politics.guns": 1, "sci.crypt": 3}
    if group not in heavy:
        return np.full(4, 0.25)
    w = np.full(4, 0.1)
    w[heavy[group]] = 0.7
    return w


def build(seed=7):
    frame = pd.read_parquet(base.PARQUET)
    rng = np.random.default_rng(seed)
    picks = []
    for group, n in COUNTS.items():
        pool = np.flatnonzero(frame["newsgroup"].to_numpy() == group)
        chosen = rng.choice(pool, n, replace=False)
        years = rng.choice(YEARS, n, p=year_weights(group))
        regions = rng.choice(REGIONS, n, p=region_weights(group))
        picks.append(pd.DataFrame({"source_index": chosen, "year": years, "region": regions}))
    meta = pd.concat(picks, ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    subset = frame.iloc[meta["source_index"]].reset_index(drop=True)
    return meta, subset


if __name__ == "__main__":
    started = time.time()
    meta, df = build()
    text = df["post"].str.strip().tolist()
    embeddings = np.stack(df["embedding"].values)
    coords = np.stack(df["map"].values).astype(np.float32)
    print(f"{len(df)} posts; fitting", flush=True)
    model = base.fit(text, embeddings, coords, 100)
    tmp = HERE / "out" / "planted_tmp"
    summary = base.export(model, df, tmp)
    arrays = dict(np.load(tmp / "20ng_toponymy.npz"))
    arrays.update(source_index=meta["source_index"].to_numpy(), year=meta["year"].to_numpy(), region=meta["region"].to_numpy().astype(str))
    np.savez_compressed(DATA / "planted_toponymy.npz", **arrays)
    topics = json.loads((tmp / "20ng_topics.json").read_text())
    topics["meta"]["corpus"] = "planted: skewed 20 Newsgroups subsample with synthetic years 2000-2023 and regions A-D"
    (DATA / "planted_topics.json").write_text(json.dumps(topics, indent=1))
    shutil.rmtree(tmp)
    print(json.dumps(summary), f"| {time.time() - started:.0f}s")
