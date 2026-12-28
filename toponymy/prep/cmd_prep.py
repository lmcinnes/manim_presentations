"""Honeypot command lines: build the session sample and its reference labels.

Data: CyberLab honeynet dataset (Sedlar et al., Zenodo 10.5281/zenodo.3687527, CC BY 4.0), Cowrie SSH
honeypots on ~50 nodes, May 2019 - Feb 2020, as packaged by the LogPrecis project (Boffa et al.):
233,038 distinct sessions, each the attacker's commands joined by " ; ". LogPrecis's per-word MITRE
tactic predictions give each session a tactic "fingerprint".

Run from prep/:  .venv/bin/python cmd_prep.py     (expects cache/cyberlab/, see download notes below)
Writes cache/cyberlab/sample.parquet.

Download (into cache/cyberlab/): the 1.Dataset/Inference/Chunks/cyberlab_chunk_* files, concatenated to
cyberlab_data.csv, and 1.Dataset/Inference_with_predictions/logprecis_predictions.parquet, both from
https://github.com/SmartData-Polito/logprecis
"""

import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "cyberlab"
CAP_PER_TEMPLATE = 10
SAMPLE = 40000
SEED = 0

IP = re.compile(r"\b\d{1,3}(\.\d{1,3}){3}(:\d+)?\b")
RANDOM = re.compile(r"\b(?=[A-Za-z0-9]*\d)(?=[A-Za-z0-9]*[A-Za-z])[A-Za-z0-9]{5,}\b|\b[A-Z]{5}\b|\b[a-f0-9]{8,}\b")
NUMBER = re.compile(r"\b\d+\b")


def template(session):
    """The session with random names, addresses and numbers blanked: one bot script, one template."""
    s = IP.sub("<IP>", session)
    s = RANDOM.sub("<R>", s)
    s = NUMBER.sub("<N>", s)
    return " ".join(s.split())


def main():
    data = pd.read_csv(CACHE / "cyberlab_data.csv")
    data = data.drop_duplicates("session").reset_index(drop=True)
    data["session"] = data["session"].astype(str)
    predictions = pd.read_parquet(CACHE / "logprecis_predictions.parquet")
    words = predictions["sequence_words"].map(" ".join)
    runs = predictions["sequence_predictions"].map(lambda t: [k for k, _ in itertools.groupby(t)])
    by_text = dict(zip(words, runs))
    tactics = data["session"].map(lambda s: by_text.get(" ".join(s.split())))
    data = data[tactics.notna()].reset_index(drop=True)
    tactics = tactics[tactics.notna()].reset_index(drop=True)
    data["fingerprint"] = tactics.map(">".join)
    data["tactics"] = tactics.map(lambda t: "+".join(sorted(set(t))))
    data["template"] = data["session"].map(template)
    data["n_commands"] = data["session"].str.count(" ; ") + 1

    rng = np.random.default_rng(SEED)
    data["order"] = rng.permutation(len(data))
    capped = data.sort_values("order").groupby("template", sort=False).head(CAP_PER_TEMPLATE)
    sample = capped.sample(min(SAMPLE, len(capped)), random_state=SEED).drop(columns="order").reset_index(drop=True)
    sample["template_id"] = sample["template"].astype("category").cat.codes
    sample.to_parquet(CACHE / "sample.parquet")
    print(f"{len(data):,} labelled sessions, {data['template'].nunique():,} templates; sample {len(sample):,} sessions, "
          f"{sample['template'].nunique():,} templates, {sample['fingerprint'].nunique()} fingerprints")
    print(sample["tactics"].value_counts().head(8).to_string())
    print("templates with 2+ sessions in sample:", int((sample["template"].value_counts() > 1).sum()))


if __name__ == "__main__":
    main()
