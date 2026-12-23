"""SentencePiece variants for the honeypot sessions: is the weak sp_iw result the recipe or the settings?

Only the nearest-neighbour scores on the high-dimensional representation (cmd_compare.neighbour_scores).
Run from prep/ after cmd_compare.py:  .venv/bin/python cmd_sp_variants.py
Writes out/cmd_sp_variants.json.
"""

import json
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize
from vectorizers.transformers import InformationWeightTransformer

from cmd_compare import CACHE, OUT, neighbour_scores, neighbours, sentencepiece_model


def main():
    sample = pd.read_parquet(CACHE / "sample.parquet")
    sp_model = sentencepiece_model(None)
    pieces = [sp_model.encode(s, out_type=str) for s in sample["session"]]
    unigrams = CountVectorizer(analyzer=lambda p: p).fit_transform(pieces)
    bigrams = CountVectorizer(analyzer=lambda p: p + [a + " " + b for a, b in zip(p, p[1:])], min_df=3).fit_transform(pieces)
    mindf = CountVectorizer(analyzer=lambda p: p, min_df=5).fit_transform(pieces)
    binary = (unigrams > 0).astype(np.float32)

    def iw(counts, **kw):
        return sp.csr_matrix(InformationWeightTransformer(**kw).fit_transform(counts), dtype=np.float32)

    variants = {
        "iw (as in cmd_compare)": normalize(iw(unigrams)),
        "iw, hellinger-style (sqrt of L1)": sp.csr_matrix(np.sqrt(normalize(iw(unigrams), norm="l1"))),
        "iw, min_df=5": normalize(iw(mindf)),
        "iw, weight_power=1": normalize(iw(unigrams, weight_power=1.0)),
        "iw on binary presence": normalize(iw(binary)),
        "iw, piece bigrams (min_df=3)": normalize(iw(bigrams)),
        "tf-idf (sublinear)": normalize(TfidfTransformer(sublinear_tf=True).fit_transform(unigrams)),
        "raw counts": normalize(unigrams.astype(np.float32)),
    }
    results = {}
    for name, rep in variants.items():
        started = time.time()
        scores = neighbour_scores(neighbours(rep), sample)
        results[name] = scores | {"features": int(rep.shape[1]), "seconds": round(time.time() - started, 1)}
        print(f"{name:36} {json.dumps(results[name])}", flush=True)
    (OUT / "cmd_sp_variants.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
