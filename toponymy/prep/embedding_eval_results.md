# Embedding + clustering evaluation games: CloudTrail sentence map vs counts map (2026-11-19)

Two maps of the same 9,739 flaws.cloud sessions, both UMAP 0.6 (`compatibility_layout=False`, recursive init, Adam,
repulsion 16), clustered and named the same way (Toponymy, command-a, names from the session sentences):
- **sentence**: all-mpnet-base-v2 sentence embeddings of the session descriptions
- **counts**: information-weighted Hellinger counts of calls, errors, identities, tool and OS, initialised from the sentence map

Four runs of each (the first pair plus three unseeded repeats, `fit_cloudtrail_06.py --runs 3`). Judge: Jev 1.14.0.
Raw answers in `out/jev_session_topic.jsonl` and `out/naming_eval_cloudtrail06_*_jev-1.14.0.jsonl`.

## 1. Session -> topic (`jev_session_topic.py`)
The same 1,000 sessions (uniform, clustered or not) placed by per-topic yes/no over the top two layers. Mean (std) over 4 runs.

| | sentence | counts | counts wins |
|---|---|---|---|
| top layer: topics | 7.0 (0.8) | 6.8 (2.1) | |
| top layer: accuracy | 0.52 (0.08) | 0.63 (0.08) | 4/4 |
| top layer: bits / H(true) | 0.34 (0.04) | 0.42 (0.07) | 3/4, 1 tie |
| next layer: topics | 19.3 (0.5) | 18.5 (7.0) | |
| next layer: accuracy | 0.44 (0.02) | 0.56 (0.11) | 3/4 |
| next layer: bits / H(true) | 0.46 (0.02) | 0.54 (0.04) | 4/4 |
| clustered share (next layer) | 0.74 | 0.81 | |

Misplacements go mostly to a generic catch-all name ("AWS reconnaissance and enumeration") in both maps.

## 2. Coverage of unclustered sessions (same answers)
- Noise AUC (top yes, clustered vs unclustered): 0.66-0.83, both maps; Jev sees only a moderate difference.
- "Recoverable" (unclustered above the 10th percentile of correct placements) and "agrees with neighbours":
  std 0.15-0.25 across runs on ~200-300 unclustered sessions per sample. Too noisy as built.

## 3. Name -> documents (`naming_eval.py`, cloudtrail06_* datasets)
Four-way pick of the topic's group of 5 held-out sessions, all layers, 2 trials per topic and decoy kind.
Topic-weighted accuracy, mean (std) over runs; exemplar arm only for the three repeat runs.

| arm, decoys | sentence | counts |
|---|---|---|
| name, random | 0.84 (0.04) | 0.84 (0.04) |
| name, nearest non-siblings | 0.64 (0.04) | 0.71 (0.05) |
| name, nearest siblings | 0.67 (0.06) | 0.61 (0.08) |
| name+summary, random | 0.92 (0.02) | 0.90 (0.03) |
| name+summary, nearest non-siblings | 0.76 (0.03) | 0.81 (0.02) |
| name+summary, nearest siblings | 0.78 (0.07) | 0.76 (0.09) |
| exemplars (ceiling), all decoys | 0.93-0.98 | 0.93-0.99 |

At the finest layer the sibling gap widens: names 0.72 sentence vs 0.58 counts; name+summary 0.80 vs 0.69.

## 4. Stability across runs (no API; pairwise AMI between the 4 runs)
| layer | sentence | counts |
|---|---|---|
| finest | 0.95 | 0.91 |
| next | 0.91 | 0.83 |
| top | 0.84 | 0.77 |

## Reading
- Counts is better for placing a session in a coarse or middle-level topic, and clusters more of the data.
- Sentence gives finer distinctions between sibling topics that names can carry, and a more stable hierarchy.
- The games measure different things; no single winner yet.

## Keep / revise / drop
- **Keep**: session -> topic bits / H(true) (consistent across runs, rewards coverage and clear names together);
  between-run AMI (free, and it exposed the counts hierarchy's instability); name -> documents with
  nearest-sibling and nearest-non-sibling decoys (they separate the maps, in opposite directions).
- **Revise**: coverage of unclustered sessions; sample them on purpose (~500 per map) rather than uniformly.
- **Drop for choosing maps**: random decoys (both maps near the ceiling); the exemplar arm (0.93-0.99 for both:
  useful only to confirm the data separates).

# Follow-up (2026-11-20): fixing the counts map's fragmentation

The counts map looked fragmented: tight islands of exact behaviours, weak broad structure. Local checks
(`counts_variants.py`, `wasserstein_counts.py`; UMAP 0.6 with recursive init, no API):

| | sentence nn50 | Hellinger nn15 | Hellinger nn50 | coarse facts nn50 | Wasserstein nn50 |
|---|---|---|---|---|---|
| kept@15 (own space) | 0.55 | 0.55 | 0.53 | 0.53 | 0.58 |
| kept@100 | 0.58 | 0.42 | 0.47 | 0.48 | 0.54 |
| group distances (Spearman, 50 k-means centroids) | 0.58 | 0.30 | 0.29 | 0.24 | 0.65 |
| islands (10+ sessions, at 2% of width) | 74 | 98 | 52 | 57 | 50 |
| stage agreement of 15 map neighbours | 0.94 | 0.90 | 0.90 | | 0.90 |

- n_neighbors 50 reduces fragmentation; coarse facts (service, verb, service+verb, error family) add little,
  because information weighting down-weights common columns.
- Hellinger distances saturate: 31% of random session pairs share no facts (maximum distance), 49% are within 10% of it.
- Wasserstein (LOT over information-weighted fact counts, ground metric from a TokenCooccurrenceVectorizer fact
  embedding over each session's facts in log order, window 10, 64 dimensions) gives graded distances and keeps
  its own broad structure best. Its distances agree little with the sentence vectors' (Spearman 0.18 on random
  pairs, against 0.71 for Hellinger): it arranges sessions by what they did, not how they're described.

Session -> topic game, first run of each (Wasserstein named with command-a: 61/19/6 topics, no empty names):

| | sentence | counts (Hellinger) | Wasserstein |
|---|---|---|---|
| top layer: topics | 7 | 7 | 6 |
| top layer: accuracy | 0.52 | 0.62 | 0.79 (0.76-0.82) |
| top layer: bits / H(true) | 0.38 | 0.38 | 0.53 |
| top layer: Choice accuracy | 0.49 | 0.69 | 0.83 |
| next layer: accuracy | 0.43 | 0.52 | 0.47 |
| next layer: bits / H(true) | 0.43 | 0.50 | 0.55 |
| next layer: clustered share | 0.72 | 0.80 | 0.85 |

The catch-all topic absorbs far fewer misplaced sessions at the top layer (35, against 177 for counts).

## Wasserstein repeat runs (three more unseeded runs; `fit_cloudtrail_06.py --wasserstein-runs 3`)
Mean over 4 runs of each map; std in brackets.

| | sentence | counts | Wasserstein |
|---|---|---|---|
| top layer: topics | 7.0 | 6.8 | 7.5 (1.3) |
| top layer: accuracy | 0.52 | 0.63 | 0.72 (0.13) |
| top layer: bits / H(true) | 0.34 | 0.42 | 0.55 (0.12) |
| top layer: Choice accuracy | 0.46 | 0.66 | 0.76 |
| top layer: clustered share | 0.71 | 0.76 | 0.82 |
| next layer: accuracy | 0.44 | 0.56 | 0.44 |
| next layer: bits / H(true) | 0.46 | 0.54 | 0.53 |
| name -> docs, names, nearest siblings | 0.67 | 0.61 | 0.70 |
| name -> docs, name+summary, nearest siblings | 0.78 | 0.76 | 0.79 |
| name -> docs, name+summary, nearest non-siblings | 0.76 | 0.81 | 0.80 |
| between-run AMI, finest / next / top | 0.95 / 0.91 / 0.84 | 0.91 / 0.83 / 0.77 | 0.95 / 0.91 / 0.86 |

Wasserstein keeps the counts map's lead in placing sessions (larger at the top layer), loses its weakness on
sibling topics, and is the most stable. At the next layer counts and Wasserstein tie on bits; Wasserstein's
accuracy there is lower because it has more topics (21 on average) and clusters more of the data.

The deck (`toponymy_hour_720p.pptx`) uses a Wasserstein map initialised from the sentence map for the morphs
(`--wasserstein-morph`, 9 broad topics), with these means as its gold facts.

**Caveat (found 2026-11-20): the comparisons above were not like for like.** Sentence maps used min_dist 0.25;
the counts maps in the games used n_neighbors 15, repulsion 16 and the sentence map as init (107 islands, against
24 for the part 3 notebook's counts map); Wasserstein used n_neighbors 50. See the fair comparison below.

# Fair comparison (2026-11-20, `fair_umap.py`)

Identical UMAP for all three representations: 0.6 pipeline, n_neighbors 50, min_dist 0.1, recursive init, distinct
rows, repulsion 1 and 16, three unseeded runs each, named with command-a. Session -> topic game (Jev, the same 1,000
sessions) at matched layers: each fit's layer nearest 8 topics ("broad") and nearest 22 ("middle"). Mean (std).

| repulsion 1 | sentence | counts | Wasserstein |
|---|---|---|---|
| broad: topics | 9.0 | 6.0 | 8.0 |
| broad: accuracy | 0.60 (0.05) | 0.60 (0.05) | 0.59 (0.13) |
| broad: bits / H(true) | 0.46 (0.05) | 0.40 (0.09) | 0.50 (0.08) |
| broad: Choice accuracy | 0.55 (0.03) | 0.62 (0.12) | 0.72 (0.05) |
| broad: clustered share | 0.89 | 0.80 | 0.85 |
| middle: bits / H(true) | 0.58 | 0.56 | 0.56 |
| islands (10+ sessions) | 59 | 31 | 24 |
| between-run AMI (layer 2) | 0.79 | 0.88 | 0.95 |

| repulsion 16 | sentence | counts | Wasserstein |
|---|---|---|---|
| broad: topics | 8.3 | 7.0 | 9.0 |
| broad: accuracy | 0.59 (0.09) | 0.62 (0.10) | 0.63 (0.08) |
| broad: bits / H(true) | 0.47 (0.03) | 0.51 (0.07) | 0.49 (0.14) |
| broad: Choice accuracy | 0.56 (0.09) | 0.69 (0.04) | 0.70 (0.08) |
| broad: clustered share | 0.79 | 0.78 | 0.85 |
| middle: bits / H(true) | 0.59 | 0.56 | 0.57 |
| islands (10+ sessions) | 78 | 55 | 39 |
| between-run AMI (layer 2) | 0.94 | 0.88 | 0.91 |

Reading:
- With matched settings the large accuracy gaps disappear: all three place about 60% of sessions in the right
  broad topic. Earlier gaps came mostly from the differing settings (and run-to-run noise of up to 0.13).
- Consistent differences that survive: Wasserstein and counts beat the sentence map when Jev chooses one topic or
  "none" (Choice accuracy 0.70-0.72 / 0.62-0.69 vs 0.55-0.56); Wasserstein is the least fragmented and, at
  repulsion 1, the most stable; Wasserstein keeps distances between groups (0.65 vs 0.29 for counts, same settings).
- Counts does not fragment more than the sentence map under fair settings; the deck's "counts fragments" picture
  came from the repulsion-16, n_neighbors-15 counts map. Representation-level facts still hold: 31% of session
  pairs share no facts (maximum Hellinger distance).

Group distances kept (Spearman over 50 k-means centroids, mean of 3 runs): repulsion 1 - sentence 0.41, counts 0.32,
Wasserstein 0.61; repulsion 16 - 0.49, 0.31, 0.61.

The deck's comparison slides now use one map per representation at these settings (repulsion 1;
`fair_umap.py --slides`, counts and Wasserstein initialised from the sentence map) and the repulsion-1 means above.

## Stability recomputed (2026-12-17)
The between-run AMI above (0.79 / 0.88 / 0.95, repulsion 1) used layer index 2 (about 6-11 topics, not matched on
topic count) and dropped every session unclustered in either run. With unclustered sessions as isolated clusters
(singletons), mean pairwise AMI over the three runs, repulsion 1 (repulsion 16):

| layer | sentence | counts | Wasserstein |
|---|---|---|---|
| base (about 60 topics) | 0.91 (0.88) | 0.89 (0.83) | 0.87 (0.85) |
| nearest 22 topics | 0.86 (0.78) | 0.81 (0.75) | 0.90 (0.78) |
| nearest 8 topics | 0.63 (0.67) | 0.56 (0.54) | 0.65 (0.70) |

All three are about equally stable at the base layer; counts is consistently the least stable; Wasserstein is at most
slightly ahead at broader layers. The earlier "Wasserstein is far more stable" came from dropping noise. The deck now
reports islands (59 / 31 / 24) instead of stability.
