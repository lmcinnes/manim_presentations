# Rebuilding the decks' data

Everything in `../common_resources/data/` can be rebuilt from public data with the scripts here. The committed data
files are all the talks need to render, so this is only for changing or checking the numbers. Below, `data/` means
`common_resources/data/`.

## Environment

```bash
cd toponymy/prep
uv venv --python 3.12 && uv pip install -r requirements.txt    # pinned; Toponymy at a fixed commit
```

Run every script from `prep/`. Downloads and intermediate files go in `prep/cache/` and `prep/out/` (not committed).

## Setting up to re-run the experiments

Models are reached only through API keys and, for the gateway, a base URL, all read from environment variables.
None are in the code, and none should be put in scripts or notebooks. Put them in a dotenv file outside the
repository, for example `~/.config/timc/env` (the default; point `TIMC_ENV_FILE` elsewhere to change it):

```bash
# ~/.config/timc/env  (chmod 600; never commit it)
COHERE_API_KEY=...
OPENAI_API_KEY=...
TYPESAFE_API_KEY=...
TIMC_GATEWAY_URL=https://<your-gateway-host>/inference
APIM_TIMC_KEY=...
```

`gateway.py` loads that file for the gateway steps; for the others, export the keys in your shell or run with
`set -a; source ~/.config/timc/env; set +a` first. You only need the keys for the steps you re-run:

| Key | Used for |
|---|---|
| `COHERE_API_KEY` | naming with Cohere command-a (20 Newsgroups, CloudTrail and honeypot fits); the default judge |
| `OPENAI_API_KEY` | the GPT-5.5 judge in `naming_eval.py` |
| `TYPESAFE_API_KEY` | TypeSafe's Jev as a judge (`typesafe-sdk`, a public package on PyPI; the key comes from TypeSafe) |
| `TIMC_GATEWAY_URL`, `APIM_TIMC_KEY` | an OpenAI- and Anthropic-compatible gateway (Azure API Management style, key in an `api-key` header) for the UN fits, the UN games and the agent experiments |

The gateway is just one way to reach Claude and GPT models. To use the providers directly instead, change
`completion_kwargs` in `agent_exp.py` and `timc_namer` in `fit_cyber.py`, which are the only two places that build
gateway requests. Scripts never print keys.

## Raw data

| Collection | Source |
|---|---|
| 20 Newsgroups | the Hugging Face parquet of the training split, in `cache/data/` (`fit_20ng.py`) |
| CloudTrail | Summit Route, *Public dataset of CloudTrail logs from flaws.cloud* (anonymized, 1.94M events, 2017-2020); downloaded by `cloudtrail_fit.py` into `cache/flaws_logs/` and by `cyber_prep.py` into `cache/flaws/` |
| SSH honeypots | CyberLab honeynet (Sedlar et al., Zenodo 10.5281/zenodo.3687527, CC BY 4.0) as packaged by [LogPrécis](https://github.com/SmartData-Polito/logprecis); downloaded by `honeypot_fit.py` into `cache/cyberlab/` |
| UN General Debate | [kalebr/un-general-debate-corpus-chunked](https://huggingface.co/datasets/kalebr/un-general-debate-corpus-chunked) (CC0), in `cache/un/ungdc-all-chunked.parquet` |

## The two fits everything else starts from

`cloudtrail_fit.py` and `honeypot_fit.py` download the raw data, build the session tables, map them and name them
with Toponymy. They write to `out/fits/` (see `paths.py`), and most CloudTrail and honeypot scripts read from there.
They began as the shareable notebooks for this methodology; the notebooks themselves aren't in the repository.

## Which script makes which file

| `data/` file | Made by (run in this order) |
|---|---|
| `20ng_topics.json`, `20ng_toponymy.npz` | `fit_20ng.py` |
| `20ng_queries.json`, `20ng_query_neighbours.npz` | `queries.py` (after `fit_20ng.py`) |
| `cyber_topics.json`, `cyber_toponymy.npz` | `cyber_prep.py`, `cyber_sessions.py`, `fit_cyber.py` |
| `cyber_examples.json` | `cyber_examples.py` |
| `cyber_stage.npz`, `honeypot_tactic_path.npz` | `cloudtrail_fit.py` and `honeypot_fit.py`, then `deck_overlays.py` (stages and tactic paths; uses `datamaps.py`) |
| `honeypot_toponymy.npz`, `honeypot_metrics.json` | `honeypot_fit.py`, then `fit_honeypot.py`; metrics also from `honeypot_blanking_check.py` |
| `honeypot_topics.json` | `honeypot_detail_names.py` (the distinguishing-detail names) |
| `cloudtrail_umap06.npz`, `cloudtrail_morph.npz` | `cloudtrail_fit.py`, then `wasserstein_counts.py`, `fair_umap.py --slides`, `morph_export.py` (`fit_cloudtrail_06.py` for the UMAP 0.6 maps) |
| `naming_eval.json` | the two fits, then `naming_eval.py` (each judge), `naming_eval_judges.py`, `naming_eval_export.py` |
| `ignite_results.json` | the UN and agent steps below, then `ignite_results_export.py` |
| `naming_cost.json`, `whole_cluster_test.json` | the UN steps below, then `whole_cluster_export.py` |

UN and agent steps (all through the gateway):

1. `un_umap_sweep.py`: UMAP 0.6 maps of the UN passages (chooses n_neighbors 15, min_dist 0).
2. `fit_un.py --method facility_location --n-exemplars 16 --out out/un_exemplars/fl16`: the Sonnet-named hierarchy
   every UN game uses; `--namer timc/claude-haiku-5-5 --out out/un_namers/haiku16` for the Haiku-named one.
3. `un_games.py` (passage games: `--model claude-haiku-5-5`, and `--model claude-sonnet-5 --tag sonnetjudge`).
4. `un_whole_cluster.py --model claude-sonnet-5` and `--model claude-haiku-5-5` (add `--retry` after rate limits),
   then `un_games.py --fit ../un_whole/<model> --tag whole ...` and `un_metadata_game.py --fit ...` for each arm.
5. `planted_20ng.py`, then `agent_exp.py --collection planted2 --prefix planted --model <model> --tag v2` for
   Haiku, Sonnet and Luna, plus `--shuffle-names` (Haiku).

`embedding_eval_results.md` records the CloudTrail representation comparison (sentence, counts, Wasserstein),
including the recomputed between-run stability.
