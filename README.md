# MinHash for Efficient Agent Trajectories (COMP 580, Assignment 2)

MinHash-based task-level and content-level reuse for the
[Spartacus](https://github.com/sahiljoshi515/Spartacus) agent, evaluated on the
[Assignment 2 datasets](https://github.com/sahiljoshi515/Assignment2_COMP_580).
The harness, datasets and verifiers are used unchanged; `hidden/` is never read.

## The three implementation files

| File | What it does |
|---|---|
| [`minhash.py`](minhash.py) | 3-word shingles, 128 seeded universal hash functions (seed 580), signatures, Jaccard estimate, banded LSH index |
| [`policy.py`](policy.py) | Task-level reuse: LSH lookup, then reuse only if similarity ≥ a per-dataset threshold calibrated from `history.jsonl`, an exact validation key matches, all candidates agree and the answer is valid. Answers are indexed only after `verify.py` passes. |
| [`content.py`](content.py) | Content-level reuse: wraps `read_file`, `grep` and `bash`; replaces exact repeats with a reference and near-duplicates with the exact changed lines, and returns the original output whenever the shortening is unsafe or saves too little |

## Supporting files

| File | Purpose |
|---|---|
| [`run.py`](run.py) | Runner: one dataset × one configuration (`baseline`, `task`, `content`, `both`), graded by the dataset's `verify.py`, one JSON line per task in `results/<dataset>/<config>/run<k>.jsonl` |
| [`run_experiments.sh`](run_experiments.sh) | All 8 datasets × 4 configurations, then the plots |
| [`analysis/offline.py`](analysis/offline.py) | Offline analysis without model calls (MinHash accuracy, threshold sweep, content dry run) → `analysis/offline.json` |
| [`analysis/plots.py`](analysis/plots.py) | Tables and figures from `results/` → `figures/`, `analysis/summary.json` |
| [`tests/`](tests) | Unit tests for the three files |

## Setup

The two course repositories are cloned next to this one's files:

```sh
git clone https://github.com/Easy-Bob/comp580-minhash-agent && cd comp580-minhash-agent
git clone https://github.com/sahiljoshi515/Spartacus
git clone https://github.com/sahiljoshi515/Assignment2_COMP_580
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -e ./Spartacus numpy matplotlib
```

## Reproducing the experiments

```sh
.venv/bin/python -m unittest discover -s tests            # unit tests
.venv/bin/python analysis/offline.py                     # offline analysis, no model calls
export GEMINI_API_KEY=...                                # Gemini API key
./run_experiments.sh 0                                   # 8 datasets x 4 configs live, then analysis/plots.py
.venv/bin/python run.py --dataset tickets --config both  # a single dataset/config
```

Datasets evaluated: `tickets`, `docs`, `citations`, `hosts`, `configs`, `code`, `revisions`, `logs`
(model `gemini-3.5-flash-lite`, harness defaults). Runs resume where they stopped (`--resume`).
For a free-tier key: `KEYFILE=<file with the key> RUNARGS="--tier free --min-interval 22 --wait-quota" ./run_experiments.sh 0`.

Seeds: MinHash uses seed 580 and tasks run in `seq` order; the harness samples at temperature 0.4
without a seed, so live reruns vary slightly.
