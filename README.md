# CoMemTree
![CoMemTree Overview](pipeline.png)

Collaborative behaviour memory for LLM-based sequential recommendation.

1. **Behaviour memory.** A user's recent items are cut into 3-item windows. One LLM call per window
   (Gemma-3-4B-it) describes **WHAT** the user prefers in the window and **HOW** the window relates to the
   user's earlier items.
2. **Behaviour Tree.** Windows are grouped into behaviour states. A reverse suffix tree over the state sequences
   of many users learns which state tends to come next.
3. **Ranking.** An LLM ranker (Qwen2.5-7B-Instruct) ranks 20 frozen candidates with one call per user, with the
   user's history, the WHAT of the latest window and the HOW of the state the Tree predicts in the prompt.

The same method and hyper-parameters are used for Books, CDs and Video_Games; only the wording of the HOW prompt
follows the domain (books / music / games).

## Installation

```bash
pip install -e .            # or: export PYTHONPATH=$PWD/src
pip install -e .[gpu]       # torch, transformers, unsloth
```

Run every command from the repository root. Extraction, the Tree embeddings and ranking need one GPU (24 GB is
enough).

## Data

Each dataset lives in `data/<dataset>/` (`Books`, `CDs`, `Video_Games`). Three input files are needed:

| File | Content |
|---|---|
| `items.json` | `{item_id: {...}}`. Required: a non-empty `title`. Used when present: `main_cat` or `category` / `categories` (string, list or list of lists), `description` (string or list), `brand` / `artist` / `author`. |
| `user_sequences.json` | `{user_id: {"train": [item_id, ...], "test": [item_id]}}`. `train` is in time order (oldest first); `test` is the one held-out next item. |
| `user_negatives.json` | `{user_id: {"test_neg": [item_id, ...]}}`: items the user did not interact with, used to build the candidate lists. |

```json
items.json            {"B00004": {"title": "Halo 3 - Xbox 360", "main_cat": "Video Games",
                                  "categories": [["Video Games", "Xbox 360", "Games"]]}}
user_sequences.json   {"A1B2C3": {"train": ["B00001", "B00002", "B00003"], "test": ["B00004"]}}
user_negatives.json   {"A1B2C3": {"test_neg": ["B00107", "B00233", "..."]}}
```

Step 1 below writes the frozen protocol to `data/<dataset>/protocol/`: `eval_users_1000.json` (the 1000
evaluation users), `train_users_1000.json` (the same ids: only `train` events are ever observed),
`user_candidates_testpool1000_seed42.json` (`{user_id: {"target": [test_item], "candidates": [20 item ids]}}`:
the test item and 19 negatives, in a fixed order) and `frozen_protocol_summary.json`.

Behaviour memories go to `precomputed/<dataset>_how/`, the Tree to `trees/<dataset>_tree/`, ranking runs to
`results/comemtree/`. Paths are set in `configs/datasets/<dataset>.yaml`; the Tree hyper-parameters in
`configs/tree.yaml`. Only the item title and category are used (the information the baselines get).

## Quick start (local machine)

```bash
export PYTHONPATH="$(pwd)/src"
DS=Books                                                  # Books | CDs | Video_Games

bash scripts/01_prepare_protocol.sh $DS                   # 1. frozen users and candidates (CPU)
bash scripts/02_comemtree.sh $DS plan                     #    how many windows will be extracted (no GPU)
CUDA_VISIBLE_DEVICES=0 bash scripts/02_comemtree.sh $DS precompute   # 2. behaviour memories (GPU, 1-2 h)
CUDA_VISIBLE_DEVICES=0 bash scripts/02_comemtree.sh $DS tree         # 3. behaviour Tree (GPU embeddings, minutes)
bash scripts/02_comemtree.sh $DS prompts                  #    check the prompts of 10 users (no LLM)
CUDA_VISIBLE_DEVICES=0 bash scripts/02_comemtree.sh $DS main         # 4. ranking, native and tree (GPU, ~20 min per mode)
```

Results are in `results/comemtree/<run>/summary.json`. If the behaviour memories are provided
(`train_shared.jsonl` and `test_shared.jsonl` in `precomputed/<dataset>_how/`), skip step 2.

Every script prints the command it runs (`[CMD] ...`); `DRY_RUN=1` prints without running. The same steps without
the wrapper:

```bash
python -m bt4rec.cli.prepare_protocol --dataset $DS --sizes 100,300,500,1000 --seed 42
python -m bt4rec.cli.precompute --dataset $DS
python -m bt4rec.cli.build_tree --input precomputed/${DS}_how/train_shared.jsonl \
    --output-dir trees/${DS}_tree              # 02_comemtree.sh tree passes the values of configs/tree.yaml
python -m bt4rec.cli.run --dataset $DS --modes native,tree
```

Every CLI has `--help`.

### Reference results (1000 users, Qwen2.5-7B-Instruct, N@1 / N@5 / R@5)

| | Books | CDs | Video_Games |
|---|---|---|---|
| `native` | .199 / .306 / .412 | .230 / .388 / .534 | .185 / .324 / .460 |
| `tree` (CoMemTree) | .273 / .403 / .525 | .269 / .438 / .585 | .254 / .418 / .571 |

Gemma decodes greedily, but a different batch can change a few labels, so a re-extraction of the memories can move
`tree` by about .005.

## Running on a PBS cluster (qsub)

The same scripts run inside jobs. Each job below asks for one GPU; adapt the queue, resources and environment
lines to your cluster.

```bash
cd /path/to/CMT && mkdir -p logs
DS=Books

job() {   # [DEP=<jobid>:<jobid>] job <name> <walltime> <command ...>   -> prints the job id
  qsub -q small_gpuq -l select=1:ncpus=8:ngpus=1:mem=32gb -l walltime=$2 -N $1 -j oe -o logs/ \
       ${DEP:+-W depend=afterok:$DEP} -v CMD="${*:3}",REPO="$PWD" <<'EOF'
cd "$REPO"
source ~/miniconda3/bin/activate && conda activate Astar      # your environment
export PYTHONPATH=$PWD/src
# pick the least used GPU when the scheduler does not set CUDA_VISIBLE_DEVICES
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2 -n | head -1 | cut -d, -f1)}
eval "$CMD"
EOF
}

bash scripts/01_prepare_protocol.sh $DS                   # on the login node (CPU)

# behaviour memories in two parallel parts, then a short merge job that writes train/test
A=$(job cmt_p0 04:00:00 SHARD=0/2 bash scripts/02_comemtree.sh $DS precompute)
B=$(job cmt_p1 04:00:00 SHARD=1/2 bash scripts/02_comemtree.sh $DS precompute)
M=$(DEP=$A:$B job cmt_merge 01:00:00 bash scripts/02_comemtree.sh $DS precompute)

# then the Tree (embeds ~5k windows, GPU) and the ranking
T=$(DEP=$M job cmt_tree 00:30:00 bash scripts/02_comemtree.sh $DS tree)
DEP=$T job cmt_rank 02:00:00 RUN_DIR=results/comemtree/${DS}_main bash scripts/02_comemtree.sh $DS main

qstat -u $USER                                            # job status
grep -nE "Traceback|Error" logs/*.OU | tail               # check the logs before reading results
```

A job that stops early can be submitted again with the same command: extraction resumes from its cache, and the
ranking resumes in the same `RUN_DIR` with `EXTRA_ARGS=--resume`.

## Ranking modes

| Mode | Prompt |
|---|---|
| `native` | history and candidates only |
| `tree` | history, WHAT of the latest window, HOW of the state predicted by the Tree ("ADDITIONAL BEHAVIOR GUIDANCE") |

Both modes show the 20 candidates in the frozen order and use the same history (the last 20 `train` items),
template, output format (a JSON list of candidate labels) and parser. The template has a content-match rule: a
candidate of the same series / author / specific topic as any history item is strong evidence, and the behaviour
guidance decides which part of the history the next choice continues, returns to or moves away from.
(`baseline/native_llm.py`, LLMRank, uses the same template without this rule.)

## How it works

**Windows.** The last 20 `train` items of a user (items without a title are skipped) are cut into
non-overlapping windows of 3 items, oldest first; if the count is not a multiple of 3, the last window is the last
3 items. Each window gets one Gemma call. The held-out `test` item is never read.

**Behaviour memory** (`bt4rec/behavior/how.py`). The prompt shows the user's earlier items as reference and the
3 window items, and asks for WHAT (a concrete description of the window's preference and 3-8 phrases) and four
slots, one value each, never "unknown":

| Slot | Values | Question |
|---|---|---|
| history | same / related / different / none | is the window's main genre / topic already in the earlier history (checked item by item)? |
| topic | same / related / different | do the window items share one genre / topic? |
| series | same / none | do two different window items belong to the same series? |
| side | Books: fiction / nonfiction / mixed; CDs: album / compilation / soundtrack / mixed; Video_Games: game / accessory / digital / mixed | |

The domain changes only the WHAT evidence and the meaning of the slots:

| | Books | CDs | Video_Games |
|---|---|---|---|
| WHAT | genre / topic, fiction or not, audience, series and volume, author when visible | artist, genre / style, era, mood, release type | platform, franchise, item type, genre |
| history same | an earlier item has the same genre / topic | the same artist or the same specific genre / style | the same franchise, or the same platform and genre |
| series same | two window items of the same series | two window items by the same artist | two window items of the same franchise |

`trajectory_signature` is the slot string, e.g. `history: related; topic: same; series: none; side: fiction`.
mechanism / scope / direction are derived in code, first matching rule: an item repeated -> repetition; series
same -> collection expansion; history different -> shifting (topic same) or cross-category exploration; topic
different -> cross-category exploration; history related -> adjacent exploration (topic same) or broadening;
topic related -> broadening; otherwise persistence. Generation: `max_seq_length` 4096, `max_new_tokens` 384.

**Behaviour Tree** (`bt4rec.cli.build_tree`, `configs/tree.yaml`). The HOW text of every window (mechanism, scope,
direction, signature; no WHAT) is embedded with Qwen3-Embedding-0.6B and grouped by K-means (K = 50) into states,
each represented by its medoid window. A reverse suffix tree over every user's state sequence stores the
next-state distribution of each context of up to 5 states: per-user normalised counts, smoothing towards the
parent (kappa = 5), and a node is kept only with >= 3 users / 3 occurrences and a next-state distribution at
JSD >= 0.05 from its parent.

**Ranking** (`bt4rec.cli.run`). The user's windows are mapped to the nearest state (the same text and rule as the
build); the Tree returns the most likely next state for the longest supported context (backing off to shorter
contexts, down to the root), and its HOW (mechanism, scope, signature) is shown next to the WHAT of the latest
window.

## Outputs

- `trees/<DS>_tree/`: `behavior_states.json`, `behavior_state_embeddings.npy`, `behavior_tree.json`,
  `memory_state_assignments.jsonl`, `tree_stats.json`.
- `results/comemtree/<run>/summary.json`: Hit@K, NDCG@K, MRR per mode, `tree - native` with paired bootstrap,
  parse rate, configuration.
- `results/comemtree/<run>/rankings.jsonl`: per user, the evidence shown (WHAT, HOW, the Tree state and context),
  and for every mode the LLM output, the final ranking and `target_rank`.
- `results/comemtree/<run>/prompt_example.txt`: the filled-in prompt of every mode for one user.

## Repository layout

```
configs/datasets/   one file per dataset (Books, CDs, Video_Games): paths, history size, window size
configs/tree.yaml   hyper-parameters of the behaviour Tree
scripts/            01_prepare_protocol.sh, 02_comemtree.sh (plan | precompute | tree | prompts | test | main),
                    dataset_stats.py
src/bt4rec/
  data/        frozen protocol, items, candidates, behaviour cache
  behavior/    windows, the HOW prompt and parsing (how.py), Gemma batching (gemma.py), record packing
  tree/        state clustering, Tree build, state mapping and query
  guidance/    HOW fields of a state (sources.py)
  llm/         Qwen2.5 list ranker, embedding encoder
  ranking/     prompts and output parser
  eval/        metrics, paired bootstrap, cost accounting (baselines)
  cli/         prepare_protocol, precompute, build_tree, run
baseline/           LLMRank (native), i2Agent, MemRec, aMem4Rec, A-LLMRec, Random / Pop / LightGCN / SASRec
tests/              unit tests on synthetic data (CPU): python -m unittest tests.test_core
```

## Baselines

See `baseline/README.md`. All baselines use the same frozen protocol and write the same `cost_summary.json`
format.
