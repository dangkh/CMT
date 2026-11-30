# CoMemTree
![CoMemTree Overview](pipeline.png)

Collaborative behaviour memory for LLM-based sequential recommendation.

A user's recent items are cut into 3-item windows, and one LLM call per window describes the behaviour in it:
**WHAT** the user prefers, and **HOW** the preference moves (a behaviour pattern without content names).
Windows are grouped into behaviour states, and a reverse suffix tree learns from many users which state tends
to come next. At test time an LLM ranker (Qwen2.5-7B-Instruct) ranks 20 frozen candidates with one call per user,
helped by the user's own behaviour and by what similar users did next.

The repository has two versions of the method:

| | HOW v1 (paper) | HOW v2 |
|---|---|---|
| HOW of a window | mechanism / scope / trajectory of the 3 window items | for every window item: which earlier items it continues and on which aspect (series, platform, genre, ...), and what it opens; the earlier history is shown to the extractor |
| States and tree | embeddings of the HOW text, K-means (K = 50), reverse suffix tree | content-free HOW vectors, K-means (K and tree order chosen on validation users), reverse suffix tree |
| Use in the ranker | the predicted next HOW as text in the prompt | candidates scored by the predicted next state, shortlist listed best first |
| Run with | `scripts/01` ... `scripts/04` | `scripts/01`, then `scripts/05_comemtree_v2.sh` |

Both versions use the same data, protocol, extraction LLM (Gemma-3-4B-it) and ranking LLM, and the same number
of LLM calls (one per window offline, one per user and mode online).

## Installation

```bash
pip install -e .            # or: export PYTHONPATH=$PWD/src
pip install -e .[gpu]       # torch, transformers, sentence-transformers, unsloth
```

Run every command from the repository root. The extraction and ranking steps need one GPU (24 GB is enough);
the HOW v2 tree and scoring step runs on CPU.

## Data

Each dataset lives in `data/<dataset>/` (`CDs`, `Video_Games`, `Books`, `ML`). Three input files are needed:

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

Step 1 of the pipeline writes the frozen protocol to `data/<dataset>/protocol/`:
`eval_users_1000.json` (the 1000 evaluation users), `train_users_1000.json` (the same ids: only `train` events
are ever observed), `user_candidates_testpool1000_seed42.json` (`{user_id: {"target": [test_item], "candidates":
[20 item ids]}}`: the test item and 19 negatives, in a fixed order) and `frozen_protocol_summary.json`.

Behaviour memories go to `precomputed/`, Trees to `trees/`, scores and runs to `results/`. Dataset paths are set
in `configs/datasets/<dataset>.yaml`. Books uses the item title only (the information the baselines get).

## Quick start (local machine)

```bash
export PYTHONPATH="$(pwd)/src"
DS=Video_Games                                    # CDs | Video_Games | Books | ML

# 1. frozen protocol (CPU, once per dataset)
bash scripts/01_prepare_protocol.sh $DS
```

### CoMemTree with HOW v2

```bash
# 2. HOW v2 memories: one Gemma call per 3-item window of the 1000 users (GPU, a few hours)
bash scripts/05_comemtree_v2.sh $DS plan          # how many windows will be extracted (no GPU)
CUDA_VISIBLE_DEVICES=0 bash scripts/05_comemtree_v2.sh $DS precompute
# 3. behaviour states, collaborative tree and candidate scores (CPU, a few minutes)
bash scripts/05_comemtree_v2.sh $DS score
# 4. ranking (GPU, about 30 min per mode for 1000 users)
bash scripts/05_comemtree_v2.sh $DS prompts       # check the prompts of 10 users, no LLM
CUDA_VISIBLE_DEVICES=0 bash scripts/05_comemtree_v2.sh $DS main
```

Results: `results/comemtree_v2/<run>/summary.json`. The extraction step can be skipped if the HOW v2 memories
are provided (`precomputed/<DS>_how_v2/train_shared.jsonl` and `test_shared.jsonl`).

### CoMemTree with HOW v1 (paper)

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/02_precompute_behavior.sh $DS run    # HOW v1 memories (GPU)
CUDA_VISIBLE_DEVICES=0 bash scripts/03_build_tree.sh $DS                  # states and Tree (GPU for the embeddings)
CUDA_VISIBLE_DEVICES=0 bash scripts/04_rank.sh $DS main                   # ranking
```

Results: `results/comemtree/<run>/summary.json`.

Every script prints the command it runs (`[CMD] ...`); `DRY_RUN=1` prints without running. Every CLI has
`--help`, e.g. `python -m bt4rec.cli.run_v2 --help`.

## Running on a PBS cluster (qsub)

The same scripts run inside a job. Each job below asks for one GPU; adapt the queue, resources and environment
lines to your cluster.

```bash
cd /path/to/CMT && mkdir -p logs
DS=Video_Games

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

# HOW v2 memories in two parallel parts, then a short merge job that writes train/test
A=$(job how2_p0 04:00:00 SHARD=0/2 bash scripts/05_comemtree_v2.sh $DS precompute)
B=$(job how2_p1 04:00:00 SHARD=1/2 bash scripts/05_comemtree_v2.sh $DS precompute)
M=$(DEP=$A:$B job how2_merge 01:00:00 bash scripts/05_comemtree_v2.sh $DS precompute)

# after the merge job: scores on the login node (CPU), then the ranking job
bash scripts/05_comemtree_v2.sh $DS score
job how2_rank 03:00:00 RUN_DIR=results/comemtree_v2/${DS}_main bash scripts/05_comemtree_v2.sh $DS main

# HOW v1 in the same way, e.g.
# job how1_rank 03:00:00 bash scripts/04_rank.sh $DS main

qstat -u $USER                                       # job status
grep -nE "Traceback|Error" logs/*.OU | tail          # check the logs before reading results
```

A job that stops early can be submitted again with the same command: extraction resumes from its cache, and the
ranking resumes when the same `RUN_DIR` is given (`EXTRA_ARGS=--resume`).

## Ranking modes

All modes share the history (the last 20 `train` items; 30 for ML), the 20 frozen candidates, the output format
(a JSON list of candidate labels C01..C20) and the parser.

**HOW v1** (`bt4rec.cli.run`, `scripts/04_rank.sh`, `MODES=...`):

| Mode | WHAT in the prompt | HOW in the prompt |
|---|---|---|
| `native` | – | – (history and candidates only, LLMRank) |
| `latest_what_only` | latest window | – |
| `latest_how_only` | – | latest window |
| `tree` | latest window | Tree prediction (**CoMemTree**) |
| `tree_v2` | latest 3 windows | Tree prediction |

**HOW v2** (`bt4rec.cli.run_v2`, `scripts/05_comemtree_v2.sh`, `MODES=...`). Every prompt shows the WHAT and the
HOW v2 of the user's latest window. The three shortlist modes use the same prompt and differ only in the score
that orders the shortlist:

| Mode | Candidates shown | Role |
|---|---|---|
| `how2` | all 20, frozen order | LLM + HOW v2, no collaborative memory |
| `how2_latest` | top 10 by the user's own last state, best first | latest state, no collaboration |
| `how2_global` | top 10 by the global next-state distribution | transfer from other users without the user's state |
| `how2_tree` | top 10 by the collaborative tree, best first | **CoMemTree with HOW v2** |

After the LLM ranks the shortlist, the other 10 candidates follow in the same score order. `TEMPLATE=hist`
(default) makes the item history the primary evidence; `TEMPLATE=paper` keeps the HOW v1 prompt.

## How HOW v2 works

**Windows.** The last 20 `train` items of a user (items without a title are skipped) are cut into
non-overlapping windows of 3 items, oldest first; if the count is not a multiple of 3, the last window is the last
3 items. Each window gets one Gemma call; the held-out `test` item is never read.

**Extraction** (`bt4rec/behavior/how_v2.py`, `bt4rec/guidance/attrs.py`).

1. Code reads item facts from the metadata. Video_Games: platform, series (from the title), brand, genre, item
   type (game / accessory / console / digital content). CDs: artist, genre and style from the categories. Books:
   series and format from the title. For each window item, code lists which earlier items share each fact, e.g.
   `#20: continues series of #12; new item type (first time)`.
2. The prompt shows the earlier history as reference (`#1 ... #17`), the 3 window items (`#18 ... #20`) and the
   facts, and asks for A) WHAT: a concrete description of the window's preference and 3-8 phrases, and B) HOW: for
   each window item, which earlier items (by number) it continues and on which aspect, and which new aspect it
   opens with its relation (complementary / adjacent / unrelated). Gemma only adds what the facts miss.
3. Code facts are kept as they are; Gemma's answer adds the other aspects and the relations. If the answer is
   broken, the code facts are kept, so every window has a HOW.
4. Stored per window (`train_shared.jsonl`) and per user (`test_shared.jsonl`):

   ```json
   "how_steps": [{"item_id": "B00004",
                  "continues": [{"aspect": "series", "ref_ids": ["B00001"], "gap": 3}],
                  "opens": [{"aspect": "item type", "relation": "complementary"}]}]
   ```
   `gap` is the distance to the nearest referenced item (1 = latest, 2-3 = recent, more = earlier).

**Collaborative memory and scores** (`bt4rec/tree/comemtree_v2.py`, `bt4rec.cli.score_tree_v2`).

1. Each window becomes a content-free vector: per aspect, whether its items continue the latest / recent / earlier
   items or open the aspect; the relation of opened aspects; items with no link. K-means groups the vectors into
   K behaviour states.
2. A reverse suffix tree over every user's sequence of window states counts which state comes next; a context
   with too little support backs off to its parent.
3. Each state keeps how often the first item after a window in that state has each relation to the history.
   A candidate's score is how likely it is under the predicted next states, compared with a random item.
4. K, the tree order and the smoothing are chosen on validation users (20% of the users, their last train
   transition). Each evaluation user is scored with its own transitions removed, so the scores come from other
   users. The output is deterministic for a given `--seed`.

**Ranking** (`bt4rec.cli.run_v2`). The prompt shows the HOW v2 of the latest window with the user's own history
numbers and titles, e.g. `#20 "Halo 4": continues the series thread of #12 "Halo 3" (earlier)`. In the shortlist
modes the note says the candidates are listed best first by collaborative memory and that the order is a strong
prior the LLM may change.

## Outputs

`results/comemtree*/<run>/`:

- `summary.json`: Hit@K, NDCG@K, MRR per mode, differences and paired bootstrap against the reference mode
  (`latest_what_only` for HOW v1, `how2_latest` for HOW v2), parse quality, configuration
- `rankings.jsonl`: per user, the evidence shown and for every mode the ranking, `target_rank` and parse details
  (HOW v2 also stores the shortlist shown)
- `prompt_example.txt`: the filled-in prompt of every mode for one user
- `cost_summary.json` (HOW v1): LLM calls and tokens per user, and the number of memories

`results/how_v2_scores_<DS>.json` holds the HOW v2 candidate scores (`tree`, `tree0` = global, `latest`,
`tree1..3` = fixed orders) and the learned states. `score_tree_v2` also prints the scores alone (no LLM) with
paired bootstrap differences.

Extraction cost (tokenizer only, no GPU): `python scripts/count_behavior_tokens.py --dataset CDs`.
Dataset statistics: `python scripts/dataset_stats.py --help`.

## Repository layout

```
configs/      datasets/<dataset>.yaml (paths, history size), tree.yaml (HOW v1 Tree settings)
scripts/      01_prepare_protocol.sh   frozen users and candidates
              02_precompute_behavior.sh, 03_build_tree.sh, 04_rank.sh   CoMemTree with HOW v1
              05_comemtree_v2.sh       CoMemTree with HOW v2 (plan | precompute | score | prompts | test | main)
src/bt4rec/
  data/       protocol, items, candidates, behaviour cache
  behavior/   windows and behaviour extraction (gemma / qwen backends); how_v2.py = HOW v2
  guidance/   attrs.py = item facts for HOW v2; sources.py = HOW shown to the ranker
  tree/       HOW v1 states and Tree (builder, query, ...); comemtree_v2.py = HOW v2 states, tree and scores
  llm/        Qwen3 sentence encoder, Qwen2.5 list ranker
  ranking/    prompts, modes, output parser
  eval/       metrics and paired bootstrap, cost accounting
  cli/        prepare_protocol, precompute, build_tree, run (HOW v1), score_tree_v2, run_v2 (HOW v2)
baseline/     LLMRank (native), i2Agent, MemRec, aMem4Rec, A-LLMRec, Random / Pop / LightGCN / SASRec
tests/        unit tests on synthetic data (CPU): python -m unittest tests.test_core
```

## Baselines

See `baseline/README.md`. All baselines use the same frozen protocol and write the same `cost_summary.json`
format.

## Provided data

The processed **Amazon CDs and Vinyl (CDs)** dataset and the HOW v1 behaviour memories used in the paper:
[Download CDs dataset and precomputed behaviours](https://drive.google.com/drive/folders/1ZgHEzxS2aGC47hfCELP6fljABwtk9Eyd?usp=sharing).
Place the dataset files in `data/CDs/` and the behaviour files in `precomputed/CDs/`, then run from step 3
(HOW v1):

```bash
export PYTHONPATH="$(pwd)/src"
CUDA_VISIBLE_DEVICES=0 python -m bt4rec.cli.build_tree --input precomputed/CDs/train_shared.jsonl \
    --output-dir trees/CDs_global_1000_20 --seed 42
CUDA_VISIBLE_DEVICES=0 python -m bt4rec.cli.run --dataset CDs --tree-dir trees/CDs_global_1000_20 \
    --precomputed-behaviors precomputed/CDs/test_shared.jsonl \
    --modes native,latest_what_only,latest_how_only,tree,tree_v2 --tree-max-query-order 2 \
    --llm-batch-size 8 --output-root results/comemtree
```

`--tree-max-query-order` is the longest context used to query the Tree (0 = the full Tree).
