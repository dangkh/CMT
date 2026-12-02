# CoMemTree
![CoMemTree Overview](pipeline.png)

Collaborative behaviour memory for LLM-based sequential recommendation.

1. **Behaviour memory.** A user's recent items are cut into 3-item windows. One LLM call per window
   (Gemma-3-4B-it) describes **WHAT** the user prefers in the window and **HOW** the window relates to the
   user's earlier items.
2. **Collaborative tree.** Windows are grouped into behaviour states. A reverse suffix tree over the state
   sequences of many users learns which state tends to come next.
3. **Ranking.** An LLM ranker (Qwen2.5-7B-Instruct) ranks 20 frozen candidates with one call per user, with the
   user's history, the WHAT of the latest window and the collaborative tree's prediction in the prompt.

Two settings share these steps; `configs/datasets/<dataset>.yaml` selects one (`how` and `tree`):

| | CDs, Video_Games (`how: v2`, `tree: score`) | Books (`how: ctx`, `tree: how`) |
|---|---|---|
| HOW | per window item: the aspects (series, platform, genre, ...) it continues from earlier items and the aspects it opens | four slots per window (history / topic / series / side); mechanism / scope / direction derived from them in code |
| Tree | states from content-free HOW vectors; every candidate is scored by how well it fits the predicted next states | V1 Tree (`configs/tree.yaml`): states from the HOW text, the tree predicts the next HOW |
| In the prompt | the top-10 candidates by tree score, listed best first | the predicted HOW next to the latest WHAT; all candidates in the frozen order; content-match rule |

Books is handled differently because the next book is mostly decided by content (the same series, topic or
author as an earlier book): a title-embedding similarity alone is as strong as the LLM ranker, and candidate
scores from content-free states only push the LLM towards a weaker order.

## Installation

```bash
pip install -e .            # or: export PYTHONPATH=$PWD/src
pip install -e .[gpu]       # torch, transformers, unsloth
```

Run every command from the repository root. Extraction and ranking need one GPU (24 GB is enough); the tree
step runs on CPU.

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

Step 1 below writes the frozen protocol to `data/<dataset>/protocol/`: `eval_users_1000.json` (the 1000
evaluation users), `train_users_1000.json` (the same ids: only `train` events are ever observed),
`user_candidates_testpool1000_seed42.json` (`{user_id: {"target": [test_item], "candidates": [20 item ids]}}`:
the test item and 19 negatives, in a fixed order) and `frozen_protocol_summary.json`.

Behaviour memories go to `precomputed/<dataset>_how_v2/` (Books: `precomputed/Books_how_books/`), tree scores to
`results/tree_scores_<dataset>.json` (Books: the V1 Tree in `trees/Books_how_books/`), ranking runs to
`results/comemtree/`. Paths are set in `configs/datasets/<dataset>.yaml`. Books uses the item title only (the
information the baselines get).

## Quick start (local machine)

```bash
export PYTHONPATH="$(pwd)/src"
DS=Video_Games                                            # CDs | Video_Games | Books | ML

bash scripts/01_prepare_protocol.sh $DS                   # 1. frozen users and candidates (CPU)
bash scripts/02_comemtree.sh $DS plan                     #    how many windows will be extracted (no GPU)
CUDA_VISIBLE_DEVICES=0 bash scripts/02_comemtree.sh $DS precompute   # 2. behaviour memories (GPU, a few hours)
bash scripts/02_comemtree.sh $DS tree                     # 3. collaborative tree (CDs / Video_Games: CPU, minutes;
                                                          #    Books: V1 Tree, GPU for the embeddings, minutes)
bash scripts/02_comemtree.sh $DS prompts                  #    check the prompts of 10 users (no LLM)
CUDA_VISIBLE_DEVICES=0 bash scripts/02_comemtree.sh $DS main         # 4. ranking, native and tree (GPU, ~30 min per mode)
```

Results are in `results/comemtree/<run>/summary.json`. If the behaviour memories are provided
(`train_shared.jsonl` and `test_shared.jsonl` in the dataset's memory folder), skip step 2.

Every script prints the command it runs (`[CMD] ...`); `DRY_RUN=1` prints without running. The same steps without
the wrapper:

```bash
python -m bt4rec.cli.prepare_protocol --dataset $DS --sizes 100,300,500,1000 --seed 42
python -m bt4rec.cli.precompute --dataset $DS               # --how v2 | ctx (default from the config)
python -m bt4rec.cli.score_tree --dataset $DS               # CDs / Video_Games
python -m bt4rec.cli.build_tree --input precomputed/Books_how_books/train_shared.jsonl \
    --output-dir trees/Books_how_books                       # Books (02_comemtree.sh tree passes configs/tree.yaml)
python -m bt4rec.cli.run --dataset $DS --modes native,tree
```

Every CLI has `--help`.

## Running on a PBS cluster (qsub)

The same scripts run inside jobs. Each job below asks for one GPU; adapt the queue, resources and environment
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

bash scripts/01_prepare_protocol.sh $DS                   # on the login node (CPU)

# behaviour memories in two parallel parts, then a short merge job that writes train/test
A=$(job cmt_p0 04:00:00 SHARD=0/2 bash scripts/02_comemtree.sh $DS precompute)
B=$(job cmt_p1 04:00:00 SHARD=1/2 bash scripts/02_comemtree.sh $DS precompute)
DEP=$A:$B job cmt_merge 01:00:00 bash scripts/02_comemtree.sh $DS precompute

# when the merge job has finished: the tree, then the ranking job
bash scripts/02_comemtree.sh $DS tree                     # CDs / Video_Games: on the login node (CPU)
# Books: the V1 Tree embeds 5k windows, run it as a job:  T=$(job cmt_tree 00:30:00 bash scripts/02_comemtree.sh Books tree)
job cmt_rank 02:00:00 RUN_DIR=results/comemtree/${DS}_main bash scripts/02_comemtree.sh $DS main

qstat -u $USER                                            # job status
grep -nE "Traceback|Error" logs/*.OU | tail               # check the logs before reading results
```

A job that stops early can be submitted again with the same command: extraction resumes from its cache, and the
ranking resumes in the same `RUN_DIR` with `EXTRA_ARGS=--resume`.

## Ranking modes

| Mode | Prompt | Candidates shown |
|---|---|---|
| `native` | history and candidates only (LLMRank) | all 20, frozen order |
| `tree`, CDs / Video_Games | history, WHAT and HOW of the latest window, note on the collaborative order | top 10 by tree score, best first |
| `tree`, Books | history, WHAT of the latest window, HOW predicted by the V1 Tree (the paper's template) | all 20, frozen order |

All modes use the same history (the last 20 `train` items; 30 for ML), output format (a JSON list of candidate
labels) and parser. In `tree` on CDs / Video_Games, after the LLM ranks the shortlist, the other 10 candidates
follow in tree-score order. Options: `SHORTLIST` (default 10); `TEMPLATE=hist` (default, the item history is the
primary evidence) or `TEMPLATE=paper` (the latest WHAT is the anchor). On Books (`content_rule: true`) the
template of both modes replaces "history = supporting context and tie-breaking evidence" with a content-match rule:
a candidate of the same series / author / specific topic as any history item is strong evidence, and the
behaviour guidance decides which part of the history the next choice continues.

## How it works

**Windows.** The last 20 `train` items of a user (items without a title are skipped) are cut into
non-overlapping windows of 3 items, oldest first; if the count is not a multiple of 3, the last window is the last
3 items. Each window gets one Gemma call. The held-out `test` item is never read.

**Behaviour memory** (`bt4rec/behavior/how_v2.py`, `bt4rec/guidance/attrs.py`).

1. Code reads item facts from the metadata. Video_Games: platform, series (from the title), brand, genre, item
   type (game / accessory / console / digital content). CDs: artist, genre and style from the categories. Books:
   series and format from the title. For each window item, code lists which earlier items share each fact, e.g.
   `#20: continues series of #12; new item type (first time)`.
2. The prompt shows the earlier history as reference (`#1 ... #17`), the 3 window items (`#18 ... #20`) and the
   facts, and asks for WHAT (a concrete description of the window's preference and 3-8 phrases) and HOW (for each
   window item, which earlier items it continues and on which aspect, and which new aspect it opens:
   complementary / adjacent / unrelated). Gemma only adds what the facts miss.
3. Code facts are kept as they are; Gemma's answer adds the other aspects and the relations. If the answer is
   broken, the code facts are kept, so every window has a HOW.
4. Stored per window (`train_shared.jsonl`) and per user (`test_shared.jsonl`):

   ```json
   "how_steps": [{"item_id": "B00004",
                  "continues": [{"aspect": "series", "ref_ids": ["B00001"], "gap": 3}],
                  "opens": [{"aspect": "item type", "relation": "complementary"}]}]
   ```
   `gap` is the distance to the nearest referenced item (1 = latest, 2-3 = recent, more = earlier).

**Collaborative tree** (`bt4rec/tree/comemtree.py`, `bt4rec.cli.score_tree`).

1. Each window becomes a content-free vector: per aspect, whether its items continue the latest / recent / earlier
   items or open the aspect; the relation of opened aspects; items with no link. K-means groups the vectors into K
   behaviour states.
2. A reverse suffix tree over every user's sequence of window states counts which state comes next; a context with
   too little support backs off to its parent.
3. Each state keeps how often the first item after a window in that state has each relation to the history. A
   candidate's score is how likely it is under the predicted next states, compared with a random item.
4. K, the tree order and the smoothing are chosen on validation users (20% of the users, their last train
   transition). Each evaluation user is scored with its own transitions removed, so the scores come from other
   users. The output is deterministic for a given `--seed`.

**Ranking** (`bt4rec.cli.run`). The HOW of the latest window is shown with the user's own history numbers and
titles, e.g. `#20 "Halo 4": continues the series thread of #12 "Halo 3" (earlier)`. The note says the shortlist is
listed best first by collaborative memory and that this order is a strong prior the LLM may change.

### Books

**Behaviour memory** (`bt4rec/behavior/how_ctx.py`, `--how ctx`). Same windows; the prompt shows the earlier
history as reference and the 3 window items, and asks for WHAT (a concrete reading preference: genre / topic,
fiction or not, audience, series and volume, author when visible) and four slots, one value each, never
"unknown":

| Slot | Values | Question |
|---|---|---|
| history | same / related / different / none | is the window's genre / topic already in the earlier history (checked item by item)? |
| topic | same / related / different | do the window items share one genre / topic? |
| series | same / none | do two different window items name the same series? |
| side | fiction / nonfiction / mixed | |

`trajectory_signature` is the slot string, e.g. `history: related; topic: same; series: none; side: fiction`.
mechanism / scope / direction are derived in code, first matching rule: an item repeated -> repetition; series
same -> collection expansion; history different -> shifting (topic same) or cross-category exploration; topic
different -> cross-category exploration; history related -> adjacent exploration (topic same) or broadening;
topic related -> broadening; otherwise persistence. Generation: `max_seq_length` 4096, `max_new_tokens` 384 (a
shorter limit truncates the end of long prompts).

**V1 Tree** (`bt4rec.cli.build_tree`, `configs/tree.yaml`). The HOW text of every window (`structured_combined`:
mechanism, scope, direction, signature) is embedded with Qwen3-Embedding-0.6B and grouped by K-means (K = 50) into
states, each represented by its medoid. A reverse suffix tree over every user's state sequence (contexts up to
5 states, per-user counts, smoothing kappa = 5, nodes kept with >= 3 users / 3 occurrences and a next-state
distribution at JSD >= 0.05 from the parent) stores the next-state distribution.

**Ranking.** The user's windows are mapped to the nearest state (the same text and rule as the build), the tree
returns the most likely next state for the deepest supported context, and its HOW (mechanism, scope, signature)
is shown as "ADDITIONAL BEHAVIOR GUIDANCE" next to the latest WHAT, with the 20 candidates in the frozen order.

**The Books setting on CDs / Video_Games.** `how_ctx.py` also has a games and a music prompt with the same
structure and the same slot -> label rules; only the WHAT evidence and the meaning of the slots change:

| | Video_Games | CDs |
|---|---|---|
| WHAT | platform, franchise, item type (game / accessory / console / digital), genre | artist, genre / style, era, mood, release type |
| history same | an earlier item has the same franchise, or the same platform and genre | an earlier item has the same artist or the same specific genre / style |
| topic same | same platform and same kind of item | one genre / style |
| series same | two window items of the same franchise | two window items by the same artist (or the same named series) |
| side | game / accessory / digital / mixed | album / compilation / soundtrack / mixed |

The configs keep CoMemTree v2 for these datasets; the Books setting is run with environment overrides, into
`precomputed/<DS>_how_ctx/` and `trees/<DS>_how_ctx/`:

```bash
export HOW=ctx TREE=how CONTENT=1 DS=CDs                  # or Video_Games
bash scripts/02_comemtree.sh $DS precompute               # (SHARD=i/n as above, then once more to merge)
bash scripts/02_comemtree.sh $DS tree
RUN_DIR=results/comemtree/${DS}_how_ctx bash scripts/02_comemtree.sh $DS main
```

## Outputs

- `results/tree_scores_<DS>.json` (CDs / Video_Games): per user, the 20 candidates and their tree scores; the chosen
  K, order and smoothing; the learned states. `score_tree` also prints the scores alone (no LLM) with paired
  bootstrap tests.
- `trees/Books_how_books/` (Books): `behavior_states.json`, `behavior_state_embeddings.npy`, `behavior_tree.json`,
  `memory_state_assignments.jsonl` and `tree_stats.json` of the V1 Tree.
- `results/comemtree/<run>/summary.json`: Hit@K, NDCG@K, MRR per mode, `tree - native` with paired bootstrap,
  parse rate, configuration.
- `results/comemtree/<run>/rankings.jsonl`: per user, the evidence shown (WHAT, HOW, the tree shortlist or the
  predicted Books state), and for every mode the LLM output, the final ranking and `target_rank`.
- `results/comemtree/<run>/prompt_example.txt`: the filled-in prompt of every mode for one user.

## Repository layout

```
configs/datasets/   one file per dataset: paths, history size, window size, behaviour memory / tree kind
configs/tree.yaml   hyper-parameters of the V1 Tree (Books)
scripts/            01_prepare_protocol.sh, 02_comemtree.sh (plan | precompute | tree | prompts | test | main),
                    dataset_stats.py
src/bt4rec/
  data/        frozen protocol, items, candidates, behaviour cache
  behavior/    windows, behaviour prompts and parsing (how_v2.py; HOW ctx: how_ctx.py), Gemma batching (gemma.py)
  guidance/    item facts from metadata (attrs.py); HOW fields of a state (sources.py)
  tree/        CoMemTree v2 states / tree / candidate scores (comemtree.py); V1 Tree build, state mapping and
               query for Books (clustering, builder, memories, embeddings, vocab, assign, query, stats)
  llm/         Qwen2.5 list ranker, embedding encoder
  ranking/     prompts and output parser
  eval/        metrics, paired bootstrap, cost accounting
  cli/         prepare_protocol, precompute, score_tree, build_tree, run
baseline/           LLMRank (native), i2Agent, MemRec, aMem4Rec, A-LLMRec, Random / Pop / LightGCN / SASRec
tests/              unit tests on synthetic data (CPU): python -m unittest tests.test_core
```

## Baselines

See `baseline/README.md`. All baselines use the same frozen protocol and write the same `cost_summary.json`
format.
