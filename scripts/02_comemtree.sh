#!/usr/bin/env bash
# CoMemTree pipeline after the frozen protocol (scripts/01_prepare_protocol.sh).
# Usage: bash scripts/02_comemtree.sh <dataset> <stage>
#   plan        count the windows to extract (no GPU)
#   precompute  behaviour memories, one Gemma call per 3-item window (GPU) -> $HOW_DIR/{train,test}_shared.jsonl
#               (HOW v2 for CDs / Video_Games, HOW ctx for Books: `how` in configs/datasets/<dataset>.yaml)
#               SHARD=i/n: extract only part i of n (run the parts in parallel), then run `precompute`
#               once more WITHOUT SHARD to merge the parts and write train/test
#   tree        the collaborative tree (`tree` in the dataset config):
#                 score (CDs, Video_Games): states, tree, candidate scores (CPU) -> results/tree_scores_<dataset>.json
#                 how   (Books): V1 behaviour Tree, configs/tree.yaml (GPU for the embeddings) -> $TREE_DIR
#               (`score` is the old name of this stage)
#   prompts     filled-in prompts of TEST_USERS users, no LLM
#   test        ranking of TEST_USERS users (GPU)
#   main        ranking of the 1000 frozen eval users (GPU)                         -> results/comemtree/<run>/
# Env: MODES (native,tree), SHORTLIST (10), TEMPLATE (hist|paper), HOW_DIR, SCORES, TREE_DIR, RUN_DIR,
#      BATCH_SIZE (8), LLM_BATCH_SIZE (Gemma batch, 8), TEST_USERS (10), EXTRA_ARGS (appended to the python command).
#      Overrides of the dataset config (e.g. the Books setting on CDs / Video_Games):
#        HOW=v2|ctx   TREE=score|how   CONTENT=0|1  (content-match rule in the ranking template)
#      HOW / TREE different from the config change the default folders to precomputed/<DS>_how_<HOW> and
#      trees/<DS>_how_ctx, so the config's own outputs are never overwritten.
source "$(dirname "$0")/_common.sh" "${1:-CDs}"
STAGE="${2:-plan}"
if [[ -n "${HOW:-}" && "$HOW" != "$HOW_KIND" ]]; then HOW_KIND="$HOW"; HOW_DIR_DEFAULT="precomputed/${DS}_how_${HOW}"; fi
if [[ -n "${TREE:-}" && "$TREE" != "$TREE_KIND" ]]; then TREE_KIND="$TREE"; TREE_DIR_DEFAULT="trees/${DS}_how_ctx"; fi
HOW_DIR="${HOW_DIR:-${HOW2_DIR:-$HOW_DIR_DEFAULT}}"
SCORES="${SCORES:-results/tree_scores_${DS}.json}"
TREE_DIR="${TREE_DIR:-$TREE_DIR_DEFAULT}"
pre=(--dataset "$DS" --data-root "$DATA_ROOT" --output-dir "$HOW_DIR" --how "$HOW_KIND"
     --user-ids-file "$EVAL_FILE" --history-size "$HIST" --window-size "$WINDOW")
[[ -z "${LLM_BATCH_SIZE:-}" ]] || pre+=(--llm-batch-size "$LLM_BATCH_SIZE")
[[ -z "${SHARD:-}" ]] || pre+=(--shard "$SHARD")
rank=(--dataset "$DS" --data-root "$DATA_ROOT" --precomputed-behaviors "$HOW_DIR/test_shared.jsonl"
      --modes "${MODES:-native,tree}" --history-size "$HIST" --user-ids-file "$EVAL_FILE"
      --candidate-file "$CAND_FILE" --llm-batch-size "${BATCH_SIZE:-8}" --seed "$SEED"
      --output-root "${OUTPUT_ROOT:-results/comemtree}")
rank+=(--tree-kind "$TREE_KIND")
[[ -z "${CONTENT:-}" ]] || { [[ "$CONTENT" == 1 ]] && rank+=(--content-rule) || rank+=(--no-content-rule); }
if [[ "$TREE_KIND" == how ]]; then
  rank+=(--tree-dir "$TREE_DIR")
else
  rank+=(--cand-scores "$SCORES" --shortlist "${SHORTLIST:-10}" --template "${TEMPLATE:-hist}")
fi
[[ -z "${RUN_DIR:-}" ]] || rank+=(--run-dir "$RUN_DIR")
tree_v1=(--input "$HOW_DIR/train_shared.jsonl" --output-dir "$TREE_DIR" --seed "$SEED"
         --num-clusters "$TREECFG_NUM_CLUSTERS" --cluster-mode "$TREECFG_CLUSTER_MODE"
         --constraint-level "$TREECFG_CONSTRAINT_LEVEL" --cluster-text-field "$TREECFG_CLUSTER_TEXT_FIELD"
         --embedding-model "$TREECFG_EMBEDDING_MODEL" --min-cluster-similarity "$TREECFG_MIN_CLUSTER_SIMILARITY"
         --min-cluster-margin "$TREECFG_MIN_CLUSTER_MARGIN" --max-order "$TREECFG_MAX_ORDER"
         --count-mode "$TREECFG_COUNT_MODE" --smoothing-kappa "$TREECFG_SMOOTHING_KAPPA"
         --min-support-users "$TREECFG_MIN_SUPPORT_USERS" --min-support-occurrences "$TREECFG_MIN_SUPPORT_OCCURRENCES"
         --min-jsd "$TREECFG_MIN_JSD" --label-assignment "$TREECFG_LABEL_ASSIGNMENT"
         --state-signature "$TREECFG_STATE_SIGNATURE")
[[ "$TREECFG_CONFIDENCE_FILTER" != true ]] || tree_v1+=(--confidence-filter)
[[ "$TREECFG_COLLAPSE_CONSECUTIVE_STATES" != true ]] || tree_v1+=(--collapse-consecutive-states)
case "$STAGE" in
  plan)       run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" --plan-only ${EXTRA_ARGS:-} ;;
  precompute) run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" ${EXTRA_ARGS:-} ;;
  tree|score)
    if [[ "$TREE_KIND" == how ]]; then
      run "$PYTHON" -m bt4rec.cli.build_tree "${tree_v1[@]}" ${EXTRA_ARGS:-}
    else
      run "$PYTHON" -m bt4rec.cli.score_tree --dataset "$DS" --data-root "$DATA_ROOT" --pre "$HOW_DIR" \
          --history-size "$HIST" --seed "$SEED" --save-scores "$SCORES" ${EXTRA_ARGS:-}
    fi ;;
  prompts)    run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" --prompts-only ${EXTRA_ARGS:-} ;;
  test)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" ${EXTRA_ARGS:-} ;;
  main)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${MAX_USERS:-1000}" ${EXTRA_ARGS:-} ;;
  *) echo "Unknown stage $STAGE (plan|precompute|tree|prompts|test|main)" >&2; exit 2 ;;
esac
