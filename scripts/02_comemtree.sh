#!/usr/bin/env bash
# CoMemTree pipeline after the frozen protocol (scripts/01_prepare_protocol.sh).
# Usage: bash scripts/02_comemtree.sh <dataset> <stage>      (dataset: Books | Video_Games | CDs)
#   plan        count the windows to extract (no GPU)
#   precompute  behaviour memories, one Gemma call per 3-item window (GPU)  -> $HOW_DIR/{train,test}_shared.jsonl
#               SHARD=i/n: extract only part i of n (run the parts in parallel), then run `precompute`
#               once more WITHOUT SHARD to merge the parts and write train/test
#   tree        behaviour states and the Tree, configs/tree.yaml (GPU for the embeddings)  -> $TREE_DIR
#   prompts     filled-in prompts of TEST_USERS users, no LLM
#   test        ranking of TEST_USERS users (GPU)
#   main        ranking of the 1000 frozen eval users (GPU)                             -> results/comemtree/<run>/
# Env: MODES (native,tree), HOW_DIR / TREE_DIR (default: how_dir / tree_dir of configs/datasets/<dataset>.yaml),
#      RUN_DIR, BATCH_SIZE (8), LLM_BATCH_SIZE (Gemma batch, 8), TEST_USERS (10), EXTRA_ARGS (appended).
source "$(dirname "$0")/_common.sh" "${1:-Books}"
STAGE="${2:-plan}"
HOW_DIR="${HOW_DIR:-$HOW_DIR_DEFAULT}"
TREE_DIR="${TREE_DIR:-$TREE_DIR_DEFAULT}"
pre=(--dataset "$DS" --data-root "$DATA_ROOT" --output-dir "$HOW_DIR"
     --user-ids-file "$EVAL_FILE" --history-size "$HIST" --window-size "$WINDOW")
[[ -z "${LLM_BATCH_SIZE:-}" ]] || pre+=(--llm-batch-size "$LLM_BATCH_SIZE")
[[ -z "${SHARD:-}" ]] || pre+=(--shard "$SHARD")
rank=(--dataset "$DS" --data-root "$DATA_ROOT" --precomputed-behaviors "$HOW_DIR/test_shared.jsonl"
      --tree-dir "$TREE_DIR" --modes "${MODES:-native,tree}" --history-size "$HIST" --user-ids-file "$EVAL_FILE"
      --candidate-file "$CAND_FILE" --llm-batch-size "${BATCH_SIZE:-8}" --seed "$SEED"
      --output-root "${OUTPUT_ROOT:-results/comemtree}")
[[ -z "${RUN_DIR:-}" ]] || rank+=(--run-dir "$RUN_DIR")
tree=(--input "$HOW_DIR/train_shared.jsonl" --output-dir "$TREE_DIR" --seed "$SEED"
      --num-clusters "$TREECFG_NUM_CLUSTERS" --cluster-mode "$TREECFG_CLUSTER_MODE"
      --constraint-level "$TREECFG_CONSTRAINT_LEVEL" --cluster-text-field "$TREECFG_CLUSTER_TEXT_FIELD"
      --embedding-model "$TREECFG_EMBEDDING_MODEL" --min-cluster-similarity "$TREECFG_MIN_CLUSTER_SIMILARITY"
      --min-cluster-margin "$TREECFG_MIN_CLUSTER_MARGIN" --max-order "$TREECFG_MAX_ORDER"
      --count-mode "$TREECFG_COUNT_MODE" --smoothing-kappa "$TREECFG_SMOOTHING_KAPPA"
      --min-support-users "$TREECFG_MIN_SUPPORT_USERS" --min-support-occurrences "$TREECFG_MIN_SUPPORT_OCCURRENCES"
      --min-jsd "$TREECFG_MIN_JSD" --label-assignment "$TREECFG_LABEL_ASSIGNMENT"
      --state-signature "$TREECFG_STATE_SIGNATURE")
[[ "$TREECFG_CONFIDENCE_FILTER" != true ]] || tree+=(--confidence-filter)
[[ "$TREECFG_COLLAPSE_CONSECUTIVE_STATES" != true ]] || tree+=(--collapse-consecutive-states)
case "$STAGE" in
  plan)       run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" --plan-only ${EXTRA_ARGS:-} ;;
  precompute) run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" ${EXTRA_ARGS:-} ;;
  tree)       run "$PYTHON" -m bt4rec.cli.build_tree "${tree[@]}" ${EXTRA_ARGS:-} ;;
  prompts)    run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" --prompts-only ${EXTRA_ARGS:-} ;;
  test)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" ${EXTRA_ARGS:-} ;;
  main)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${MAX_USERS:-1000}" ${EXTRA_ARGS:-} ;;
  *) echo "Unknown stage $STAGE (plan|precompute|tree|prompts|test|main)" >&2; exit 2 ;;
esac
