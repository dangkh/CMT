#!/usr/bin/env bash
# CoMemTree pipeline after the frozen protocol (scripts/01_prepare_protocol.sh).
# Usage: bash scripts/02_comemtree.sh <dataset> <stage>
#   plan        count the windows to extract (no GPU)
#   precompute  HOW v2 behaviour memories, one Gemma call per 3-item window (GPU) -> $HOW2_DIR/{train,test}_shared.jsonl
#               SHARD=i/n: extract only part i of n (run the parts in parallel), then run `precompute`
#               once more WITHOUT SHARD to merge the parts and write train/test
#   score       behaviour states, collaborative tree, candidate scores (CPU)      -> results/tree_scores_<dataset>.json
#   prompts     filled-in prompts of TEST_USERS users, no LLM
#   test        ranking of TEST_USERS users (GPU)
#   main        ranking of the 1000 frozen eval users (GPU)                         -> results/comemtree/<run>/
# Env: MODES (native,tree), SHORTLIST (10), TEMPLATE (hist|paper), HOW2_DIR, SCORES, RUN_DIR, BATCH_SIZE (8),
#      LLM_BATCH_SIZE (Gemma batch, 8), TEST_USERS (10), EXTRA_ARGS (appended to the python command).
source "$(dirname "$0")/_common.sh" "${1:-CDs}"
STAGE="${2:-plan}"
HOW2_DIR="${HOW2_DIR:-${HOW2_DIR_DEFAULT:-precomputed/${DS}_how_v2}}"
SCORES="${SCORES:-results/tree_scores_${DS}.json}"
pre=(--dataset "$DS" --data-root "$DATA_ROOT" --output-dir "$HOW2_DIR"
     --user-ids-file "$EVAL_FILE" --history-size "$HIST" --window-size "$WINDOW")
[[ -z "${LLM_BATCH_SIZE:-}" ]] || pre+=(--llm-batch-size "$LLM_BATCH_SIZE")
[[ -z "${SHARD:-}" ]] || pre+=(--shard "$SHARD")
rank=(--dataset "$DS" --data-root "$DATA_ROOT" --precomputed-behaviors "$HOW2_DIR/test_shared.jsonl"
      --cand-scores "$SCORES" --modes "${MODES:-native,tree}" --shortlist "${SHORTLIST:-10}"
      --template "${TEMPLATE:-hist}" --history-size "$HIST" --user-ids-file "$EVAL_FILE"
      --candidate-file "$CAND_FILE" --llm-batch-size "${BATCH_SIZE:-8}" --seed "$SEED"
      --output-root "${OUTPUT_ROOT:-results/comemtree}")
[[ -z "${RUN_DIR:-}" ]] || rank+=(--run-dir "$RUN_DIR")
case "$STAGE" in
  plan)       run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" --plan-only ${EXTRA_ARGS:-} ;;
  precompute) run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" ${EXTRA_ARGS:-} ;;
  score)      run "$PYTHON" -m bt4rec.cli.score_tree --dataset "$DS" --data-root "$DATA_ROOT" --pre "$HOW2_DIR" \
                  --history-size "$HIST" --seed "$SEED" --save-scores "$SCORES" ${EXTRA_ARGS:-} ;;
  prompts)    run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" --prompts-only ${EXTRA_ARGS:-} ;;
  test)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${TEST_USERS:-10}" ${EXTRA_ARGS:-} ;;
  main)       run "$PYTHON" -m bt4rec.cli.run "${rank[@]}" --max-users "${MAX_USERS:-1000}" ${EXTRA_ARGS:-} ;;
  *) echo "Unknown stage $STAGE (plan|precompute|score|prompts|test|main)" >&2; exit 2 ;;
esac
