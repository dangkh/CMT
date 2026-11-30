#!/usr/bin/env bash
# CoMemTree with HOW v2 (README: "Quick start" and "How HOW v2 works").
# Usage: bash scripts/05_comemtree_v2.sh <dataset> <stage>
#   plan        audit the HOW v2 windows to extract (no GPU)
#   precompute  HOW v2 memories, one Gemma call per 3-item window (GPU)        -> $HOW2_DIR/{train,test}_shared.jsonl
#               SHARD=i/n: extract only part i of n (run the n parts in parallel), then run `precompute`
#               once more WITHOUT SHARD to merge the parts and write train/test.
#   score       collaborative state tree + candidate scores (CPU)                -> results/how_v2_scores_<dataset>.json
#   prompts     filled-in prompts for TEST_USERS users, no LLM
#   test        ranking on TEST_USERS users (GPU)
#   main        ranking on the 1000 frozen eval users (GPU)                      -> results/comemtree_v2/<run>/
# Env: MODES (default how2,how2_latest,how2_global,how2_tree), SHORTLIST (10), TEMPLATE (hist|paper),
#      HOW2_DIR / SCORES overrides, RUN_DIR, BATCH_SIZE (8), LLM_BATCH_SIZE (Gemma, 8), EXTRA_ARGS.
source "$(dirname "$0")/_common.sh" "${1:-CDs}"
STAGE="${2:-plan}"
HOW2_DIR="${HOW2_DIR:-${HOW2_DIR_DEFAULT:-precomputed/${DS}_how_v2}}"
SCORES="${SCORES:-results/how_v2_scores_${DS}.json}"
pre=(--backend gemma --behavior-domain how_v2 --dataset "$DS" --data-root "$DATA_ROOT" --output-dir "$HOW2_DIR"
     --user-ids-file "$EVAL_FILE" --history-size "$HIST" --window-size "$WINDOW" --no-auto-existing-train)
[[ -z "${LLM_BATCH_SIZE:-}" ]] || pre+=(--llm-batch-size "$LLM_BATCH_SIZE")
[[ -z "${SHARD:-}" ]] || pre+=(--shard "$SHARD")
rank=(--dataset "$DS" --data-root "$DATA_ROOT" --precomputed-behaviors "$HOW2_DIR/test_shared.jsonl"
      --cand-scores "$SCORES" --modes "${MODES:-how2,how2_latest,how2_global,how2_tree}"
      --shortlist "${SHORTLIST:-10}" --template "${TEMPLATE:-hist}" --history-size "$HIST"
      --user-ids-file "$EVAL_FILE" --candidate-file "$CAND_FILE" --llm-batch-size "${BATCH_SIZE:-8}"
      --seed "$SEED" --output-root "${OUTPUT_ROOT:-results/comemtree_v2}")
[[ -z "${RUN_DIR:-}" ]] || rank+=(--run-dir "$RUN_DIR")
case "$STAGE" in
  plan)       run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" --plan-only ${EXTRA_ARGS:-} ;;
  precompute) run "$PYTHON" -m bt4rec.cli.precompute "${pre[@]}" ${EXTRA_ARGS:-} ;;
  score)      run "$PYTHON" -m bt4rec.cli.score_tree_v2 --dataset "$DS" --data-root "$DATA_ROOT" --pre "$HOW2_DIR" \
                  --history-size "$HIST" --seed "$SEED" --save-scores "$SCORES" ${EXTRA_ARGS:-} ;;
  prompts)    run "$PYTHON" -m bt4rec.cli.run_v2 "${rank[@]}" --max-users "${TEST_USERS:-10}" --prompts-only ${EXTRA_ARGS:-} ;;
  test)       run "$PYTHON" -m bt4rec.cli.run_v2 "${rank[@]}" --max-users "${TEST_USERS:-10}" ${EXTRA_ARGS:-} ;;
  main)       run "$PYTHON" -m bt4rec.cli.run_v2 "${rank[@]}" --max-users "${MAX_USERS:-1000}" ${EXTRA_ARGS:-} ;;
  *) echo "Unknown stage $STAGE (plan|precompute|score|prompts|test|main)" >&2; exit 2 ;;
esac
