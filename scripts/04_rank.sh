#!/usr/bin/env bash
# CoMemTree (HOW v1) ranking.
# Usage: CUDA_VISIBLE_DEVICES=0 bash scripts/04_rank.sh <dataset> {validate|prompts|test|main}
#   validate  check the frozen protocol, behaviour cache and Tree (no GPU)
#   prompts   filled-in prompts of TEST_USERS users (encoder only, no ranking LLM)
#   test      ranking on TEST_USERS users (default 10)
#   main      ranking on the 1000 frozen eval users -> results/comemtree/<run>/
# Env: MODES (default native,latest_what_only,latest_how_only,tree,tree_v2), TREE_DIR, TREE_ORDER (0 = full Tree),
#      TEST_BEHAVIORS, BATCH_SIZE (8), RUN_DIR, ALLOW_TREE_SOURCE_MISMATCH=1, SAVE_ALL_PROMPTS=1.
source "$(dirname "$0")/_common.sh" "${1:-CDs}"
STAGE="${2:-validate}"
SUB=""; [[ "${BACKEND:-gemma}" == qwen ]] && SUB="/qwen"
TEST_BEHAVIORS="${TEST_BEHAVIORS:-$PRECOMP_DIR$SUB/test_shared.jsonl}"
MODES="${MODES:-native,latest_what_only,latest_how_only,tree,tree_v2}"
args=(--dataset "$DS" --tree "${TREE_DIR:-$TREE_DEFAULT}" --data-root "$DATA_ROOT"
      --precomputed-behaviors "$TEST_BEHAVIORS"
      --history-size "${HISTORY_SIZE:-$HIST}" --user-ids-file "$EVAL_FILE" --candidate-file "$CAND_FILE"
      --tree-max-query-order "${TREE_ORDER:-0}" --top-next "${TOP_NEXT:-1}"
      --rank-max-new-tokens "${RANK_TOKENS:-1024}" --llm-batch-size "${BATCH_SIZE:-8}"
      --seed "$SEED" --modes "$MODES" --output-root "${OUTPUT_ROOT:-results/comemtree}")
[[ "${ALLOW_TREE_SOURCE_MISMATCH:-0}" != 1 ]] || args+=(--allow-tree-source-mismatch)
[[ "${SAVE_ALL_PROMPTS:-0}" != 1 ]] || args+=(--save-all-prompts)
[[ -z "${RUN_DIR:-}" ]] || args+=(--run-dir "$RUN_DIR")
case "$STAGE" in
  validate) run "$PYTHON" -m bt4rec.cli.run "${args[@]}" --max-users "${MAX_USERS:-1000}" --validate-only ;;
  prompts)  run "$PYTHON" -m bt4rec.cli.run "${args[@]}" --max-users "${TEST_USERS:-10}" --prompts-only ;;
  test)     run "$PYTHON" -m bt4rec.cli.run "${args[@]}" --max-users "${TEST_USERS:-10}" ;;
  main)     run "$PYTHON" -m bt4rec.cli.run "${args[@]}" --max-users "${MAX_USERS:-1000}" ;;
  *) echo "Unknown stage $STAGE (validate|prompts|test|main)" >&2; exit 2 ;;
esac
