"""Print the dataset presets as shell variables for scripts/*.sh.

    eval "$(python -m bt4rec.cli.config CDs)"   # -> DS, HIST, EVAL_FILE, CAND_FILE, HOW2_DIR_DEFAULT, ...
"""
from __future__ import annotations

import argparse
import shlex

from bt4rec.config import load_dataset_config

DATASET_VARS = {
    "DS": "dataset", "HIST": "history_size", "WINDOW": "window_size",
    "PROTOCOL_DIR": "protocol_dir", "EVAL_FILE": "eval_users", "TRAIN_IDS_DEFAULT": "train_users",
    "CAND_FILE": "candidate_file", "HOW2_DIR_DEFAULT": "how_v2_dir",
}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset")
    a = p.parse_args(argv)
    cfg = load_dataset_config(a.dataset)
    lines = [f"{var}={shlex.quote(str(cfg[key]))}" for var, key in DATASET_VARS.items() if key in cfg]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
