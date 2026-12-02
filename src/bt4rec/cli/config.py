"""Print the dataset presets as shell variables for scripts/*.sh.

    eval "$(python -m bt4rec.cli.config CDs)"   # -> DS, HIST, EVAL_FILE, CAND_FILE, HOW_DIR_DEFAULT, ...

Also the behaviour memory / tree kind of the dataset (HOW_KIND v2|books, TREE_KIND score|how, TREE_DIR_DEFAULT)
and the V1 Tree hyper-parameters of configs/tree.yaml as TREECFG_<KEY> (used when TREE_KIND=how).
"""
from __future__ import annotations

import argparse
import shlex

from bt4rec.config import CONFIG_ROOT, _load_yaml, how_dir, how_kind, load_dataset_config, tree_kind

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
    lines += [f"HOW_KIND={shlex.quote(how_kind(cfg))}", f"HOW_DIR_DEFAULT={shlex.quote(how_dir(cfg))}",
              f"TREE_KIND={shlex.quote(tree_kind(cfg))}",
              f"TREE_DIR_DEFAULT={shlex.quote(str(cfg.get('tree_dir') or 'trees/' + str(cfg['dataset'])))}"]
    tree_yaml = CONFIG_ROOT / "tree.yaml"
    if tree_yaml.is_file():
        lines += [f"TREECFG_{k.upper()}={shlex.quote(str(v).lower() if isinstance(v, bool) else str(v))}"
                  for k, v in _load_yaml(tree_yaml).items()]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
