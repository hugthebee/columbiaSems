"""
Create the split files (README section 4.4). Run once; every model then uses the same files.

    python -m src.splits --seed 42

Writes to splits/:
    iw_train.txt / iw_val.txt / iw_test.txt   image-wise 80 / 10 / 10, shuffled with --seed
    paper_train.txt / paper_test.txt          "paper protocol" as in the official code [2]:
                                              the first 90 % of the sorted image list for training,
                                              the last 10 % for testing, no shuffling, no validation set
One image ID (e.g. 0100) per line.
"""
import argparse
import os

import numpy as np

from src.data import PROJECT_DIR, data_root, list_image_prefixes, image_id

SPLIT_DIR = os.path.join(PROJECT_DIR, "splits")


def make_splits(ids, seed=42):
    ids = sorted(ids)
    n = len(ids)
    perm = np.random.default_rng(seed).permutation(n)
    n_train, n_val = int(round(0.8 * n)), int(round(0.1 * n))
    iw = {"train": [ids[i] for i in perm[:n_train]],
          "val": [ids[i] for i in perm[n_train:n_train + n_val]],
          "test": [ids[i] for i in perm[n_train + n_val:]]}
    cut = int(np.floor(0.9 * n))  # same rule as the official code: split = floor(0.9 * len)
    paper = {"train": ids[:cut], "test": ids[cut:]}
    return iw, paper


def write_splits(seed=42, root=None):
    ids = [image_id(p) for p in list_image_prefixes(root or data_root())]
    iw, paper = make_splits(ids, seed)
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for prefix, split in (("iw", iw), ("paper", paper)):
        for name, lst in split.items():
            with open(os.path.join(SPLIT_DIR, f"{prefix}_{name}.txt"), "w") as f:
                f.write("\n".join(sorted(lst)) + "\n")
            print(f"{prefix}_{name}.txt: {len(lst)} images")
    assert not (set(iw["train"]) & set(iw["test"])) and not (set(iw["val"]) & set(iw["test"]))
    assert not (set(paper["train"]) & set(paper["test"]))


def read_split(name):
    """read_split('iw_train') -> list of image IDs."""
    with open(os.path.join(SPLIT_DIR, f"{name}.txt")) as f:
        return [ln.strip() for ln in f if ln.strip()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    write_splits(ap.parse_args().seed)
