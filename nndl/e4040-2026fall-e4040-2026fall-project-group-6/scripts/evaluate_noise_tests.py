"""Score runs on the clean iw_test set and the fixed C3 noisy test sets (E5, README section 5.10).

Usage: python -m scripts.evaluate_noise_tests results/rgbd_seed0 results/rgbd_noise_seed0 ...
Every model sees identical corrupted images: the noise for each image depends only on
(NOISE_SEED, target, severity, Cornell image ID), never on run order or modality.
Writes <run>/test_noise.json for each run and results/c3_noise_test_summary.json.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from src import augment
from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split

NOISE_SEED = 4040
CONDITIONS = ["clean"] + [f"{target}_s{severity}" for target in augment.NOISE_TARGETS
                          for severity in augment.NOISE_SEVERITIES]


def make_perturb(cache, target, severity):
    target_index = augment.NOISE_TARGETS.index(target)

    def perturb(x, n):
        seed = np.random.SeedSequence([NOISE_SEED, target_index, severity, int(cache["ids"][n])])
        return augment.fixed_sensor_noise(x, target, severity, seed)

    return perturb


def condition_items(cache, ids, modality, condition):
    if condition == "clean":
        return make_eval_items(cache, ids, modality)
    target, severity = condition.rsplit("_s", 1)
    return make_eval_items(cache, ids, modality, perturb=make_perturb(cache, target, int(severity)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="run folders, e.g. results/rgbd_noise_seed0")
    parser.add_argument("--summary", type=Path, default=Path("results/c3_noise_test_summary.json"))
    args = parser.parse_args()

    cache = load_cache()
    test_ids = read_split("iw_test")
    assert len(test_ids) == len(set(test_ids)) == 89

    per_run = {}
    for run in args.runs:
        model, config = load_run(run)
        seen = ((run / "train_ids.txt").read_text(encoding="utf-8").split()
                + (run / "validation_ids.txt").read_text(encoding="utf-8").split())
        assert set(seen).isdisjoint(test_ids), f"{run.name} was trained or validated on test images"
        assert (run / "validation.json").exists(), f"{run.name} has no verified checkpoint reload"
        scores = {}
        for condition in CONDITIONS:
            report = evaluate(model, cornell_examples(condition_items(cache, test_ids, config["modality"], condition)))
            assert [record["image_id"] for record in report["records"]] == test_ids
            scores[condition] = report
        (run / "test_noise.json").write_text(json.dumps({
            "run": run.name, "modality": config["modality"], "noise_seed": NOISE_SEED,
            "conditions": scores,
        }, indent=2) + "\n", encoding="utf-8")
        per_run[run.name] = {c: scores[c]["accuracy"] for c in CONDITIONS}
        print(run.name + ": " + ", ".join(
            f"{c} {scores[c]['correct']}/{scores[c]['total']}" for c in CONDITIONS), flush=True)

    groups = {}
    for name, accuracies in per_run.items():
        groups.setdefault(name.rsplit("_seed", 1)[0], []).append(accuracies)
    summary = {"noise_seed": NOISE_SEED, "test_split": "iw_test",
               "severities": {s: augment.severity_description(s) for s in augment.NOISE_SEVERITIES},
               "runs": per_run, "groups": {}}
    for group, rows in groups.items():
        summary["groups"][group] = {
            c: {"mean": mean(r[c] for r in rows),
                "sample_std": stdev(r[c] for r in rows) if len(rows) > 1 else None,
                "n_seeds": len(rows)}
            for c in CONDITIONS
        }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n" + "model".ljust(14) + "".join(c.rjust(10) for c in CONDITIONS))
    for group, stats in summary["groups"].items():
        print(group.ljust(14) + "".join(f"{100 * stats[c]['mean']:9.1f}%" for c in CONDITIONS))
    print(f"\nWrote {args.summary}")


if __name__ == "__main__":
    main()