"""Channel ablation for RGB-D models (Q4, README section 5.10): clean, depth set to 0, RGB set to 0.

Usage: python -m scripts.evaluate_ablation results/rgbd_seed0 results/rgbd_seed1 results/rgbd_seed2 ...
Inputs are normalised before ablation, so 0 means each image's mean depth / mean RGB value.
Writes <run>/test_ablation.json for each run and results/q4_ablation_summary.json.
"""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split

CONDITIONS = {"clean": None, "no_depth": [0], "no_rgb": [1, 2, 3]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="RGB-D run folders, e.g. results/rgbd_seed0")
    parser.add_argument("--summary", type=Path, default=Path("results/q4_ablation_summary.json"))
    args = parser.parse_args()

    cache = load_cache()
    test_ids = read_split("iw_test")
    assert len(test_ids) == len(set(test_ids)) == 89
    examples = {name: cornell_examples(make_eval_items(cache, test_ids, "rgbd", zero_channels=channels))
                for name, channels in CONDITIONS.items()}

    per_run = {}
    for run in args.runs:
        model, config = load_run(run)
        assert config["modality"] == "rgbd", f"{run.name} is not an RGB-D model"
        seen = ((run / "train_ids.txt").read_text(encoding="utf-8").split()
                + (run / "validation_ids.txt").read_text(encoding="utf-8").split())
        assert set(seen).isdisjoint(test_ids), f"{run.name} was trained or validated on test images"
        assert (run / "validation.json").exists(), f"{run.name} has no verified checkpoint reload"
        scores = {}
        for name in CONDITIONS:
            report = evaluate(model, examples[name])
            assert [record["image_id"] for record in report["records"]] == test_ids
            scores[name] = report
        (run / "test_ablation.json").write_text(json.dumps(
            {"run": run.name, "conditions": scores}, indent=2) + "\n", encoding="utf-8")
        per_run[run.name] = {name: scores[name]["accuracy"] for name in CONDITIONS}
        print(run.name + ": " + ", ".join(
            f"{name} {scores[name]['correct']}/{scores[name]['total']}" for name in CONDITIONS), flush=True)

    groups = {}
    for name, accuracies in per_run.items():
        groups.setdefault(name.rsplit("_seed", 1)[0], []).append(accuracies)
    summary = {"test_split": "iw_test", "zeroed_channels": CONDITIONS, "runs": per_run, "groups": {}}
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