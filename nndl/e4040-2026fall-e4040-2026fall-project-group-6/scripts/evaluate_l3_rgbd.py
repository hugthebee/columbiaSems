import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from src.augment import LIGHTING_CONDITIONS
from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split

RESULTS = Path("results")
OUTPUT = RESULTS / "l3_rgbd"
LABELS = ("Clean", "−0.30", "−0.15", "+0.15", "+0.30", "Soft shadow")
LIGHTING_SEED = 0


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plots(summary):
    positions = np.arange(len(summary))
    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    for group, label, color, offset in (
        ("q0", "Clean-trained Q0", "#2463a0", -0.08),
        ("lighting", "Lighting-trained", "#a94724", 0.08),
    ):
        axis.errorbar(positions + offset, [row[f"{group}_mean"] for row in summary],
                      yerr=[row[f"{group}_sd"] for row in summary], fmt="o", capsize=4,
                      color=color, label=label)
    axis.set(title="Cornell RGB-D grasp accuracy under lighting changes",
             ylabel="Top-1 accuracy", ylim=(0, 1), xticks=positions, xticklabels=LABELS)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, title="Mean ± sample SD across 3 seeds")
    figure.savefig(OUTPUT / "lighting_accuracy.png", dpi=175)
    plt.close(figure)

    changes = [100 * row["paired_mean_delta"] for row in summary]
    errors = [100 * row["paired_sd_delta"] for row in summary]
    figure, axis = plt.subplots(figsize=(9, 4.2), layout="constrained")
    axis.bar(positions, changes, yerr=errors, capsize=4,
             color=["#247665" if change >= 0 else "#a94724" for change in changes])
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set(title="Effect of lighting training on RGB-D grasp accuracy",
             ylabel="Paired change (percentage points)", xticks=positions, xticklabels=LABELS)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(OUTPUT / "lighting_paired_change.png", dpi=175)
    plt.close(figure)


def main():
    test_ids = read_split("iw_test")
    train_ids, val_ids = read_split("iw_train"), read_split("iw_val")
    assert len(test_ids) == len(set(test_ids)) == 89
    assert set(test_ids).isdisjoint(train_ids + val_ids)
    q0 = json.loads((RESULTS / "q0_summary.json").read_text())
    frozen = json.loads((RESULTS / "q0_frozen_manifest.json").read_text())
    q0_hashes = {row["run"]: row["sha256"]["best.keras"] for row in frozen["runs"]}
    l2_hashes = {}
    for name in ("l2_seed0.sha256", "l2_remaining.sha256"):
        for line in (RESULTS / name).read_text().splitlines():
            digest, path = line.split()
            if path.endswith("/best.keras"):
                l2_hashes[path.split("/")[0]] = digest

    entries = []
    for group, prefix, hashes in (("q0", "rgbd", q0_hashes), ("lighting", "rgbd_light", l2_hashes)):
        for seed in range(3):
            run = RESULTS / f"{prefix}_seed{seed}"
            with (run / "best.keras").open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == hashes[run.name]
            assert (run / "train_ids.txt").read_text().splitlines() == train_ids
            assert (run / "validation_ids.txt").read_text().splitlines() == val_ids
            entries.append((group, seed, run, hashes[run.name]))

    cache = load_cache()
    conditions = (None, *LIGHTING_CONDITIONS)
    examples = {
        condition: cornell_examples(make_eval_items(
            cache, test_ids, "rgbd", lighting_condition=condition, lighting_seed=LIGHTING_SEED,
        ))
        for condition in conditions
    }
    OUTPUT.mkdir(exist_ok=True)
    scores, predictions = [], []
    for group, seed, run, digest in entries:
        model, config = load_run(run)
        assert (config["modality"], config["seed"], config["split"], config["epochs"],
                config["batches_per_epoch"], config["batch_size"], config["learning_rate"]) == (
                    "rgbd", seed, "iw", 32, 89, 8, 0.001,
                )
        assert config["lighting"] == (group == "lighting") and not config["noise"]
        for condition in conditions:
            report = evaluate(model, examples[condition])
            assert [record["image_id"] for record in report["records"]] == test_ids
            if condition is None and group == "q0":
                assert report["correct"] == q0["runs"][seed]["correct"]
            key = {"group": group, "seed": seed, "condition": condition or "clean"}
            scores.append({**key, "correct": report["correct"], "total": report["total"],
                           "accuracy": report["accuracy"], "checkpoint_sha256": digest})
            predictions.extend({**key, **record} for record in report["records"])
            print(f"{run.name} · {key['condition']} · {report['correct']}/89", flush=True)
        del model

    index = {(row["group"], row["seed"], row["condition"]): row["accuracy"] for row in scores}
    summary = []
    for condition in (condition or "clean" for condition in conditions):
        baseline = [index["q0", seed, condition] for seed in range(3)]
        lighting = [index["lighting", seed, condition] for seed in range(3)]
        delta = [lit - clean for lit, clean in zip(lighting, baseline)]
        summary.append({"condition": condition, "q0_mean": mean(baseline), "q0_sd": stdev(baseline),
                        "lighting_mean": mean(lighting), "lighting_sd": stdev(lighting),
                        "paired_mean_delta": mean(delta), "paired_sd_delta": stdev(delta)})
    write_csv(OUTPUT / "per_seed.csv", scores)
    write_csv(OUTPUT / "summary.csv", summary)
    with (OUTPUT / "per_image.jsonl").open("w", encoding="utf-8") as stream:
        for record in predictions:
            stream.write(json.dumps(record) + "\n")
    (OUTPUT / "protocol.json").write_text(json.dumps({
        "split": "iw_test", "test_ids": test_ids, "lighting_seed": LIGHTING_SEED,
        "conditions": [condition or "clean" for condition in conditions],
        "criterion": "top-1, raster IoU > 0.25 and angle error < 30 degrees",
        "uncertainty": "sample standard deviation across three seeds",
    }, indent=2) + "\n")
    save_plots(summary)


if __name__ == "__main__":
    main()
