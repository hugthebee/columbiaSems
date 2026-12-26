"""Score imported clean RGB and depth checkpoints on the fixed L3 suite."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scripts.evaluate_l3_rgbd import (
    LABELS, LIGHTING_SEED, PercentFormatter, plt, write_csv,
)
from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split

RESULTS = Path("results")
INPUT = Path("cache/rachael_import")
OUTPUT = RESULTS / "l3_controls"


def main():
    protocol = json.loads((RESULTS / "l3_rgbd/protocol.json").read_text())
    ids = read_split("iw_test")
    assert ids == protocol["test_ids"] and len(ids) == len(set(ids)) == 89
    assert protocol["lighting_seed"] == LIGHTING_SEED
    conditions = protocol["conditions"]
    hashes = dict(line.split()[::-1] for line in (INPUT / "e1_baselines.sha256").read_text().splitlines())
    with (RESULTS / "l3_rgb/per_seed.csv").open() as stream:
        lighting = {(int(row["seed"]), row["condition"]): float(row["accuracy"])
                    for row in csv.DictReader(stream)}

    cache = load_cache()
    scores, predictions = [], []
    for modality in ("rgb", "depth"):
        examples = {condition: cornell_examples(make_eval_items(
            cache, ids, modality, lighting_condition=None if condition == "clean" else condition,
            lighting_seed=LIGHTING_SEED,
        )) for condition in conditions}
        if modality == "depth":
            for condition in conditions[1:]:
                for clean, perturbed in zip(examples["clean"], examples[condition], strict=True):
                    assert clean[0] == perturbed[0]
                    np.testing.assert_array_equal(clean[1], perturbed[1])
                    np.testing.assert_array_equal(clean[2], perturbed[2])
        print(f"{modality}: prepared six fixed conditions", flush=True)

        for seed in range(3):
            run = INPUT / f"{modality}_seed{seed}"
            with (run / "best.keras").open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            assert digest == hashes[f"{run.name}/best.keras"]
            for artifact, split in (("train_ids.txt", "iw_train"), ("validation_ids.txt", "iw_val")):
                assert (run / artifact).read_text().splitlines() == read_split(split)
                assert set(read_split(split)).isdisjoint(ids)
            model, config = load_run(run)
            assert (config["modality"], config["seed"], config["split"], config["epochs"],
                    config["batches_per_epoch"], config["batch_size"], config["learning_rate"]) == (
                        modality, seed, "iw", 32, 89, 8, 0.001,
                    )
            assert not config["lighting"] and not config["noise"]
            for condition in conditions:
                if modality == "rgb" or condition == "clean":
                    report = evaluate(model, examples[condition])
                    assert [record["image_id"] for record in report["records"]] == ids
                # All six depth tensors and labels were checked byte-for-byte above.
                key = {"modality": modality, "seed": seed, "condition": condition}
                scores.append({**key, "correct": report["correct"], "total": report["total"],
                               "accuracy": report["accuracy"], "checkpoint_sha256": digest})
                predictions.extend({**key, **record} for record in report["records"])
                print(f"{run.name} {condition} {report['correct']}/89", flush=True)
            del model

    index = {(r["modality"], r["seed"], r["condition"]): r["accuracy"] for r in scores}
    summary = []
    for condition in conditions:
        rgb = [index["rgb", seed, condition] for seed in range(3)]
        lit = [lighting[seed, condition] for seed in range(3)]
        depth = [index["depth", seed, condition] for seed in range(3)]
        deltas = [b - a for a, b in zip(rgb, lit, strict=True)]
        summary.append({"condition": condition, "rgb_clean_mean": mean(rgb), "rgb_clean_sd": stdev(rgb),
                        "rgb_light_mean": mean(lit), "rgb_light_sd": stdev(lit),
                        "rgb_paired_delta": mean(deltas), "rgb_paired_sd": stdev(deltas),
                        "depth_mean": mean(depth), "depth_sd": stdev(depth)})

    OUTPUT.mkdir(exist_ok=True)
    write_csv(OUTPUT / "per_seed.csv", scores)
    write_csv(OUTPUT / "summary.csv", summary)
    with (OUTPUT / "per_image.jsonl").open("w") as stream:
        for record in predictions:
            stream.write(json.dumps(record) + "\n")
    (OUTPUT / "protocol.json").write_text(json.dumps(dict(protocol,
        depth_control="All six depth inputs and labels were identical. Predictions were computed once per seed and reused."
    ), indent=2) + "\n")

    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    positions = np.arange(len(summary))
    for prefix, label, color, offset in (
        ("rgb_clean", "Clean-trained RGB", "#2463a0", -0.09),
        ("rgb_light", "Lighting-trained RGB", "#a94724", 0),
        ("depth", "Clean-trained depth control", "#247665", 0.09),
    ):
        axis.errorbar(positions + offset, [r[f"{prefix}_mean"] for r in summary],
                      yerr=[r[f"{prefix}_sd"] for r in summary], fmt="o", capsize=4,
                      color=color, label=label)
    axis.set(title="Cornell RGB-only lighting comparison and depth control",
             ylabel="Top-1 accuracy", ylim=(0, 1), xticks=positions, xticklabels=LABELS)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False, title="Mean ± sample SD across 3 seeds")
    figure.savefig(OUTPUT / "lighting_accuracy.png", dpi=175)
    plt.close(figure)


if __name__ == "__main__":
    main()
