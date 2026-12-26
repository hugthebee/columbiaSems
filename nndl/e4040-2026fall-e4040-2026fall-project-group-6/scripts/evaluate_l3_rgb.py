import hashlib
import json
from statistics import mean, stdev

from scripts.evaluate_l3_rgbd import (
    LABELS, LIGHTING_CONDITIONS, LIGHTING_SEED, RESULTS, plt, PercentFormatter, write_csv,
)
from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split


def main():
    output = RESULTS / "l3_rgb"
    protocol = json.loads((RESULTS / "l3_rgbd/protocol.json").read_text())
    test_ids = read_split("iw_test")
    train_ids, val_ids = read_split("iw_train"), read_split("iw_val")
    conditions = (None, *LIGHTING_CONDITIONS)
    assert protocol["test_ids"] == test_ids and len(test_ids) == len(set(test_ids)) == 89
    assert protocol["lighting_seed"] == LIGHTING_SEED
    assert protocol["conditions"] == [condition or "clean" for condition in conditions]
    assert set(test_ids).isdisjoint(train_ids + val_ids)

    hashes = {}
    for name in ("l2_seed0.sha256", "l2_remaining.sha256"):
        for line in (RESULTS / name).read_text().splitlines():
            digest, path = line.split()
            hashes[path] = digest

    cache = load_cache()
    examples = {
        condition: cornell_examples(make_eval_items(
            cache, test_ids, "rgb", lighting_condition=condition, lighting_seed=LIGHTING_SEED,
        ))
        for condition in conditions
    }
    output.mkdir(exist_ok=True)
    scores, predictions = [], []
    for seed in range(3):
        run = RESULTS / f"rgb_light_seed{seed}"
        with (run / "best.keras").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == hashes[f"{run.name}/best.keras"]
        assert (run / "train_ids.txt").read_text().splitlines() == train_ids
        assert (run / "validation_ids.txt").read_text().splitlines() == val_ids
        model, config = load_run(run)
        assert (config["modality"], config["seed"], config["split"], config["epochs"],
                config["batches_per_epoch"], config["batch_size"], config["learning_rate"]) == (
                    "rgb", seed, "iw", 32, 89, 8, 0.001,
                )
        assert config["lighting"] and not config["noise"]
        for condition in conditions:
            report = evaluate(model, examples[condition])
            assert [record["image_id"] for record in report["records"]] == test_ids
            key = {"group": "lighting", "seed": seed, "condition": condition or "clean"}
            scores.append({**key, "correct": report["correct"], "total": report["total"],
                           "accuracy": report["accuracy"], "checkpoint_sha256": digest})
            predictions.extend({**key, **record} for record in report["records"])
            print(f"{run.name} · {key['condition']} · {report['correct']}/89", flush=True)
        del model

    summary = []
    for condition in protocol["conditions"]:
        values = [row["accuracy"] for row in scores if row["condition"] == condition]
        summary.append({"condition": condition, "lighting_mean": mean(values), "lighting_sd": stdev(values)})
    write_csv(output / "per_seed.csv", scores)
    write_csv(output / "summary.csv", summary)
    with (output / "per_image.jsonl").open("w", encoding="utf-8") as stream:
        for record in predictions:
            stream.write(json.dumps(record) + "\n")
    (output / "protocol.json").write_text(json.dumps({**protocol, "modality": "rgb",
        "groups_scored": ["lighting"], "missing_groups": ["clean_rgb", "clean_depth"]}, indent=2) + "\n")

    figure, axis = plt.subplots(figsize=(9, 4.6), layout="constrained")
    positions = range(len(summary))
    axis.errorbar(positions, [row["lighting_mean"] for row in summary],
                  yerr=[row["lighting_sd"] for row in summary], fmt="o", capsize=4,
                  color="#a94724", label="Lighting-trained RGB-only (mean ± sample SD)")
    axis.set(title="Cornell RGB-only grasp accuracy under lighting changes",
             ylabel="Top-1 accuracy", ylim=(0, 1), xticks=list(positions), xticklabels=LABELS)
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    figure.savefig(output / "lighting_accuracy.png", dpi=175)
    plt.close(figure)


if __name__ == "__main__":
    main()
