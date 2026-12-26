"""Evaluate the fixed Q2 and Q4 suites using the verified team checkpoints."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import tensorflow as tf
from scripts.evaluate_ablation import CONDITIONS as ABLATION
from scripts.evaluate_l3_rgbd import plt, PercentFormatter
from scripts.evaluate_noise_tests import CONDITIONS as NOISE, NOISE_SEED, condition_items
from src import augment
from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, load_run
from src.metrics import grasp_matches
from src.postprocess import best_grasp, decode_maps
from src.splits import read_split

ROOT = Path("results")
OUT = ROOT / "q2_q4"


def evaluate_batch(forward, examples):
    records = []
    for start in range(0, len(examples), 8):
        block = examples[start:start + 8]
        output = forward(np.stack([image for _, image, _ in block]))
        maps = [output[name].numpy() for name in ("quality", "cos", "sin", "width")]
        for i, (image_id, _, rectangles) in enumerate(block):
            grasp = best_grasp(*decode_maps(*(head[i] for head in maps)))
            records.append({"image_id": image_id, "correct": grasp_matches(grasp, rectangles),
                            "prediction": None if grasp is None else grasp.tolist()})
    correct = sum(row["correct"] for row in records)
    return {"correct": correct, "total": len(records), "accuracy": correct / len(records), "records": records}


def groups(per_run, conditions):
    result = {}
    for run, values in per_run.items():
        result.setdefault(run.rsplit("_seed", 1)[0], []).append(values)
    return {
        name: {c: {"mean": mean(row[c] for row in rows),
                   "sample_std": stdev(row[c] for row in rows), "n_seeds": len(rows)}
               for c in conditions}
        for name, rows in result.items()
    }


def save_plots(q2, q4):
    figure, axes = plt.subplots(3, 3, figsize=(10.5, 8.2), sharex=True, sharey=True, layout="constrained")
    for i, modality in enumerate(("rgbd", "rgb", "depth")):
        for j, target in enumerate(augment.NOISE_TARGETS):
            axis = axes[i, j]
            conditions = ["clean"] + [f"{target}_s{s}" for s in augment.NOISE_SEVERITIES]
            for suffix, label, color in (("", "Clean-trained", "#2463a0"), ("_noise", "Noise-trained", "#a94724")):
                stats = q2[modality + suffix]
                axis.errorbar(range(4), [stats[c]["mean"] for c in conditions],
                              yerr=[stats[c]["sample_std"] for c in conditions], marker="o",
                              capsize=3, label=label, color=color)
            axis.set(ylim=(0, 1), xticks=range(4), xticklabels=["Clean", "Low", "Med.", "High"])
            axis.yaxis.set_major_formatter(PercentFormatter(1))
            axis.grid(axis="y", alpha=0.2)
            if i == 0:
                axis.set_title(f"{target.upper()} noise")
            if j == 0:
                axis.set_ylabel(f"{modality.upper()} accuracy")
    axes[0, 0].legend(frameon=False, fontsize=8)
    figure.suptitle("Q2 · Cornell noise robustness (mean ± sample SD, three seeds)")
    figure.savefig(OUT / "q2_noise_robustness.png", dpi=170)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.4, 4.5), layout="constrained")
    positions = np.arange(3)
    for group, offset, label, color in (
        ("rgbd", -0.18, "Clean-trained Q0", "#2463a0"),
        ("rgbd_noise", 0.18, "Noise-trained", "#a94724"),
    ):
        axis.bar(positions + offset, [q4[group][c]["mean"] for c in ABLATION],
                 yerr=[q4[group][c]["sample_std"] for c in ABLATION], width=0.34,
                 color=color, label=label, capsize=4)
    axis.set(title="Q4 · RGB-D channel ablation", ylabel="Top-1 grasp accuracy",
             ylim=(0, 1), xticks=positions, xticklabels=["Full RGB-D", "Depth zeroed", "RGB zeroed"])
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(OUT / "q4_channel_ablation.png", dpi=170)
    plt.close(figure)


def main():
    hashes = {}
    for name in ("e1_baselines.sha256", "c3_noise.sha256"):
        for line in (Path("cache") / name).read_text().splitlines():
            digest, relative = line.split()
            if relative.endswith("/best.keras"):
                hashes[relative.split("/")[0]] = digest
    q0 = json.loads((ROOT / "q0_frozen_manifest.json").read_text())
    hashes.update({r["run"]: r["sha256"]["best.keras"] for r in q0["runs"]})
    test_ids = read_split("iw_test")
    train_ids, val_ids = read_split("iw_train"), read_split("iw_val")
    assert len(test_ids) == len(set(test_ids)) == 89 and set(test_ids).isdisjoint(train_ids + val_ids)
    q0_expected = {r["run"]: r["correct"] for r in json.loads((ROOT / "q0_summary.json").read_text())["runs"]}
    OUT.mkdir(exist_ok=True)
    detail = OUT / "per_run"
    detail.mkdir(exist_ok=True)
    cache = load_cache()
    q2_runs, q4_runs = {}, {}
    for modality in ("rgbd", "rgb", "depth"):
        examples = {c: cornell_examples(condition_items(cache, test_ids, modality, c)) for c in NOISE}
        aliases = {c: "clean" if ((modality == "rgb" and c.startswith("depth_")) or
                                  (modality == "depth" and c.startswith("rgb_"))) else c for c in NOISE}
        for condition, alias in aliases.items():
            if condition != alias:
                for clean, other in zip(examples[alias], examples[condition], strict=True):
                    assert clean[0] == other[0] and np.array_equal(clean[1], other[1])
        ablation = {name: cornell_examples(make_eval_items(cache, test_ids, "rgbd", zero_channels=channels))
                    for name, channels in ABLATION.items() if name != "clean"} if modality == "rgbd" else {}
        for noise in (False, True):
            prefix = f"{modality}_noise" if noise else modality
            folder = (Path("cache/rachael_noise_import") if noise else
                      ROOT if modality == "rgbd" else Path("cache/rachael_import"))
            for seed in range(3):
                run = folder / f"{prefix}_seed{seed}"
                with (run / "best.keras").open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                assert digest == hashes[run.name]
                assert (run / "train_ids.txt").read_text().splitlines() == train_ids
                assert (run / "validation_ids.txt").read_text().splitlines() == val_ids
                val = json.loads((run / "validation.json").read_text())
                best = json.loads((run / "best.json").read_text())
                assert val["correct"] == best["validation_correct"] and val["total"] == 88
                report_path = detail / f"{run.name}.json"
                if report_path.is_file():
                    saved = json.loads(report_path.read_text())
                    assert saved["checkpoint_sha256"] == digest
                    assert set(saved["noise"]) == set(NOISE)
                    assert all([r["image_id"] for r in score["records"]] == test_ids
                               for score in saved["noise"].values())
                    q2_runs[run.name] = {c: r["accuracy"] for c, r in saved["noise"].items()}
                    if ablation:
                        assert set(saved["ablation"]) == set(ABLATION)
                        q4_runs[run.name] = {c: r["accuracy"] for c, r in saved["ablation"].items()}
                    print(f"Reused verified results for {run.name}", flush=True)
                    continue
                model, config = load_run(run)
                assert (config["modality"], config["seed"], config["split"], config["noise"], config["lighting"]) == (
                    modality, seed, "iw", noise, False)
                assert (config["epochs"], config["batches_per_epoch"], config["batch_size"], config["learning_rate"]) == (
                    32, 89, 8, 0.001)

                @tf.function(reduce_retracing=True)
                def forward(images):
                    return model(images, training=False)

                reports = {}
                for c in NOISE:
                    reports[c] = reports["clean"] if aliases[c] != c else evaluate_batch(forward, examples[c])
                    assert [row["image_id"] for row in reports[c]["records"]] == test_ids
                    print(run.name, c, f"{reports[c]['correct']}/89", flush=True)
                if run.name in q0_expected:
                    assert reports["clean"]["correct"] == q0_expected[run.name]
                q2_runs[run.name] = {c: r["accuracy"] for c, r in reports.items()}
                payload = {"run": run.name, "checkpoint_sha256": digest, "noise": reports}
                if ablation:
                    ablated = {"clean": reports["clean"]}
                    for name, condition in ablation.items():
                        ablated[name] = evaluate_batch(forward, condition)
                        print(run.name, name, f"{ablated[name]['correct']}/89", flush=True)
                    payload["ablation"] = ablated
                    q4_runs[run.name] = {c: r["accuracy"] for c, r in ablated.items()}
                temporary = report_path.with_suffix(".tmp")
                temporary.write_text(json.dumps(payload) + "\n")
                temporary.replace(report_path)
                del model, forward

    q2, q4 = groups(q2_runs, NOISE), groups(q4_runs, ABLATION)
    for name, payload in (
        ("c3_noise_test_summary.json", {"noise_seed": NOISE_SEED, "test_split": "iw_test",
            "severities": {s: augment.severity_description(s) for s in augment.NOISE_SEVERITIES},
            "runs": q2_runs, "groups": q2}),
        ("q4_ablation_summary.json", {"test_split": "iw_test", "zeroed_channels": ABLATION,
            "runs": q4_runs, "groups": q4}),
    ):
        (OUT / name).write_text(json.dumps(payload, indent=2) + "\n")
    save_plots(q2, q4)


if __name__ == "__main__":
    main()
