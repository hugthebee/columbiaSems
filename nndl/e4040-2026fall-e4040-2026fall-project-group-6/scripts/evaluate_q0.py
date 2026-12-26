import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import yaml

from src.data import load_cache, make_eval_items
from src.evaluate import cornell_examples, evaluate, load_run
from src.splits import read_split

train_ids = read_split("iw_train")
val_ids = read_split("iw_val")
assert len(train_ids) == 708 and len(val_ids) == 88
scores = []
for seed in (0, 1, 2):
    run = Path(f"results/rgbd_seed{seed}")
    config = yaml.safe_load((run / "config.yaml").read_text())
    assert config["seed"] == seed and config["split"] == "iw" and config["modality"] == "rgbd"
    assert not config["noise"] and not config["lighting"]
    assert "train_limit" not in config and "val_limit" not in config
    assert (config["epochs"], config["batches_per_epoch"], config["batch_size"],
            config["learning_rate"]) == (32, 89, 8, 0.001)
    assert (run / "train_ids.txt").read_text().splitlines() == train_ids
    assert (run / "validation_ids.txt").read_text().splitlines() == val_ids
    history = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    assert len(history) == 32 and history[-1]["optimizer_steps"] == 2848
    best = json.loads((run / "best.json").read_text())
    assert best == max(history, key=lambda row: row["val_grasp_accuracy"])
    restored = json.loads((run / "validation.json").read_text())
    assert (restored["correct"], restored["total"]) == (best["validation_correct"], 88)
    assert [record["image_id"] for record in restored["records"]] == val_ids
    hashes = {}
    for name in ("best.keras", "config.yaml", "best.json", "train_ids.txt", "validation_ids.txt"):
        with (run / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    scores.append({"seed": seed, "run": run.name, "config": config, "sha256": hashes,
                   "best_epoch": best["epoch"], "validation_correct": restored["correct"],
                   "validation_total": restored["total"]})

Path("results/q0_frozen_manifest.json").write_text(json.dumps({"runs": scores}, indent=2) + "\n")
print("Frozen three validation-selected checkpoints with SHA-256 hashes.", flush=True)
test_ids = read_split("iw_test")
assert len(test_ids) == len(set(test_ids)) == 89
assert set(test_ids).isdisjoint(train_ids + val_ids)
examples = cornell_examples(make_eval_items(load_cache(), test_ids, "rgbd"))
for row in scores:
    run = Path("results") / row["run"]
    with (run / "best.keras").open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]["best.keras"]
    model, _ = load_run(run)
    report = evaluate(model, examples)
    assert [record["image_id"] for record in report["records"]] == test_ids
    (run / "test_clean.json").write_text(json.dumps(report, indent=2) + "\n")
    row.update({key: report[key] for key in ("correct", "total", "accuracy")})
    print(f"Seed {row['seed']}: {row['correct']}/{row['total']} ({row['accuracy']:.1%})", flush=True)
values = [row["accuracy"] for row in scores]
summary = {"runs": scores, "mean_accuracy": mean(values), "sample_std_accuracy": stdev(values)}
Path("results/q0_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(f"Q0 test accuracy: {mean(values):.2%} ± {stdev(values):.2%}", flush=True)
