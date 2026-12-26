"""Summarise the clean RGB-only and depth-only baselines (E1): validation scores, losses, curves, hashes.

Usage: python -m scripts.summarize_baselines
Reads results/{rgb,depth}_seed{0,1,2}/ and writes
  <run>/training_curves.png, results/e1_validation_summary.json, results/e1_baselines.sha256
"""
import hashlib
import json
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = [f"{modality}_seed{seed}" for modality in ("rgb", "depth") for seed in (0, 1, 2)]


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plot_curves(run, history):
    epochs = [row["epoch"] for row in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(epochs, [row["loss"] for row in history])
    ax_loss.set(xlabel="epoch", ylabel="training loss (Huber)", title=f"{run.name}: loss")
    ax_acc.plot(epochs, [row["val_grasp_accuracy"] for row in history])
    ax_acc.set(xlabel="epoch", ylabel="iw_val grasp accuracy", title=f"{run.name}: validation", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(run / "training_curves.png", dpi=120)
    plt.close(fig)


rows, hash_lines = [], []
for name in RUNS:
    run = Path("results") / name
    config = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert not config["noise"] and not config["lighting"], f"{name} is not a clean run"
    assert (config["epochs"], config["batches_per_epoch"], config["batch_size"],
            config["learning_rate"]) == (32, 89, 8, 0.001), f"{name} used a different budget"
    history = [json.loads(line) for line in (run / "epochs.jsonl").read_text().splitlines()]
    assert len(history) == 32 and history[-1]["optimizer_steps"] == 2848, f"{name} did not finish"
    assert (run / "validation.json").exists(), f"{name} has no verified checkpoint reload"
    best = json.loads((run / "best.json").read_text(encoding="utf-8"))
    plot_curves(run, history)
    rows.append({
        "run": name, "modality": config["modality"], "seed": config["seed"],
        "best_epoch": best["epoch"],
        "validation_correct": best["validation_correct"],
        "validation_total": best["validation_total"],
        "validation_accuracy": best["val_grasp_accuracy"],
        "first_loss": history[0]["loss"], "final_loss": history[-1]["loss"],
        "checkpoint_sha256": sha256(run / "best.keras"),
        "training_curves_sha256": sha256(run / "training_curves.png"),
    })
    hash_lines += [f"{rows[-1]['checkpoint_sha256']}  {name}/best.keras",
                   f"{rows[-1]['training_curves_sha256']}  {name}/training_curves.png"]
    print(f"{name}: best epoch {best['epoch']}, val {best['validation_correct']}/{best['validation_total']}")

Path("results/e1_validation_summary.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
Path("results/e1_baselines.sha256").write_text("\n".join(hash_lines) + "\n", encoding="utf-8")
print("Wrote results/e1_validation_summary.json and results/e1_baselines.sha256")