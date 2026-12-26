import argparse
import json
from pathlib import Path
from random import Random

import yaml
from tensorflow import keras

from .evaluate import cornell_examples, evaluate, evaluate_checkpoint
from .model import build_grconvnet, compile_grconvnet


class ValidationCheckpoint(keras.callbacks.Callback):
    def __init__(self, examples, output_dir):
        super().__init__()
        self.examples = examples
        self.output_dir = output_dir
        self.best = None
        self.checkpoint = output_dir / "best.keras"

    def on_epoch_end(self, epoch, logs=None):
        score = evaluate(self.model, self.examples)
        accuracy = score["accuracy"]
        logs["val_grasp_accuracy"] = accuracy
        entry = {
            "epoch": epoch + 1,
            "optimizer_steps": int(self.model.optimizer.iterations.numpy()),
            "validation_correct": score["correct"],
            "validation_total": score["total"],
            **{name: float(value) for name, value in logs.items()},
        }
        if self.best is None or accuracy > self.best["val_grasp_accuracy"]:
            self.model.save(self.checkpoint)
            self.best = entry
            (self.output_dir / "best.json").write_text(
                json.dumps(entry, indent=2) + "\n", encoding="utf-8"
            )
        with (self.output_dir / "epochs.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(entry) + "\n")


def train(
    training_data,
    validation_examples,
    output_dir,
    *,
    epochs,
    seed=0,
    input_channels=4,
    learning_rate=1e-3,
    steps_per_epoch=None,
    model_builder=build_grconvnet,
    verbose=1,
):
    if epochs < 1:
        raise ValueError("Training requires at least one epoch.")
    if iter(validation_examples) is validation_examples:
        raise ValueError("Validation examples must be re-iterable across epochs.")

    keras.utils.set_random_seed(seed)
    model = model_builder(input_channels)
    compile_grconvnet(model, learning_rate)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {
        "epochs": epochs,
        "seed": seed,
        "input_channels": input_channels,
        "learning_rate": learning_rate,
        "steps_per_epoch": steps_per_epoch,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    callback = ValidationCheckpoint(validation_examples, output_dir)
    model.fit(
        training_data,
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        shuffle=False,
        callbacks=[callback],
        verbose=verbose,
    )
    return callback.checkpoint


def main():
    from .data import MODALITY_CHANNELS, load_cache, make_eval_items, make_train_dataset
    from .splits import read_split

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--output-dir", type=Path)
    for option in ("epochs", "batches-per-epoch", "batch-size", "train-limit", "val-limit"):
        parser.add_argument(f"--{option}", type=int)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["seed"] = args.seed
    for key in ("epochs", "batches_per_epoch", "batch_size", "train_limit", "val_limit"):
        value = getattr(args, key)
        if value is not None:
            if value < 1:
                parser.error(f"--{key.replace('_', '-')} must be positive")
            config[key] = value

    split = config["split"]
    if split not in ("iw", "ow", "paper"):
        parser.error(f"Unknown split: {split}")
    val_split = "paper_test" if split == "paper" else f"{split}_val"
    train_ids = read_split(f"{split}_train")
    val_ids = read_split(val_split)
    if "train_limit" in config:
        train_ids = sorted(Random(42).sample(train_ids, min(config["train_limit"], len(train_ids))))
    if "val_limit" in config:
        val_ids = sorted(Random(42).sample(val_ids, min(config["val_limit"], len(val_ids))))
    if (
        not train_ids
        or not val_ids
        or not set(train_ids).isdisjoint(val_ids)
        or len(train_ids) < config["batch_size"]
    ):
        parser.error("Use disjoint nonempty partitions with at least one full training batch.")

    modality = config["modality"]
    output_dir = args.output_dir or Path("results") / f"{config['name']}_seed{args.seed}"
    config["validation_split"] = val_split
    cache = load_cache()
    training_data = make_train_dataset(
        cache, train_ids, modality, batch_size=config["batch_size"],
        noise=config["noise"], lighting=config["lighting"], seed=args.seed,
    )
    validation = cornell_examples(make_eval_items(cache, val_ids, modality))
    checkpoint = train(
        training_data, validation, output_dir, epochs=config["epochs"],
        seed=args.seed, input_channels=len(MODALITY_CHANNELS[modality]),
        learning_rate=config["learning_rate"], steps_per_epoch=config["batches_per_epoch"],
        verbose=2,
    )
    (output_dir / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    for name, ids in (("train_ids", train_ids), ("validation_ids", val_ids)):
        (output_dir / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    reloaded = evaluate_checkpoint(checkpoint, validation)
    best = json.loads((output_dir / "best.json").read_text(encoding="utf-8"))
    if (reloaded["correct"], reloaded["total"]) != (
        best["validation_correct"], best["validation_total"]
    ):
        raise RuntimeError("Reloaded checkpoint did not reproduce its validation score.")
    (output_dir / "validation.json").write_text(
        json.dumps(reloaded, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Reload verified: {reloaded['correct']}/{reloaded['total']} ({reloaded['accuracy']:.1%})")


if __name__ == "__main__":
    main()
