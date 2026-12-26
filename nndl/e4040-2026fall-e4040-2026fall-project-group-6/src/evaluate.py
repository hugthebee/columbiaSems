from pathlib import Path

import yaml
from tensorflow import keras

from .metrics import grasp_matches
from .postprocess import best_grasp, decode_maps


def evaluate(model, examples):
    records = []
    for image_id, image, rectangles in examples:
        maps = model(image[None, ...], training=False)
        prediction = best_grasp(*decode_maps(
            maps["quality"][0], maps["cos"][0], maps["sin"][0], maps["width"][0]
        ))
        records.append({
            "image_id": image_id,
            "prediction": None if prediction is None else prediction.tolist(),
            "correct": grasp_matches(prediction, rectangles),
        })

    total = len(records)
    if not total:
        raise ValueError("Evaluation requires at least one labeled crop.")
    correct = sum(record["correct"] for record in records)
    return {"correct": correct, "total": total, "accuracy": correct / total, "records": records}


def evaluate_checkpoint(checkpoint, examples):
    model = keras.models.load_model(checkpoint, compile=False)
    return evaluate(model, examples)


def cornell_examples(items):
    return [
        (item["id"], item["x"], [rect.points[:, ::-1] for rect in item["rects"]])
        for item in items
    ]


def load_run(run_dir):
    run_dir = Path(run_dir)
    model = keras.models.load_model(run_dir / "best.keras", compile=False)
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    return model, config


def accuracy(model, items):
    "Return top-1 accuracy for records"
    return evaluate(model, cornell_examples(items))["accuracy"]
