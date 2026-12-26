import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf

from src.data import load_cache, make_eval_items
from src.evaluate import load_run
from src.postprocess import best_grasp, decode_maps
from src.splits import read_split


def stats(samples):
    return {
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
    }


def main():
    if not tf.config.list_physical_devices("GPU"):
        raise RuntimeError("This benchmark requires the L4 GPU.")
    results = Path("results")
    run = results / "rgbd_seed0"
    manifest = json.loads((results / "q0_frozen_manifest.json").read_text())
    with (run / "best.keras").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == manifest["runs"][0]["sha256"]["best.keras"]

    test_ids = read_split("iw_test")
    assert len(test_ids) == 89
    crops = make_eval_items(load_cache(), test_ids, "rgbd")
    inputs = [
        (item["id"], tf.convert_to_tensor(item["x"][None, ...])) for item in crops
    ]
    model, _ = load_run(run)

    @tf.function
    def forward(image):
        return model(image, training=False)

    def measure(image):
        start = perf_counter()
        output = forward(image)
        # Materializing the maps synchronizes the GPU before the clock is read.
        maps = [output[name].numpy()[0] for name in ("quality", "cos", "sin", "width")]
        model_done = perf_counter()
        best_grasp(*decode_maps(*maps))
        grasp_done = perf_counter()
        return (model_done - start) * 1000, (grasp_done - start) * 1000

    result = forward(inputs[0][1])
    if not all("GPU:0" in tensor.device for tensor in result.values()):
        raise RuntimeError("Model outputs were not produced on GPU:0.")
    warmup = 20
    repeats = 3
    for _, image in inputs[:warmup]:
        measure(image)

    rows = []
    for repeat in range(1, repeats + 1):
        for image_id, image in inputs:
            forward_ms, forward_and_decode_ms = measure(image)
            rows.append({"repeat": repeat, "image_id": image_id, "forward_ms": forward_ms,
                         "forward_and_decode_ms": forward_and_decode_ms})
    output = results / "l4_inference"
    output.mkdir(exist_ok=True)
    with (output / "samples.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "device": tf.config.experimental.get_device_details(
            tf.config.list_physical_devices("GPU")[0]
        ).get("device_name"),
        "tensorflow": tf.__version__, "checkpoint": str(run / "best.keras"),
        "checkpoint_sha256": digest, "input_shape": [1, 224, 224, 4],
        "split": "iw_test", "images": len(inputs), "warmup": warmup, "repeats": repeats,
        "samples": len(rows),
        "scope": "Preprocessed RGB-D tensor to synchronized CPU output maps; second timing adds top-1 decoding. Disk I/O, preprocessing, model loading, and metric scoring excluded.",
        "forward": stats([row["forward_ms"] for row in rows]),
        "forward_and_decode": stats([row["forward_and_decode_ms"] for row in rows]),
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
