import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from src.data import load_cache, make_eval_items
from src.evaluate import load_run
from src.metrics import grasp_matches, rectangle_iou
from src.postprocess import best_grasp, decode_maps
from src.splits import read_split

RESULTS = Path("results")
OUTPUT = RESULTS / "q0_figures"
ANNOTATION_COLOR = "#4be874"
PREDICTION_COLOR = "#f037b7"


def rectangle_angle(corners):
    dx, dy = corners[1] - corners[0]
    return math.atan2(-dy, dx)


def describe(prediction, rectangles):
    if prediction is None:
        return "No grasp decoded", None, None
    ious = [rectangle_iou(prediction, rect) for rect in rectangles]
    index = int(np.argmax(ious))
    iou = ious[index]
    delta = rectangle_angle(prediction) - rectangle_angle(rectangles[index])
    angle = math.degrees(abs(math.remainder(delta, math.pi)))
    if grasp_matches(prediction, rectangles):
        label = "Match"
    elif iou > 0.25:
        label = "Angle fails"
    elif angle < 30:
        label = "IoU fails"
    else:
        label = "IoU and angle fail"
    return label, iou, angle


def overlay(axis, rgb, rectangles, prediction):
    axis.imshow(rgb)
    for points in rectangles:
        closed = np.vstack((points, points[0]))
        axis.plot(*closed.T, color=ANNOTATION_COLOR, linewidth=0.9)
    if prediction is not None:
        closed = np.vstack((prediction, prediction[0]))
        axis.plot(*closed.T, color=PREDICTION_COLOR, linewidth=2)
    axis.set(xlim=(-0.5, 223.5), ylim=(223.5, -0.5))
    axis.axis("off")


def show_example(axis, example):
    overlay(axis, example["rgb"], example["rectangles"], example["prediction"])
    meta = example["metadata"]
    detail = meta["category"]
    if meta["best_iou"] is not None:
        detail += f" · IoU {meta['best_iou']:.2f}, angle {meta['angle_error_degrees']:.1f}°"
    axis.set_title(f"Seed {meta['seed']} · {meta['image_id']}\n{detail}", fontsize=9)


def legend(figure):
    handles = [
        Line2D([0], [0], color=ANNOTATION_COLOR, label="Positive Cornell annotations"),
        Line2D([0], [0], color=PREDICTION_COLOR, label="Top-1 predicted grasp"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)


def examples_for_seed(seed, frozen, cache, index, test_ids, used_ids):
    run = RESULTS / f"rgbd_seed{seed}"
    with (run / "best.keras").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == frozen["sha256"]["best.keras"]
    records = json.loads((run / "test_clean.json").read_text())["records"]
    assert [record["image_id"] for record in records] == test_ids
    assert sum(record["correct"] for record in records) == frozen["correct"]
    items = make_eval_items(cache, test_ids, "rgbd")

    candidates = {}
    for item, record in zip(items, records, strict=True):
        prediction = record["prediction"]
        prediction = None if prediction is None else np.asarray(prediction)
        rectangles = [rect.points[:, ::-1] for rect in item["rects"]]
        category, iou, angle = describe(prediction, rectangles)
        candidate = {
            "rgb": cache["rgb"][index[item["id"]]], "image": item["x"],
            "rectangles": rectangles, "prediction": prediction,
            "metadata": {"seed": seed, "image_id": item["id"], "correct": record["correct"],
                         "category": category, "best_iou": iou, "angle_error_degrees": angle,
                         "checkpoint_sha256": digest},
        }
        candidates.setdefault(category, []).append(candidate)
    # Select the first success and two distinct failure types when available.
    def select(candidates):
        example = next(
            (candidate for candidate in candidates
             if candidate["metadata"]["image_id"] not in used_ids),
            candidates[0],
        )
        used_ids.add(example["metadata"]["image_id"])
        return example

    misses = [examples for category, examples in candidates.items() if category != "Match"]
    selected = [select(candidates["Match"]), select(misses[0])]
    selected.append(select(misses[1] if len(misses) > 1 else misses[0][1:]))
    model, _ = load_run(run)
    for example in selected:
        output = model(example["image"][None, ...], training=False)
        maps = decode_maps(*(output[name][0] for name in ("quality", "cos", "sin", "width")))
        prediction = best_grasp(*maps)
        if example["prediction"] is None:
            assert prediction is None
        else:
            np.testing.assert_allclose(prediction, example["prediction"], atol=0.01, rtol=0)
        assert grasp_matches(prediction, example["rectangles"]) == example["metadata"]["correct"]
        example["maps"] = maps
    return selected


def main():
    summary = json.loads((RESULTS / "q0_summary.json").read_text())
    test_ids = read_split("iw_test")
    cache = load_cache()
    index = {image_id: n for n, image_id in enumerate(cache["ids"])}
    used_ids = set()
    samples = [examples_for_seed(seed, row, cache, index, test_ids, used_ids)
               for seed, row in enumerate(summary["runs"])]
    OUTPUT.mkdir(exist_ok=True)

    figure, axes = plt.subplots(1, 3, figsize=(9, 3.6), layout="constrained")
    figure.suptitle("Q0 RGB-D · successful top-1 grasps on held-out Cornell crops")
    for axis, seed_examples in zip(axes, samples, strict=True):
        show_example(axis, seed_examples[0])
    legend(figure)
    figure.savefig(OUTPUT / "q0_grasp_overlays.png", dpi=175)
    plt.close(figure)

    figure, axes = plt.subplots(3, 4, figsize=(11, 8), layout="constrained")
    figure.suptitle("Q0 RGB-D · decoded output maps for three successful grasps")
    map_specs = (
        ("Quality score", "viridis", 0, 1),
        ("Angle (degrees)", "twilight", -90, 90),
        ("Opening (pixels)", "magma", 0, 112),
    )
    for row, seed_examples in zip(axes, samples, strict=True):
        example = seed_examples[0]
        show_example(row[0], example)
        quality, angle, width = example["maps"]
        for axis, values, spec in zip(row[1:], (quality, np.degrees(angle), width), map_specs, strict=True):
            title, color, lower, upper = spec
            rendered = axis.imshow(values, cmap=color, vmin=lower, vmax=upper)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
            figure.colorbar(rendered, ax=axis, shrink=0.75, extend="both" if title != "Angle (degrees)" else "neither")
    legend(figure)
    figure.savefig(OUTPUT / "q0_output_maps.png", dpi=175)
    plt.close(figure)

    figure, axes = plt.subplots(2, 3, figsize=(9, 6.6), layout="constrained")
    figure.suptitle("Q0 RGB-D · representative misses on held-out Cornell crops")
    for column, seed_examples in zip(axes.T, samples, strict=True):
        for axis, example in zip(column, seed_examples[1:], strict=True):
            show_example(axis, example)
    legend(figure)
    figure.savefig(OUTPUT / "q0_failure_gallery.png", dpi=175)
    plt.close(figure)

    (OUTPUT / "examples.json").write_text(json.dumps({
        "split": "iw_test",
        "selection": "First unused match and first unused misses in two distinct categories per seed when available.",
        "failure_detail": "IoU and angular error refer to the annotation with the greatest raster IoU.",
        "maps": "Post-processed model maps. Display scales are fixed across seeds.",
        "examples": [example["metadata"] for seed_examples in samples for example in seed_examples],
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
