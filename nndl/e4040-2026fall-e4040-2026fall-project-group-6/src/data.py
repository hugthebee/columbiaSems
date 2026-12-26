"""
Cornell Grasping Dataset: loading, cropping, normalisation, target maps and the tf.data pipeline.

Command line:
    python -m src.data --audit           # count images / rectangles / NaN files (README section 4.1)
    python -m src.data --build-cache     # pre-process all 885 images once (takes ~1-2 minutes)
    python -m src.data --benchmark       # measure how fast the training pipeline produces batches

Used by training code (Sreeja's train.py) through:
    cache = load_cache()
    train_ds = make_train_dataset(cache, ids, modality, noise=False, lighting=False, seed=0)
    items    = make_eval_items(cache, ids, modality)            # clean test / validation images
"""
import argparse
import glob
import os
import pickle
import time

import numpy as np
import cv2
from PIL import Image

from src.grasp import load_cornell_rects, draw_targets, GraspRect
from src import augment

OUTPUT_SIZE = 224
IMG_H, IMG_W = 480, 640
# Channel order of the full input is [depth, R, G, B], as in the official code.
TARGET_NAMES = ("quality", "cos", "sin", "width")
MODALITY_CHANNELS = {"rgbd": [0, 1, 2, 3], "rgb": [1, 2, 3], "depth": [0]}

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- paths

def data_root():
    """Cornell folder (containing 01/ ... 10/). Set CORNELL_ROOT or edit configs/paths.yaml."""
    if os.environ.get("CORNELL_ROOT"):
        return os.environ["CORNELL_ROOT"]
    import yaml
    with open(os.path.join(PROJECT_DIR, "configs", "paths.yaml")) as f:
        return os.path.expanduser(yaml.safe_load(f)["data_root"])


def cache_path():
    return os.path.join(PROJECT_DIR, "cache", f"cornell_{OUTPUT_SIZE}.pkl")


def list_image_prefixes(root):
    """Sorted list of path prefixes like <root>/01/pcd0100 (one per image with a cpos file)."""
    files = sorted(glob.glob(os.path.join(root, "*", "pcd*cpos.txt")))
    return [f[:-len("cpos.txt")] for f in files]


def image_id(prefix):
    return os.path.basename(prefix)[3:]  # 'pcd0100' -> '0100'


# ---------------------------------------------------------------- loading one image

def inpaint_depth(depth):
    """Fill missing depth pixels (NaN, inf or 0) with OpenCV inpainting, like the official code."""
    depth = depth.astype(np.float32)
    missing = ~np.isfinite(depth) | (depth == 0)
    if not missing.any():
        return depth
    depth[missing] = 0
    d = cv2.copyMakeBorder(depth, 1, 1, 1, 1, cv2.BORDER_DEFAULT)
    mask = cv2.copyMakeBorder(missing.astype(np.uint8), 1, 1, 1, 1, cv2.BORDER_DEFAULT)
    scale = np.abs(d).max() or 1.0
    d = cv2.inpaint(d / scale, mask, 1, cv2.INPAINT_NS)
    return (d[1:-1, 1:-1] * scale).astype(np.float32)


def load_raw(prefix):
    """Full-size RGB (uint8, 480x640x3), depth (float32, 480x640) and positive rectangles of one image."""
    rects, dropped = load_cornell_rects(prefix + "cpos.txt")
    rgb = np.array(Image.open(prefix + "r.png").convert("RGB"))
    depth = np.array(Image.open(prefix + "d.tiff"), dtype=np.float32)
    return rgb, depth, rects, dropped


def crop_window(rects, size=OUTPUT_SIZE):
    """Top-left corner of the size x size crop centred on all the image's grasps, clamped to the image."""
    center = np.vstack([r.points for r in rects]).mean(axis=0).astype(int)
    top = max(0, min(center[0] - size // 2, IMG_H - size))
    left = max(0, min(center[1] - size // 2, IMG_W - size))
    return top, left


def preprocess(prefix, size=OUTPUT_SIZE):
    """README section 5.1: crop 224x224 around the grasps, fill and normalise depth, keep RGB as uint8."""
    rgb, depth, rects, dropped = load_raw(prefix)
    top, left = crop_window(rects, size)
    rgb = rgb[top:top + size, left:left + size]
    depth = inpaint_depth(depth)[top:top + size, left:left + size]
    depth = np.clip(depth - depth.mean(), -1.0, 1.0).astype(np.float32)
    rects = [r.offset(-top, -left) for r in rects]
    return {"id": image_id(prefix), "rgb": np.ascontiguousarray(rgb), "depth": depth,
            "rects": np.stack([r.points for r in rects]).astype(np.float32), "crop": (int(top), int(left))}


# ---------------------------------------------------------------- cache of all pre-processed images

def build_cache(root=None, out=None):
    root = root or data_root()
    out = out or cache_path()
    prefixes = list_image_prefixes(root)
    if not prefixes:
        raise FileNotFoundError(f"No pcd*cpos.txt files under {root}. Check data_root in configs/paths.yaml.")
    t = time.time()
    samples = []
    for i, p in enumerate(prefixes):
        samples.append(preprocess(p))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(prefixes)} images ({time.time() - t:.0f}s)")
    cache = {"ids": [s["id"] for s in samples],
             "rgb": np.stack([s["rgb"] for s in samples]),
             "depth": np.stack([s["depth"] for s in samples]),
             "rects": [s["rects"] for s in samples],
             "crop": [s["crop"] for s in samples],
             "size": OUTPUT_SIZE}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(cache, f, protocol=4)
    print(f"Cached {len(samples)} images to {out} in {time.time() - t:.0f}s")
    return cache


def load_cache(path=None):
    path = path or cache_path()
    if not os.path.exists(path):
        print("No cache yet; building it once ...")
        return build_cache(out=path)
    with open(path, "rb") as f:
        return pickle.load(f)


def _index(cache, ids):
    pos = {i: n for n, i in enumerate(cache["ids"])}
    return np.array([pos[i] for i in ids], dtype=np.int64)


# ---------------------------------------------------------------- one network input + targets

def make_input(rgb_u8, depth, lighting_transform=None):
    """Stack depth and RGB, centering RGB at the pre-lighting image mean."""
    rgb = rgb_u8.astype(np.float32) / 255.0
    clean_mean = rgb.mean()
    if lighting_transform is not None:
        rgb = lighting_transform(rgb)
    rgb -= clean_mean
    return np.concatenate([depth[..., None], rgb], axis=-1).astype(np.float32)


def make_training_example(cache, n, modality, rng, geometric=True, noise=False, lighting=False):
    """One augmented training example: (x, {"quality", "cos", "sin", "width"}), each map of shape (S, S, 1)."""
    rgb, depth = cache["rgb"][n], cache["depth"][n]
    rects = [GraspRect(p) for p in cache["rects"][n]]
    if geometric:
        k, zoom = augment.sample_geometric(rng)
        rgb, depth, rects = augment.apply_geometric(rgb, depth, rects, k, zoom)
    lighting_transform = (lambda rgb01: augment.random_lighting(rgb01, rng)) if lighting else None
    x = make_input(rgb, depth, lighting_transform)
    if noise:
        x = augment.random_sensor_noise(x, rng)
    x = x[..., MODALITY_CHANNELS[modality]]
    maps = draw_targets(rects, x.shape[0])
    return x, {k: m[..., None] for k, m in zip(TARGET_NAMES, maps)}


# ---------------------------------------------------------------- tf.data pipeline (training)

def _rect_params(cache, idx):
    """Pad every image's rectangles to the same count: (N, R, 5) = (row, col, angle, length, width) + valid mask."""
    rects = [[GraspRect(p) for p in cache["rects"][n]] for n in idx]
    R = max(len(r) for r in rects)
    params = np.zeros((len(idx), R, 5), np.float32)
    valid = np.zeros((len(idx), R), bool)
    for i, rs in enumerate(rects):
        for j, r in enumerate(rs):
            params[i, j] = (*r.center, r.angle, r.length, r.width)
            valid[i, j] = True
    return params, valid


def tf_draw_targets(params, valid, size):
    """TensorFlow version of grasp.draw_targets (same maps, computed on the GPU/CPU without Python code).

    A pixel is inside the central third of a rectangle if, in the rectangle's own frame,
    |offset along the length| <= length / 6 and |offset along the width| <= width / 2. The later rectangle wins.
    """
    import tensorflow as tf
    params = tf.boolean_mask(params, valid)       # only this image's real rectangles (no padding work)
    rr = tf.range(size, dtype=tf.float32)[None, :, None]
    cc = tf.range(size, dtype=tf.float32)[None, None, :]
    cr, ccol, ang, length, width = [params[:, i][:, None, None] for i in range(5)]
    cos_a, sin_a = tf.cos(ang), tf.sin(ang)
    dr, dc = rr - cr, cc - ccol
    u = dc * cos_a - dr * sin_a                   # along the gripper-opening direction
    v = dc * sin_a + dr * cos_a                   # along the jaw direction
    inside = (tf.abs(u) <= length / 6) & (tf.abs(v) <= width / 2)
    order = tf.cast(inside, tf.int32) * tf.range(1, tf.shape(params)[0] + 1)[:, None, None]
    last = tf.argmax(order, axis=0)               # index of the last rectangle covering each pixel
    any_in = tf.reduce_any(inside, axis=0)
    a = tf.where(any_in, tf.gather(params[:, 2], last), 0.0)
    w = tf.where(any_in, tf.gather(params[:, 3], last), 0.0)
    q = tf.cast(any_in, tf.float32)
    w = tf.clip_by_value(w, 0.0, size / 2) / (size / 2)
    return [m[..., None] for m in (q, tf.cos(2 * a), tf.sin(2 * a), w)]


def tf_geometric(rgb, depth, p, k, zoom):
    """TensorFlow version of augment.apply_geometric, on images and rectangle parameters (row, col, angle, len, wid)."""
    import tensorflow as tf
    S = rgb.shape[0]
    # rotate by k quarter turns counter-clockwise (same as np.rot90): (r, c) -> (S-1-c, r), angle + 90 deg
    rgb, depth = tf.image.rot90(rgb, k), tf.image.rot90(depth, k)
    r, c, a = p[:, 0], p[:, 1], p[:, 2]
    for _ in range(3):
        turn = k > 0
        r, c = tf.where(turn, S - 1 - c, r), tf.where(turn, r, c)
        a = tf.where(turn, a + np.pi / 2, a)
        k = k - 1
    a = (a + np.pi / 2) % np.pi - np.pi / 2
    # zoom: keep the central part, resize back to S (same rule as the official code)
    sr = tf.math.floordiv(tf.cast(S * (1 - zoom), tf.int32), 2)
    rgb = tf.image.resize(rgb[sr:S - sr, sr:S - sr], (S, S))
    depth = tf.image.resize(depth[sr:S - sr, sr:S - sr], (S, S))
    scale = S / tf.cast(S - 2 * sr, tf.float32)
    srf = tf.cast(sr, tf.float32)
    r, c = (r - srf + 0.5) * scale - 0.5, (c - srf + 0.5) * scale - 0.5
    return rgb, depth, tf.stack([r, c, a, p[:, 3] * scale, p[:, 4] * scale], axis=1)


def make_train_dataset(cache, ids, modality, batch_size=8, geometric=True, noise=False, lighting=False,
                       seed=0, shuffle=True, repeat=True):
    """Infinite (repeat=True) tf.data pipeline of augmented batches, written in pure TensorFlow.

    Yields (x, targets): x is float32 (B, 224, 224, C); targets is a dict with keys "quality", "cos", "sin",
    "width", each float32 (B, 224, 224, 1). Name the model's 4 outputs the same way so Keras matches them.
    C = 4 / 3 / 1 for modality 'rgbd' / 'rgb' / 'depth'. Use steps_per_epoch in model.fit (e.g. 1000).
    Every example's randomness is a function of (seed, example counter), so runs are reproducible.
    Same operations as make_training_example (the NumPy version used for figures and tests).
    """
    import tensorflow as tf
    idx = _index(cache, ids)
    S = cache["size"]
    channels = MODALITY_CHANNELS[modality]
    rgb_all = tf.constant(cache["rgb"][idx])                      # (N, S, S, 3) uint8
    depth_all = tf.constant(cache["depth"][idx][..., None])       # (N, S, S, 1) float32
    params_np, valid_np = _rect_params(cache, idx)
    params_all, valid_all = tf.constant(params_np), tf.constant(valid_np)

    def example(counter, i):
        s = tf.stack([tf.cast(seed, tf.int64), counter])          # stateless seed for this example
        seeds = tf.random.experimental.stateless_split(s, 8)
        rgb = tf.cast(rgb_all[i], tf.float32)
        depth = depth_all[i]
        p = params_all[i]
        if geometric:
            k = tf.random.stateless_uniform([], seeds[0], 0, 4, dtype=tf.int32)
            zoom = tf.random.stateless_uniform([], seeds[1], *augment.ZOOM_RANGE)
            rgb, depth, p = tf_geometric(rgb, depth, p, k, zoom)
        rgb = rgb / 255.0
        clean_mean = tf.reduce_mean(rgb)
        if lighting:
            rgb = augment.random_lighting_tf(rgb, seeds[2])
        rgb = rgb - clean_mean
        x = tf.concat([depth, rgb], axis=-1)
        if noise:
            x = augment.random_sensor_noise_tf(x, seeds[3:6])
        x = tf.gather(x, channels, axis=-1)
        x.set_shape((S, S, len(channels)))
        return x, dict(zip(TARGET_NAMES, tf_draw_targets(p, valid_all[i], S)))

    ds = tf.data.Dataset.range(len(idx))
    if shuffle:
        ds = ds.shuffle(len(idx), seed=seed, reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()
    ds = ds.enumerate().map(example, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)
    return ds.batch(batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE)


# ---------------------------------------------------------------- evaluation items (clean or perturbed)

def make_eval_items(cache, ids, modality, perturb=None, zero_channels=None, *,
                    lighting_condition=None, lighting_seed=0):
    """Un-augmented images for validation / testing.

    Returns a list of dicts: {'id', 'x' (S, S, C) float32, 'rects' list of GraspRect (ground truth)}.
    perturb       : optional function (x_full_4ch, image_index) -> x_full_4ch, used for the noisy test sets
    zero_channels : optional list of full-input channels to set to 0 (channel ablation), e.g. [0] = no depth
    lighting_condition : optional fixed RGB condition from augment.LIGHTING_CONDITIONS
    lighting_seed : seed combined with the Cornell image ID for reproducible shadows
    """
    items = []
    for n in _index(cache, ids):
        lighting_transform = None
        if lighting_condition is not None:
            seed = np.random.SeedSequence([lighting_seed, int(cache["ids"][n])])
            lighting_transform = lambda rgb: augment.fixed_lighting(rgb, lighting_condition, seed)
        x = make_input(cache["rgb"][n], cache["depth"][n], lighting_transform)
        if perturb is not None:
            x = perturb(x, int(n))
        if zero_channels:
            x[..., zero_channels] = 0.0
        items.append({"id": cache["ids"][n],
                      "x": np.ascontiguousarray(x[..., MODALITY_CHANNELS[modality]]),
                      "rects": [GraspRect(p) for p in cache["rects"][n]]})
    return items


# ---------------------------------------------------------------- audit (README section 4.1)

def audit(root=None):
    root = root or data_root()
    prefixes = list_image_prefixes(root)
    n_pos = n_neg = n_drop = 0
    nan_files, missing_depth, bad_size = [], 0, []
    for p in prefixes:
        pos, dropped = load_cornell_rects(p + "cpos.txt")
        n_pos += len(pos)
        n_drop += dropped
        if dropped:
            nan_files.append(os.path.basename(p) + "cpos.txt")
        if os.path.exists(p + "cneg.txt"):
            n_neg += len(load_cornell_rects(p + "cneg.txt")[0])
        d = np.array(Image.open(p + "d.tiff"), dtype=np.float32)
        if d.shape != (IMG_H, IMG_W):
            bad_size.append(os.path.basename(p))
        missing_depth += int((~np.isfinite(d) | (d == 0)).sum())
    ids = [int(image_id(p)) for p in prefixes]
    backgrounds = glob.glob(os.path.join(root, "backgrounds", "*.png"))
    print(f"Data root                : {root}")
    print(f"Images (with labels)     : {len(prefixes)}  (IDs {min(ids):04d} ... {max(ids):04d})")
    print(f"Positive rectangles      : {n_pos}")
    print(f"Negative rectangles      : {n_neg}  (not used)")
    print(f"Dropped rectangles       : {n_drop}  in files {nan_files}")
    print(f"Background images        : {len(backgrounds)}  (not used)")
    print(f"Images not 640x480       : {len(bad_size)}")
    print(f"Missing depth pixels     : {missing_depth}  (filled by inpainting)")


def benchmark(n_batches=200):
    cache = load_cache()
    ds = make_train_dataset(cache, cache["ids"], "rgbd", noise=True)
    it = iter(ds)
    next(it)
    t = time.time()
    for _ in range(n_batches):
        next(it)
    dt = (time.time() - t) / n_batches
    print(f"{dt * 1000:.1f} ms per batch of 8  ->  about {dt * 1000:.0f} s of data loading per 1000-batch epoch")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--build-cache", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    if a.audit:
        audit()
    if a.build_cache:
        build_cache()
    if a.benchmark:
        benchmark()
