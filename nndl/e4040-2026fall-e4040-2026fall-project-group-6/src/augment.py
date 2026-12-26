"""
Augmentations.

  geometric  (every training run)      : random 90-degree rotation + random zoom      [Rachael]
  C3 noise   (noise-trained runs)       : Gaussian noise on RGB/depth + depth dropout  [Rachael]
  C3 fixed   (noisy TEST sets)          : the same noise with fixed level and seed     [Rachael]
  C2 light   (lighting-trained runs)    : brightness / contrast / shadow               [Sreeja]

Input layout used throughout: x has shape (S, S, 4) with channels [depth, R, G, B],
already normalised (depth: mean-subtracted and clipped to [-1, 1]; RGB: /255 then mean-subtracted).
"""
import numpy as np
import cv2

# ---------------------------------------------------------------- geometric

ZOOM_RANGE = (0.5, 1.0)


def sample_geometric(rng):
    """Random quarter-turn count k in {0,1,2,3} and zoom factor in [0.5, 1.0]."""
    return int(rng.integers(4)), float(rng.uniform(*ZOOM_RANGE))


def apply_geometric(rgb, depth, rects, k, zoom):
    """Rotate by k*90 degrees and zoom in, applying exactly the same transform to the rectangles.

    rgb: (S, S, 3), depth: (S, S), rects: list of GraspRect in the same pixel frame.
    Zoom follows the official code: keep the central `zoom` fraction of the image, resize back to S.
    """
    S = rgb.shape[0]
    if k:
        rgb = np.rot90(rgb, k)
        depth = np.rot90(depth, k)
        rects = [r.rot90(k, S) for r in rects]
    if zoom < 1.0:
        sr = int(S * (1 - zoom)) // 2
        if sr > 0:
            n = S - 2 * sr
            rgb = cv2.resize(np.ascontiguousarray(rgb[sr:S - sr, sr:S - sr]), (S, S), interpolation=cv2.INTER_LINEAR)
            depth = cv2.resize(np.ascontiguousarray(depth[sr:S - sr, sr:S - sr]), (S, S), interpolation=cv2.INTER_LINEAR)
            rects = [r.scale(S / n, sr, sr) for r in rects]
    return np.ascontiguousarray(rgb), np.ascontiguousarray(depth), rects


# ---------------------------------------------------------------- C3: sensor noise (training)

# Noise strengths. RGB is in [0, 1] units. Depth is in metres (camera ~1.2 m away; a typical object stands only
# ~1.4 cm above the table), so depth noise must be millimetre-scale to be realistic: a Kinect-type sensor has
# roughly 2-5 mm of noise at this distance. Measured on the Cornell depth images.
MAX_RGB_SIGMA = 0.2
MAX_DEPTH_SIGMA = 0.01      # 1 cm
MAX_DEPTH_DROPOUT = 0.2


def add_gaussian(x, channels, sigma, rng):
    x[..., channels] += rng.normal(0.0, sigma, size=x[..., channels].shape).astype(np.float32)
    return x


def depth_dropout(x, p, rng):
    """Set a fraction p of depth pixels to 0 (= the image mean after normalisation), like missing depth readings."""
    holes = rng.random(x.shape[:2]) < p
    x[..., 0][holes] = 0.0
    return x


def random_sensor_noise(x, rng):
    """C3 training augmentation. A new noise strength is drawn for every image.

    RGB sigma ~ U[0, 0.2], depth sigma ~ U[0, 0.01] (metres), depth dropout p ~ U[0, 0.2].
    Applied to the full 4-channel image; the modality's channels are selected afterwards.
    """
    x = x.copy()
    add_gaussian(x, [1, 2, 3], rng.uniform(0, MAX_RGB_SIGMA), rng)
    add_gaussian(x, [0], rng.uniform(0, MAX_DEPTH_SIGMA), rng)
    depth_dropout(x, rng.uniform(0, MAX_DEPTH_DROPOUT), rng)
    return x


def random_sensor_noise_tf(x, seeds):
    """TensorFlow version of random_sensor_noise, used inside the tf.data training pipeline.

    x: (S, S, 4) [depth, R, G, B]; seeds: (3, 2) int64 stateless seeds.
    """
    import tensorflow as tf
    s = tf.random.experimental.stateless_split(seeds[0], 4)
    sig_rgb = tf.random.stateless_uniform([], s[0], 0.0, MAX_RGB_SIGMA)
    sig_d = tf.random.stateless_uniform([], s[1], 0.0, MAX_DEPTH_SIGMA)
    p = tf.random.stateless_uniform([], s[2], 0.0, MAX_DEPTH_DROPOUT)
    shape = tf.shape(x)
    depth = x[..., :1] + sig_d * tf.random.stateless_normal(tf.concat([shape[:2], [1]], 0), seeds[1])
    holes = tf.random.stateless_uniform(tf.concat([shape[:2], [1]], 0), seeds[2]) < p
    depth = tf.where(holes, 0.0, depth)
    rgb = x[..., 1:] + sig_rgb * tf.random.stateless_normal(tf.concat([shape[:2], [3]], 0), s[3])
    return tf.concat([depth, rgb], axis=-1)


# ---------------------------------------------------------------- C3: fixed noisy test sets

# Three severities (1 = low, 2 = medium, 3 = high) for the fixed noisy test sets.
NOISE_SEVERITIES = (1, 2, 3)
RGB_SIGMA_LEVELS = (0.05, 0.1, 0.2)
DEPTH_SIGMA_LEVELS = (0.0025, 0.005, 0.01)   # 2.5 mm, 5 mm, 1 cm
DROPOUT_LEVELS = (0.05, 0.1, 0.2)            # fraction of depth pixels missing
NOISE_TARGETS = ("rgb", "depth", "both")


def severity_description(severity):
    i = severity - 1
    return (f"RGB σ={RGB_SIGMA_LEVELS[i]}, depth σ={1000 * DEPTH_SIGMA_LEVELS[i]:g} mm, "
            f"{100 * DROPOUT_LEVELS[i]:g}% depth pixels missing")


def fixed_sensor_noise(x, target, severity, seed):
    """Deterministic corruption for the noisy test sets (README section 5.10).

    target 'rgb'  : Gaussian noise on RGB, sigma = RGB_SIGMA_LEVELS[severity-1]
    target 'depth': Gaussian noise on depth (DEPTH_SIGMA_LEVELS) + depth dropout (DROPOUT_LEVELS)
    target 'both' : both of the above
    The same (seed, image) always gives the same corrupted image, so every model is scored on identical inputs.
    """
    i = severity - 1
    rng = np.random.default_rng(seed)
    x = x.copy()
    if target in ("rgb", "both"):
        add_gaussian(x, [1, 2, 3], RGB_SIGMA_LEVELS[i], rng)
    if target in ("depth", "both"):
        add_gaussian(x, [0], DEPTH_SIGMA_LEVELS[i], rng)
        depth_dropout(x, DROPOUT_LEVELS[i], rng)
    return x


BRIGHTNESS_SHIFTS = {
    "brightness_-0.30": -0.30,
    "brightness_-0.15": -0.15,
    "brightness_+0.15": 0.15,
    "brightness_+0.30": 0.30,
}
LIGHTING_CONDITIONS = (*BRIGHTNESS_SHIFTS, "shadow")
_SHADOW_EDGE = 0.035


def _shadow_distance(grid, height, width, angle, offset, cos, sin):
    rows = grid(-0.5, 0.5, height)[:, None]
    cols = grid(-0.5, 0.5, width)[None, :]
    return rows * sin(angle) + cols * cos(angle) - offset


def _shadow_multiplier(rgb, angle, offset, strength):
    from scipy.special import ndtr

    distance = _shadow_distance(np.linspace, *rgb.shape[:2], angle, offset, np.cos, np.sin)
    mask = ndtr(distance / _SHADOW_EDGE).astype(rgb.dtype)
    return 1 - (1 - strength) * mask[..., None]


def random_lighting(rgb01, rng):
    result = rgb01.copy()
    if rng.random() < 0.5:
        result += rng.uniform(-0.3, 0.3)
    if rng.random() < 0.5:
        mean = result.mean()
        result = (result - mean) * np.float32(rng.uniform(0.6, 1.4)) + mean
    if rng.random() < 0.5:
        result *= _shadow_multiplier(
            result, rng.uniform(0, 2 * np.pi), rng.uniform(-0.2, 0.2), rng.uniform(0.3, 0.7)
        )
    return np.clip(result, 0, 1)


def random_lighting_tf(rgb01, seed):
    import tensorflow as tf

    seeds = tf.random.experimental.stateless_split(seed, 6)
    enabled = tf.random.stateless_uniform([3], seeds[0]) < 0.5
    brightness = tf.random.stateless_uniform([], seeds[1], -0.3, 0.3)
    contrast = tf.random.stateless_uniform([], seeds[2], 0.6, 1.4)
    result = rgb01 + tf.where(enabled[0], brightness, 0.0)
    mean = tf.reduce_mean(result)
    result = tf.where(enabled[1], (result - mean) * contrast + mean, result)

    def cast_shadow():
        angle = tf.random.stateless_uniform([], seeds[3], 0.0, 2 * np.pi)
        offset = tf.random.stateless_uniform([], seeds[4], -0.2, 0.2)
        strength = tf.random.stateless_uniform([], seeds[5], 0.3, 0.7)
        height, width = tf.unstack(tf.shape(result)[:2])
        distance = _shadow_distance(tf.linspace, height, width, angle, offset, tf.cos, tf.sin)
        mask = 0.5 * (1 + tf.math.erf(distance / (_SHADOW_EDGE * np.sqrt(2.0))))
        return result * (1 - (1 - strength) * mask[..., None])

    return tf.clip_by_value(tf.cond(enabled[2], cast_shadow, lambda: result), 0, 1)


def fixed_lighting(rgb01, condition, seed=0):
    if condition in BRIGHTNESS_SHIFTS:
        return np.clip(rgb01 + BRIGHTNESS_SHIFTS[condition], 0, 1)
    if condition == "shadow":
        rng = np.random.default_rng(seed)
        return rgb01 * _shadow_multiplier(
            rgb01, rng.uniform(0, 2 * np.pi), rng.uniform(-0.2, 0.2), 0.5
        )
    raise ValueError(f"Unknown lighting condition: {condition}")
