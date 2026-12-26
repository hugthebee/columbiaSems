"""Shared EuroSAT package contract for Assignment 2 Tasks 2-4."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Sequence, Union
import zipfile

import numpy as np


EUROSAT_FILENAME = "eurosat_rgb_e4040_seed4040.npz"
EUROSAT_URL = (
    "https://e4040-data.nyavana.io/assignment2/"
    "eurosat_rgb_e4040_seed4040.npz"
)
EUROSAT_SIZE_BYTES = 221_066_176
EUROSAT_SHA256 = "580c3cb5394e407bd38fb86e8ae1cb50cfb182746ce78675f83469422a9ea205"

SOURCE = "zenodo:7711810/EuroSAT_RGB.zip"
SOURCE_URL = "https://zenodo.org/records/7711810/files/EuroSAT_RGB.zip?download=1"
SOURCE_MD5 = "f46e308c4d50d4bf32fedad2d3d62f3b"
SPLIT_SEED = 4040
SPLIT_POLICY = "70/10/20 stratified split from official EuroSAT_RGB.zip"

CLASS_NAMES = (
    "annual_crop",
    "forest",
    "herbaceous_vegetation",
    "highway",
    "industrial",
    "pasture",
    "permanent_crop",
    "residential",
    "river",
    "sea_lake",
)
SPLIT_COUNTS = {"train": 18_900, "val": 2_700, "test": 5_400}
IMAGE_SHAPE = (64, 64, 3)
PROVENANCE = {
    "source": SOURCE,
    "source_url": SOURCE_URL,
    "source_md5": SOURCE_MD5,
    "seed": SPLIT_SEED,
    "split_policy": SPLIT_POLICY,
}
REQUIRED_KEYS = frozenset(
    ["class_names"]
    + ["{}_images".format(split) for split in SPLIT_COUNTS]
    + ["{}_labels".format(split) for split in SPLIT_COUNTS]
    + list(PROVENANCE)
)
FETCH_INSTRUCTION = "Run `python scripts/fetch_eurosat.py` from the assignment2 directory."


class EuroSATDataError(ValueError):
    """Raised when the prepared EuroSAT package violates the course contract."""


def default_eurosat_path() -> Path:
    """Return the ignored assignment-local package path."""

    return Path(__file__).resolve().parents[1] / "data" / EUROSAT_FILENAME


def sha256sum(path: Union[str, Path]) -> str:
    """Return the SHA-256 digest of *path* without loading it into memory."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fail(message: str) -> None:
    raise EuroSATDataError("{} {}".format(message, FETCH_INSTRUCTION))


def _scalar(value: np.ndarray):
    if value.shape != ():
        _fail("EuroSAT provenance values must be scalar.")
    return value.item()


def validate_eurosat_package(path: Union[str, Path]) -> None:
    """Validate the immutable file identity and complete package schema."""

    package_path = Path(path)
    if not package_path.is_file():
        _fail("EuroSAT data file is missing at {}.".format(package_path))

    observed_size = package_path.stat().st_size
    if observed_size != EUROSAT_SIZE_BYTES:
        _fail(
            "EuroSAT data file has size {} bytes; expected {} bytes.".format(
                observed_size, EUROSAT_SIZE_BYTES
            )
        )

    observed_sha256 = sha256sum(package_path)
    if observed_sha256 != EUROSAT_SHA256:
        _fail("EuroSAT data file failed its SHA-256 integrity check.")

    try:
        with np.load(str(package_path), allow_pickle=False) as data:
            missing = sorted(REQUIRED_KEYS.difference(data.files))
            if missing:
                _fail("EuroSAT data file is missing keys: {}.".format(", ".join(missing)))

            class_names = tuple(str(name) for name in data["class_names"].tolist())
            if class_names != CLASS_NAMES:
                _fail("EuroSAT class order does not match the course package.")

            for key, expected in PROVENANCE.items():
                observed = _scalar(data[key])
                if observed != expected:
                    _fail("EuroSAT provenance field `{}` is invalid.".format(key))

            expected_labels = np.arange(len(CLASS_NAMES))
            for split, count in SPLIT_COUNTS.items():
                images = data["{}_images".format(split)]
                labels = data["{}_labels".format(split)]
                if images.shape != (count,) + IMAGE_SHAPE:
                    _fail("EuroSAT {} image shape is invalid.".format(split))
                if images.dtype != np.uint8:
                    _fail("EuroSAT {} images must use uint8.".format(split))
                if labels.shape != (count,):
                    _fail("EuroSAT {} label shape is invalid.".format(split))
                if labels.dtype.kind not in "iu":
                    _fail("EuroSAT {} labels must be integers.".format(split))
                if not np.array_equal(np.unique(labels), expected_labels):
                    _fail(
                        "EuroSAT {} labels must cover every class from 0 through 9.".format(
                            split
                        )
                    )
    except EuroSATDataError:
        raise
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        _fail("EuroSAT data file could not be opened: {}.".format(exc))


def load_eurosat(
    path: Union[str, Path], splits: Sequence[str]
) -> Dict[str, np.ndarray]:
    """Load validated raw splits and class names into independent arrays."""

    requested = tuple(splits)
    if not requested:
        raise EuroSATDataError("At least one EuroSAT split must be requested.")
    unknown = sorted(set(requested).difference(SPLIT_COUNTS))
    if unknown:
        raise EuroSATDataError(
            "Unknown EuroSAT split(s): {}. Choose train, val, or test.".format(
                ", ".join(unknown)
            )
        )

    package_path = Path(path)
    validate_eurosat_package(package_path)
    result = {}
    with np.load(str(package_path), allow_pickle=False) as data:
        for split in requested:
            result["{}_images".format(split)] = data[
                "{}_images".format(split)
            ].copy()
            result["{}_labels".format(split)] = data[
                "{}_labels".format(split)
            ].copy()
        result["class_names"] = data["class_names"].copy()
    return result


def downsample_rgb_2x(images: np.ndarray) -> np.ndarray:
    """Average non-overlapping 2x2 blocks; do not normalize pixel values."""

    array = np.asarray(images)
    if array.ndim != 4 or tuple(array.shape[1:]) != IMAGE_SHAPE:
        raise ValueError(
            "Expected NHWC EuroSAT images with shape (N, 64, 64, 3); got {}.".format(
                array.shape
            )
        )
    if array.dtype != np.uint8:
        raise ValueError("Expected raw uint8 EuroSAT images before downsampling.")
    blocks = array.astype(np.float32).reshape(-1, 32, 2, 32, 2, 3)
    return blocks.mean(axis=(2, 4), dtype=np.float32)
