#!/usr/bin/env python3
"""Download and atomically install the immutable Assignment 2 EuroSAT file."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import sys
from typing import Callable, IO, Union
import urllib.request


ASSIGNMENT2_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ASSIGNMENT2_DIR))

from utils.eurosat_utils import (  # noqa: E402
    EUROSAT_SHA256,
    EUROSAT_SIZE_BYTES,
    EUROSAT_URL,
    EuroSATDataError,
    default_eurosat_path,
    validate_eurosat_package,
)


OpenUrl = Callable[[str], IO[bytes]]


def fetch_eurosat(
    url: str,
    output: Union[str, Path],
    opener: OpenUrl,
) -> str:
    """Fetch *url* to *output* and return ``cached`` or ``downloaded``."""

    output_path = Path(output)
    if output_path.exists():
        try:
            validate_eurosat_package(output_path)
            return "cached"
        except EuroSATDataError:
            pass

    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = output_path.with_name(output_path.name + ".part")
    if partial_path.exists():
        partial_path.unlink()

    digest = hashlib.sha256()
    byte_count = 0
    try:
        with opener(url) as response, partial_path.open("wb") as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                digest.update(chunk)
                byte_count += len(chunk)

        if byte_count != EUROSAT_SIZE_BYTES:
            raise EuroSATDataError(
                "Downloaded {} bytes; expected {} bytes.".format(
                    byte_count, EUROSAT_SIZE_BYTES
                )
            )
        if digest.hexdigest() != EUROSAT_SHA256:
            raise EuroSATDataError("Downloaded file failed its SHA-256 check.")
        validate_eurosat_package(partial_path)
        os.replace(str(partial_path), str(output_path))
    except BaseException:
        if partial_path.exists():
            partial_path.unlink()
        raise

    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=EUROSAT_URL, help="Checksum-constrained source URL.")
    parser.add_argument("--output", type=Path, default=default_eurosat_path())
    args = parser.parse_args()

    def open_url(url: str):
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "E4040-Assignment2-EuroSAT/2026"},
        )
        return urllib.request.urlopen(request, timeout=60)

    try:
        status = fetch_eurosat(args.url, args.output, open_url)
    except (EuroSATDataError, OSError) as exc:
        print("EuroSAT setup failed: {}".format(exc), file=sys.stderr)
        return 2

    print("EuroSAT data {} at {}.".format(status, args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
