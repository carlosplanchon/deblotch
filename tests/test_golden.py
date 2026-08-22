"""Golden-image regression tests for the cleanup pipeline.

Run ``python tests/test_golden.py`` to regenerate the fixtures after an
intentional algorithm change, then review the visual diff before committing.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from deblotch import PRESETS, clean_image

GOLDEN_DIR = Path(__file__).parent / "golden"

# Fractions of a pixel on average, and of pixels allowed to differ visibly.
# They absorb minor OpenCV drift without hiding a real pipeline change.
MEAN_TOLERANCE = 2.0
OUTLIER_DIFFERENCE = 10
OUTLIER_FRACTION = 0.01


def blotchy_fixture() -> np.ndarray:
    """Build a deterministic flat illustration with synthetic color noise."""
    height = width = 96
    ys, xs = np.mgrid[0:height, 0:width]
    image = np.full((height, width, 3), (245, 240, 235), dtype=np.uint8)
    circle = (ys - 34) ** 2 + (xs - 38) ** 2 <= 23**2
    image[circle] = (60, 90, 200)
    band = ((xs + 2 * ys) > 190) & ((xs + 2 * ys) < 260)
    image[band] = (90, 170, 60)

    # Low-frequency blotches plus per-channel speckle, built without NumPy's
    # RNG because its streams are not guaranteed stable across versions.
    blotches = 6.0 * np.sin(xs / 5.5) * np.cos(ys / 7.3)
    blotches += 5.0 * np.sin((xs + 2 * ys) / 11.0)
    noisy = image.astype(np.int64) + np.rint(blotches).astype(np.int64)[..., None]
    index = (ys * width + xs).astype(np.uint64)
    for channel, salt in enumerate((2654435761, 2246822519, 3266489917)):
        hashed = ((index * np.uint64(salt)) % np.uint64(2**32)) >> np.uint64(21)
        noisy[..., channel] += (hashed % np.uint64(13)).astype(np.int64) - 6
    return np.clip(noisy, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("preset", sorted(PRESETS))
def test_cleanup_matches_the_golden_output(preset: str) -> None:
    golden_path = GOLDEN_DIR / f"{preset}.png"
    golden = cv2.imread(str(golden_path), cv2.IMREAD_UNCHANGED)
    assert golden is not None, f"Missing golden fixture: {golden_path}"

    cleaned = clean_image(blotchy_fixture(), preset=preset)

    assert cleaned.shape == golden.shape
    difference = np.abs(cleaned.astype(np.int64) - golden.astype(np.int64))
    assert float(difference.mean()) <= MEAN_TOLERANCE
    assert float((difference > OUTLIER_DIFFERENCE).mean()) <= OUTLIER_FRACTION


if __name__ == "__main__":
    GOLDEN_DIR.mkdir(exist_ok=True)
    for name in sorted(PRESETS):
        output = GOLDEN_DIR / f"{name}.png"
        if not cv2.imwrite(str(output), clean_image(blotchy_fixture(), preset=name)):
            raise SystemExit(f"could not write {output}")
        print(f"wrote {output}")
