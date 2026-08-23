"""Regenerate assets/demo.png, the before/after strip shown in the README.

Run ``python assets/generate_demo.py`` from the repository root.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from deblotch import PRESETS, clean_image
from deblotch.core import count_unique_colors

PANEL = 256
MARGIN = 14
CAPTION = 52
BACKGROUND = (255, 255, 255)
BORDER = (204, 204, 204)
TEXT = (60, 60, 60)


def _lattice_hash(ys: np.ndarray, xs: np.ndarray, salt: int) -> np.ndarray:
    """Deterministic pseudo-random values in [-1, 1] on an integer lattice."""
    mixed = (ys * 73856093) ^ (xs * 19349663) ^ (salt * 83492791)
    mixed = (mixed * 48271) % 2147483647
    mixed = (mixed * 48271) % 2147483647
    return (mixed % 4096) / 2047.5 - 1.0


def _stain_field(ys: np.ndarray, xs: np.ndarray, lattice: int, salt: int) -> np.ndarray:
    """Smoothly interpolated value noise: irregular, organic color stains."""
    grid_y = ys / lattice
    grid_x = xs / lattice
    base_y = np.floor(grid_y).astype(np.int64)
    base_x = np.floor(grid_x).astype(np.int64)
    frac_y = grid_y - base_y
    frac_x = grid_x - base_x
    frac_y = frac_y * frac_y * (3.0 - 2.0 * frac_y)
    frac_x = frac_x * frac_x * (3.0 - 2.0 * frac_x)
    field = np.zeros(ys.shape, dtype=np.float64)
    for offset_y, weight_y in ((0, 1.0 - frac_y), (1, frac_y)):
        for offset_x, weight_x in ((0, 1.0 - frac_x), (1, frac_x)):
            corner = _lattice_hash(base_y + offset_y, base_x + offset_x, salt)
            field += corner * weight_y * weight_x
    return field


def blotchy_illustration() -> np.ndarray:
    """Build a deterministic flat illustration with synthetic color noise."""
    ys, xs = np.mgrid[0:PANEL, 0:PANEL]
    image = np.full((PANEL, PANEL, 3), (235, 243, 250), dtype=np.uint8)
    sun = (ys - 70) ** 2 + (xs - 180) ** 2 <= 42**2
    image[sun] = (70, 160, 250)
    image[ys > 130 + ((xs - 210) ** 2) // 220] = (90, 130, 50)
    image[ys > 170 + ((xs - 70) ** 2) // 260] = (110, 170, 70)

    # Imitate AI-render artifacts on flat artwork: irregular chroma stains
    # inside the fills, mosquito noise hugging the shape edges, faint
    # banding, and speckle. The structures stay local so the presets can
    # remove them, and everything derives from pixel coordinates so reruns
    # produce the identical image.
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    halo = cv2.dilate(cv2.Canny(gray, 40, 120), np.ones((5, 5), np.uint8)) > 0

    noisy = image.astype(np.float64)
    noisy += 2.0 * np.sin(ys / 3.0)[..., None]
    index = (ys * PANEL + xs).astype(np.uint64)
    for channel, salt in enumerate((2654435761, 2246822519, 3266489917)):
        stains = 8.0 * _stain_field(ys, xs, 15, channel + 1)
        stains += 6.0 * _stain_field(ys, xs, 9, channel + 11)
        noisy[..., channel] += stains
        hashed = ((index * np.uint64(salt)) % np.uint64(2**32)) >> np.uint64(21)
        speckle = (hashed % np.uint64(13)).astype(np.int64) - 6
        noisy[..., channel] += speckle + np.where(halo, 1.6 * speckle, 0.0)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def compose_strip(panels: list[tuple[str, np.ndarray]]) -> np.ndarray:
    width = len(panels) * (PANEL + MARGIN) + MARGIN
    height = PANEL + CAPTION + 2 * MARGIN
    canvas = np.full((height, width, 3), BACKGROUND, dtype=np.uint8)

    for position, (title, image) in enumerate(panels):
        left = MARGIN + position * (PANEL + MARGIN)
        canvas[MARGIN : MARGIN + PANEL, left : left + PANEL] = image
        cv2.rectangle(
            canvas,
            (left - 1, MARGIN - 1),
            (left + PANEL, MARGIN + PANEL),
            BORDER,
            1,
        )
        caption = f"{count_unique_colors(image):,} unique colors"
        for line, text, scale in (
            (0, title, 0.55),
            (1, caption, 0.42),
        ):
            cv2.putText(
                canvas,
                text,
                (left, MARGIN + PANEL + 22 + line * 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                scale,
                TEXT,
                1,
                cv2.LINE_AA,
            )
    return canvas


def main() -> None:
    original = blotchy_illustration()
    panels = [("original", original)]
    panels += [(name, clean_image(original, preset=name)) for name in PRESETS]

    output = Path(__file__).parent / "demo.png"
    if not cv2.imwrite(str(output), compose_strip(panels)):
        raise SystemExit(f"could not write {output}")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
