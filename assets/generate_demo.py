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


def blotchy_illustration() -> np.ndarray:
    """Build a deterministic flat illustration with synthetic color noise."""
    ys, xs = np.mgrid[0:PANEL, 0:PANEL]
    image = np.full((PANEL, PANEL, 3), (235, 243, 250), dtype=np.uint8)
    sun = (ys - 70) ** 2 + (xs - 180) ** 2 <= 42**2
    image[sun] = (70, 160, 250)
    image[ys > 130 + ((xs - 210) ** 2) // 220] = (90, 130, 50)
    image[ys > 170 + ((xs - 70) ** 2) // 260] = (110, 170, 70)

    # Low-frequency blotches, banding, and per-channel speckle. Everything is
    # derived from pixel coordinates so reruns produce the identical image.
    blotches = 7.0 * np.sin(xs / 9.0) * np.cos(ys / 12.0)
    blotches += 5.0 * np.sin((xs + 2 * ys) / 17.0)
    blotches += 2.0 * np.sin(ys / 3.0)
    noisy = image.astype(np.int64) + np.rint(blotches).astype(np.int64)[..., None]
    index = (ys * PANEL + xs).astype(np.uint64)
    for channel, salt in enumerate((2654435761, 2246822519, 3266489917)):
        hashed = ((index * np.uint64(salt)) % np.uint64(2**32)) >> np.uint64(21)
        noisy[..., channel] += (hashed % np.uint64(13)).astype(np.int64) - 6
    return np.clip(noisy, 0, 255).astype(np.uint8)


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
