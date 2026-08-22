"""Image cleanup primitives used by both the Python API and the CLI."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Final, cast

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[np.uint8]


@dataclass(frozen=True, slots=True)
class CleanSettings:
    """Validated parameters for the deblotching pipeline."""

    median: int = 3
    spatial_radius: int = 10
    color_radius: int = 18
    pyramid_levels: int = 1
    passes: int = 1
    white_threshold: int | None = None

    def __post_init__(self) -> None:
        _validate_integer("median", self.median, minimum=0)
        _validate_integer("spatial_radius", self.spatial_radius, minimum=1)
        _validate_integer("color_radius", self.color_radius, minimum=1)
        _validate_integer(
            "pyramid_levels",
            self.pyramid_levels,
            minimum=0,
            maximum=8,
        )
        _validate_integer("passes", self.passes, minimum=1)

        if self.white_threshold is not None:
            _validate_integer(
                "white_threshold",
                self.white_threshold,
                minimum=1,
                maximum=255,
            )


def _validate_integer(
    name: str,
    value: int,
    *,
    minimum: int,
    maximum: int | None = None,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    if maximum is not None and value > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")


PRESETS: Final[Mapping[str, CleanSettings]] = MappingProxyType(
    {
        "subtle": CleanSettings(
            median=3,
            spatial_radius=8,
            color_radius=12,
            pyramid_levels=1,
            passes=1,
        ),
        "flat": CleanSettings(
            median=3,
            spatial_radius=10,
            color_radius=18,
            pyramid_levels=1,
            passes=1,
        ),
        "aggressive": CleanSettings(
            median=3,
            spatial_radius=12,
            color_radius=28,
            pyramid_levels=1,
            passes=1,
        ),
    }
)


def resolve_settings(
    preset: str = "flat",
    *,
    median: int | None = None,
    spatial_radius: int | None = None,
    color_radius: int | None = None,
    pyramid_levels: int | None = None,
    passes: int | None = None,
    white_threshold: int | None = None,
) -> CleanSettings:
    """Resolve a preset plus explicit overrides into validated settings."""
    try:
        base = PRESETS[preset]
    except KeyError as exc:
        choices = ", ".join(PRESETS)
        raise ValueError(
            f"Unknown preset {preset!r}. Choose one of: {choices}."
        ) from exc

    return replace(
        base,
        median=base.median if median is None else median,
        spatial_radius=(
            base.spatial_radius if spatial_radius is None else spatial_radius
        ),
        color_radius=base.color_radius if color_radius is None else color_radius,
        pyramid_levels=(
            base.pyramid_levels if pyramid_levels is None else pyramid_levels
        ),
        passes=base.passes if passes is None else passes,
        white_threshold=white_threshold,
    )


def _settings_from_arguments(
    settings: CleanSettings | None,
    *,
    preset: str | None,
    median: int | None,
    spatial_radius: int | None,
    color_radius: int | None,
    pyramid_levels: int | None,
    passes: int | None,
    white_threshold: int | None,
) -> CleanSettings:
    if settings is None:
        return resolve_settings(
            "flat" if preset is None else preset,
            median=median,
            spatial_radius=spatial_radius,
            color_radius=color_radius,
            pyramid_levels=pyramid_levels,
            passes=passes,
            white_threshold=white_threshold,
        )
    if not isinstance(settings, CleanSettings):
        raise TypeError("settings must be a CleanSettings instance.")
    overrides = (
        preset,
        median,
        spatial_radius,
        color_radius,
        pyramid_levels,
        passes,
        white_threshold,
    )
    if any(value is not None for value in overrides):
        raise ValueError(
            "settings cannot be combined with a preset or parameter overrides."
        )
    return settings


def odd_kernel(value: int) -> int:
    """Return an odd kernel size, or zero when median filtering is disabled."""
    if value <= 1:
        return 0
    return value if value % 2 else value + 1


def count_unique_colors(image: Image) -> int:
    """Count unique BGR colors, excluding fully transparent pixels."""
    if image.ndim != 3 or image.shape[2] < 3:
        return 0

    colors = image[:, :, :3]
    if image.shape[2] == 4:
        colors = colors[image[:, :, 3] != 0]
    if colors.size == 0:
        return 0
    colors = colors.reshape(-1, 3)
    return int(np.unique(colors, axis=0).shape[0])


def clean_image(
    image: Image,
    *,
    settings: CleanSettings | None = None,
    preset: str | None = None,
    median: int | None = None,
    spatial_radius: int | None = None,
    color_radius: int | None = None,
    pyramid_levels: int | None = None,
    passes: int | None = None,
    white_threshold: int | None = None,
) -> Image:
    """Remove small color blotches from an in-memory BGR or BGRA image.

    The input must be an unsigned 8-bit NumPy array. The returned array is new;
    the input is never modified. For BGRA inputs, alpha is copied unchanged.
    Pass either pre-validated ``settings`` or a preset with overrides, not both.
    """
    settings = _settings_from_arguments(
        settings,
        preset=preset,
        median=median,
        spatial_radius=spatial_radius,
        color_radius=color_radius,
        pyramid_levels=pyramid_levels,
        passes=passes,
        white_threshold=white_threshold,
    )
    _validate_image(image)

    alpha = image[:, :, 3].copy() if image.shape[2] == 4 else None
    cleaned = image[:, :, :3].copy()
    if alpha is not None:
        cleaned = _fill_transparent_colors(cleaned, alpha)

    kernel = odd_kernel(settings.median)
    if kernel >= 3:
        cleaned = cast(Image, cv2.medianBlur(cleaned, kernel))

    for _ in range(settings.passes):
        cleaned = cast(
            Image,
            cv2.pyrMeanShiftFiltering(
                cleaned,
                sp=settings.spatial_radius,
                sr=settings.color_radius,
                maxLevel=settings.pyramid_levels,
            ),
        )

    if settings.white_threshold is not None:
        near_white = np.all(cleaned >= settings.white_threshold, axis=2)
        cleaned[near_white] = (255, 255, 255)

    if alpha is not None:
        return np.dstack((cleaned, alpha))
    return cleaned


def _fill_transparent_colors(colors: Image, alpha: NDArray[np.uint8]) -> Image:
    """Make hidden RGB deterministic so it cannot bleed into visible edges."""
    transparent = alpha == 0
    if not np.any(transparent):
        return colors
    if np.all(transparent):
        return np.zeros_like(colors)

    mask = transparent.astype(np.uint8) * 255
    return cast(Image, cv2.inpaint(colors, mask, 3, cv2.INPAINT_TELEA))


def _validate_image(image: Image) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array.")
    if image.size == 0:
        raise ValueError("image must not be empty.")
    if image.dtype != np.uint8:
        raise ValueError("image must use the uint8 dtype.")
    if image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("image must have BGR or BGRA shape (height, width, 3|4).")
