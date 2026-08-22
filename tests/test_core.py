from __future__ import annotations

import numpy as np
import pytest

from deblotch.core import (
    PRESETS,
    CleanSettings,
    clean_image,
    count_unique_colors,
    odd_kernel,
    resolve_settings,
)


def test_presets_match_the_documented_defaults() -> None:
    assert PRESETS == {
        "subtle": CleanSettings(3, 8, 12, 1, 1),
        "flat": CleanSettings(3, 10, 18, 1, 1),
        "aggressive": CleanSettings(3, 12, 28, 1, 1),
    }


def test_resolve_settings_applies_overrides_without_mutating_preset() -> None:
    resolved = resolve_settings("subtle", color_radius=42, median=0)

    assert resolved.color_radius == 42
    assert resolved.median == 0
    assert PRESETS["subtle"] == CleanSettings(3, 8, 12, 1, 1)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"median": -1}, "median must be at least 0"),
        ({"spatial_radius": 0}, "spatial_radius must be at least 1"),
        ({"color_radius": 0}, "color_radius must be at least 1"),
        ({"pyramid_levels": -1}, "pyramid_levels must be at least 0"),
        ({"pyramid_levels": 9}, "pyramid_levels must be at most 8"),
        ({"passes": 0}, "passes must be at least 1"),
        ({"white_threshold": 0}, "white_threshold must be at least 1"),
        ({"white_threshold": 256}, "white_threshold must be at most 255"),
    ],
)
def test_settings_reject_invalid_values(kwargs: dict[str, int], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_settings(**kwargs)


def test_settings_reject_boolean_as_integer() -> None:
    with pytest.raises(TypeError, match="passes must be an integer"):
        resolve_settings(passes=True)


def test_unknown_preset_has_a_clear_error() -> None:
    with pytest.raises(ValueError, match="Unknown preset 'unknown'"):
        resolve_settings("unknown")


@pytest.mark.parametrize("value, expected", [(0, 0), (1, 0), (2, 3), (3, 3), (4, 5)])
def test_odd_kernel(value: int, expected: int) -> None:
    assert odd_kernel(value) == expected


@pytest.mark.parametrize(
    ("image", "error", "message"),
    [
        (None, TypeError, "NumPy array"),
        (np.empty((0, 0, 3), dtype=np.uint8), ValueError, "must not be empty"),
        (np.zeros((3, 3, 3), dtype=np.float32), ValueError, "uint8"),
        (np.zeros((3, 3), dtype=np.uint8), ValueError, "BGR or BGRA"),
        (np.zeros((3, 3, 2), dtype=np.uint8), ValueError, "BGR or BGRA"),
    ],
)
def test_clean_image_validates_input(
    image: object, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        clean_image(image)  # type: ignore[arg-type]


def test_clean_image_does_not_mutate_input_and_preserves_alpha() -> None:
    generator = np.random.default_rng(7)
    image = generator.integers(0, 256, size=(9, 9, 4), dtype=np.uint8)
    original = image.copy()

    cleaned = clean_image(image, preset="subtle")

    assert cleaned.shape == image.shape
    assert cleaned.dtype == np.uint8
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(cleaned[:, :, 3], image[:, :, 3])


def test_fully_transparent_rgb_cannot_bleed_into_visible_pixels() -> None:
    alpha = np.zeros((9, 9), dtype=np.uint8)
    alpha[3:6, 3:6] = 255
    hidden_black = np.zeros((9, 9, 4), dtype=np.uint8)
    hidden_white = np.full((9, 9, 4), 255, dtype=np.uint8)
    for image in (hidden_black, hidden_white):
        image[:, :, 3] = alpha
        image[3:6, 3:6, :3] = (10, 40, 220)

    black_result = clean_image(hidden_black)
    white_result = clean_image(hidden_white)

    np.testing.assert_array_equal(
        black_result[alpha != 0, :3],
        white_result[alpha != 0, :3],
    )


def test_clean_image_accepts_prevalidated_settings() -> None:
    image = np.full((3, 3, 3), (250, 251, 252), dtype=np.uint8)
    settings = CleanSettings(
        median=0,
        spatial_radius=1,
        color_radius=1,
        pyramid_levels=0,
        white_threshold=250,
    )

    assert np.all(clean_image(image, settings=settings) == 255)


def test_clean_image_rejects_settings_combined_with_overrides() -> None:
    image = np.zeros((3, 3, 3), dtype=np.uint8)
    settings = CleanSettings()

    with pytest.raises(ValueError, match="cannot be combined"):
        clean_image(image, settings=settings, preset="subtle")
    with pytest.raises(ValueError, match="cannot be combined"):
        clean_image(image, settings=settings, color_radius=5)


def test_clean_image_rejects_settings_of_the_wrong_type() -> None:
    image = np.zeros((3, 3, 3), dtype=np.uint8)

    with pytest.raises(TypeError, match="CleanSettings instance"):
        clean_image(image, settings={"median": 3})  # type: ignore[arg-type]


def test_clean_image_snaps_only_near_white_pixels() -> None:
    near_white = np.full((3, 3, 3), (250, 251, 252), dtype=np.uint8)
    below_threshold = np.full((3, 3, 3), (249, 255, 255), dtype=np.uint8)

    snapped = clean_image(
        near_white,
        median=0,
        spatial_radius=1,
        color_radius=1,
        pyramid_levels=0,
        white_threshold=250,
    )
    unchanged = clean_image(
        below_threshold,
        median=0,
        spatial_radius=1,
        color_radius=1,
        pyramid_levels=0,
        white_threshold=250,
    )

    assert np.all(snapped == 255)
    np.testing.assert_array_equal(unchanged, below_threshold)


def test_clean_image_rounds_even_kernel_and_honors_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, object] = {"kernel": None, "mean_shift": 0}

    def fake_median(image: np.ndarray, kernel: int) -> np.ndarray:
        calls["kernel"] = kernel
        return image.copy()

    def fake_mean_shift(
        image: np.ndarray, *, sp: int, sr: int, maxLevel: int
    ) -> np.ndarray:
        assert (sp, sr, maxLevel) == (7, 11, 0)
        calls["mean_shift"] = int(calls["mean_shift"]) + 1
        return image.copy()

    monkeypatch.setattr("deblotch.core.cv2.medianBlur", fake_median)
    monkeypatch.setattr("deblotch.core.cv2.pyrMeanShiftFiltering", fake_mean_shift)

    image = np.zeros((3, 3, 3), dtype=np.uint8)
    clean_image(
        image,
        median=4,
        spatial_radius=7,
        color_radius=11,
        pyramid_levels=0,
        passes=2,
    )

    assert calls == {"kernel": 5, "mean_shift": 2}


def test_unique_color_count_ignores_alpha_values() -> None:
    image = np.array(
        [
            [[1, 2, 3, 0], [1, 2, 3, 255]],
            [[4, 5, 6, 0], [4, 5, 6, 127]],
        ],
        dtype=np.uint8,
    )

    assert count_unique_colors(image) == 2


def test_unique_color_count_excludes_fully_transparent_pixels() -> None:
    image = np.array(
        [[[1, 2, 3, 0], [4, 5, 6, 0], [7, 8, 9, 255]]],
        dtype=np.uint8,
    )

    assert count_unique_colors(image) == 1
