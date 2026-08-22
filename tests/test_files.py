from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

import cv2
import numpy as np
import pytest

from deblotch import clean
from deblotch.files import (
    collect_inputs,
    plan_outputs,
    process_file,
    read_image,
    write_image,
)


def _write_fixture(path: Path, image: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        image = np.full((5, 5, 3), (10, 80, 200), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_read_image_normalizes_grayscale_to_bgr(tmp_path: Path) -> None:
    source = tmp_path / "gray.png"
    grayscale = np.arange(25, dtype=np.uint8).reshape(5, 5)
    _write_fixture(source, grayscale)

    image = read_image(source)

    assert image.shape == (5, 5, 3)
    np.testing.assert_array_equal(image[:, :, 0], grayscale)
    np.testing.assert_array_equal(image[:, :, 1], grayscale)
    np.testing.assert_array_equal(image[:, :, 2], grayscale)


def test_clean_file_creates_parents_and_preserves_alpha(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "nested" / "output.png"
    image = np.zeros((7, 7, 4), dtype=np.uint8)
    image[:, :, :3] = (20, 80, 180)
    image[:, :, 3] = np.arange(49, dtype=np.uint8).reshape(7, 7)
    _write_fixture(source, image)

    returned = clean(source, destination)

    assert returned == destination
    result = cv2.imread(str(destination), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(result[:, :, 3], image[:, :, 3])


def test_clean_protects_existing_output_unless_overwrite_is_enabled(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    _write_fixture(source)
    _write_fixture(destination, np.full((5, 5, 3), 99, dtype=np.uint8))
    original_bytes = destination.read_bytes()

    with pytest.raises(FileExistsError, match="Output already exists"):
        clean(source, destination)
    assert destination.read_bytes() == original_bytes

    clean(source, destination, overwrite=True)
    assert destination.read_bytes() != original_bytes


def test_clean_rejects_input_as_output_even_with_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    _write_fixture(source)
    original_bytes = source.read_bytes()

    with pytest.raises(ValueError, match="same file"):
        clean(source, source, overwrite=True)

    assert source.read_bytes() == original_bytes


def test_alpha_cannot_be_silently_written_to_jpeg(tmp_path: Path) -> None:
    image = np.zeros((3, 3, 4), dtype=np.uint8)

    with pytest.raises(ValueError, match="alpha channel"):
        write_image(tmp_path / "output.jpg", image)

    assert not (tmp_path / "output.jpg").exists()


def test_atomic_write_preserves_existing_destination_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "output.png"
    destination.write_bytes(b"existing")

    monkeypatch.setattr("deblotch.files.cv2.imwrite", lambda *_: False)

    with pytest.raises(ValueError, match="Could not write image"):
        write_image(destination, np.zeros((3, 3, 3), dtype=np.uint8))

    assert destination.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [destination]


def test_new_output_respects_process_umask(tmp_path: Path) -> None:
    destination = tmp_path / "output.png"
    previous_umask = os.umask(0o027)
    try:
        write_image(destination, np.zeros((3, 3, 3), dtype=np.uint8))
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


def test_overwrite_preserves_existing_output_mode(tmp_path: Path) -> None:
    destination = tmp_path / "output.png"
    _write_fixture(destination)
    destination.chmod(0o640)

    write_image(
        destination,
        np.full((3, 3, 3), 42, dtype=np.uint8),
        overwrite=True,
    )

    assert stat.S_IMODE(destination.stat().st_mode) == 0o640


def test_destination_created_after_preflight_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    _write_fixture(source)

    def create_racing_destination(image: np.ndarray, **_: object) -> np.ndarray:
        destination.write_bytes(b"racing writer")
        return image

    monkeypatch.setattr("deblotch.files.clean_image", create_racing_destination)

    with pytest.raises(FileExistsError, match="appeared while processing"):
        process_file(source, destination)

    assert destination.read_bytes() == b"racing writer"


def _unsupported_link(*_: object, **__: object) -> None:
    raise OSError(errno.EPERM, "hard links are not supported")


def test_write_falls_back_when_hard_links_are_unsupported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "output.png"
    monkeypatch.setattr("deblotch.files.os.link", _unsupported_link)

    write_image(destination, np.full((3, 3, 3), 42, dtype=np.uint8))

    assert cv2.imread(str(destination)) is not None
    assert list(tmp_path.iterdir()) == [destination]


def test_hard_link_fallback_still_refuses_racing_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "output.png"
    destination.write_bytes(b"racing writer")
    monkeypatch.setattr("deblotch.files.os.link", _unsupported_link)

    with pytest.raises(FileExistsError, match="appeared while processing"):
        write_image(destination, np.zeros((3, 3, 3), dtype=np.uint8))

    assert destination.read_bytes() == b"racing writer"
    assert list(tmp_path.iterdir()) == [destination]


def test_collect_inputs_is_recursive_deterministic_and_excludes_output(
    tmp_path: Path,
) -> None:
    source = tmp_path / "assets"
    output = source / "cleaned"
    _write_fixture(source / "b.PNG")
    _write_fixture(source / "nested" / "a.jpg")
    _write_fixture(output / "old.png")
    (source / "notes.txt").write_text("not an image")

    assert collect_inputs(source, exclude_dirs=(output,)) == [source / "b.PNG"]
    assert collect_inputs(source, recursive=True, exclude_dirs=(output,)) == [
        source / "b.PNG",
        source / "nested" / "a.jpg",
    ]


def test_plan_outputs_preserves_directory_layout(tmp_path: Path) -> None:
    source = tmp_path / "assets"
    inputs = [source / "one.png", source / "nested" / "two.png"]
    output = tmp_path / "cleaned"

    plans = plan_outputs(inputs, output_dir=output, source_root=source)

    assert [plan.output_path for plan in plans] == [
        output / "one.png",
        output / "nested" / "two.png",
    ]


def test_plan_outputs_detects_flattened_glob_collisions(tmp_path: Path) -> None:
    inputs = [tmp_path / "a" / "same.png", tmp_path / "b" / "same.png"]

    with pytest.raises(ValueError, match="same output"):
        plan_outputs(inputs, output_dir=tmp_path / "cleaned")


def test_plan_outputs_rejects_outputs_differing_only_by_letter_case(
    tmp_path: Path,
) -> None:
    inputs = [tmp_path / "a" / "logo.png", tmp_path / "b" / "LOGO.PNG"]

    with pytest.raises(ValueError, match="case-insensitive filesystems"):
        plan_outputs(inputs, output_dir=tmp_path / "cleaned")


def test_plan_outputs_rejects_output_hard_linked_to_the_input(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    alias = tmp_path / "alias.png"
    _write_fixture(source)
    os.link(source, alias)

    with pytest.raises(ValueError, match="same file"):
        plan_outputs([source], explicit_output=alias, overwrite=True)


def test_process_file_returns_optional_stats(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    image = np.zeros((5, 5, 3), dtype=np.uint8)
    image[:, :2] = (1, 2, 3)
    image[:, 2:] = (4, 5, 6)
    _write_fixture(source, image)

    result = process_file(source, destination, collect_stats=True)

    assert result.stats is not None
    assert result.stats.before == 2
    assert result.stats.after <= result.stats.before


def test_read_image_rejects_corrupt_file(tmp_path: Path) -> None:
    source = tmp_path / "broken.png"
    source.write_text("not a png")

    with pytest.raises(ValueError, match="Could not read image"):
        read_image(source)


def test_read_image_rejects_16_bit_input(tmp_path: Path) -> None:
    source = tmp_path / "sixteen-bit.png"
    image = np.full((3, 3, 3), 1024, dtype=np.uint16)
    _write_fixture(source, image)

    with pytest.raises(ValueError, match="uint8 dtype"):
        read_image(source)
