"""Filesystem helpers and the path-based public API."""

from __future__ import annotations

import glob
import os
import secrets
import stat
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import cv2
import numpy as np
from numpy.typing import NDArray

from deblotch.core import CleanSettings, clean_image, count_unique_colors

Image = NDArray[np.uint8]
Pathish = str | os.PathLike[str]

SUPPORTED_EXTENSIONS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)
ALPHA_EXTENSIONS = frozenset({".png", ".webp", ".tif", ".tiff"})


@dataclass(frozen=True, slots=True)
class ColorStats:
    """Unique-color counts for one cleanup operation."""

    before: int
    after: int

    @property
    def reduction_percent(self) -> float:
        if self.before == 0:
            return 0.0
        return (1.0 - (self.after / self.before)) * 100.0


@dataclass(frozen=True, slots=True)
class CleanResult:
    """Result metadata for one processed file."""

    input_path: Path
    output_path: Path
    stats: ColorStats | None = None


@dataclass(frozen=True, slots=True)
class OutputPlan:
    """One preflighted input/output pair in a batch."""

    input_path: Path
    output_path: Path


def read_image(path: Pathish) -> Image:
    """Decode an image and normalize grayscale input to BGR."""
    input_path = Path(path)
    image = cv2.imread(str(input_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not read image: {input_path}")
    if image.dtype != np.uint8:
        raise ValueError(f"Image must use the uint8 dtype: {input_path}")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 2:
        gray = image[:, :, 0]
        alpha = image[:, :, 1]
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        image = np.dstack((bgr, alpha))

    return cast(Image, image)


def write_image(path: Pathish, image: Image, *, overwrite: bool = False) -> None:
    """Encode an image atomically, preserving an existing output on failure."""
    output_path = Path(path)
    extension = output_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported output extension {extension!r}: {supported}")
    if image.ndim == 3 and image.shape[2] == 4 and extension not in ALPHA_EXTENSIONS:
        raise ValueError(
            f"{extension or 'this format'} cannot preserve the image alpha channel."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    previous_mode = _existing_mode(output_path) if overwrite else None
    temporary_path = _create_temporary_output(output_path)
    if previous_mode is not None:
        temporary_path.chmod(previous_mode)

    try:
        if not cv2.imwrite(str(temporary_path), image):
            raise ValueError(f"Could not write image: {output_path}")
        if overwrite:
            os.replace(temporary_path, output_path)
        else:
            _publish_without_replacing(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _publish_without_replacing(temporary_path: Path, output_path: Path) -> None:
    """Give the temporary file its final name without replacing an output."""
    try:
        os.link(temporary_path, output_path)
        return
    except FileExistsError as exc:
        raise _output_appeared(output_path) from exc
    except OSError:
        pass  # hard links are unsupported on some filesystems (exFAT, SMB, NFS)

    try:
        descriptor = os.open(output_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    except FileExistsError as exc:
        raise _output_appeared(output_path) from exc
    os.close(descriptor)
    os.replace(temporary_path, output_path)


def _output_appeared(output_path: Path) -> FileExistsError:
    return FileExistsError(
        f"Output appeared while processing and was not replaced: {output_path}"
    )


def is_supported_image(path: Path) -> bool:
    """Return whether a path is an existing supported image file."""
    return path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS


def collect_inputs(
    source: Pathish,
    *,
    recursive: bool = False,
    exclude_dirs: Iterable[Pathish] = (),
) -> list[Path]:
    """Collect supported images from a file, directory, or glob pattern."""
    source_text = os.path.expanduser(os.fspath(source))
    source_path = Path(source_text)
    excluded = tuple(_resolved(Path(path)) for path in exclude_dirs)

    if source_path.is_file():
        candidates = [source_path]
    elif source_path.is_dir():
        iterator = source_path.rglob("*") if recursive else source_path.glob("*")
        candidates = list(iterator)
    else:
        candidates = [
            Path(match) for match in glob.glob(source_text, recursive=recursive)
        ]

    unique: dict[Path, Path] = {}
    for candidate in candidates:
        if not is_supported_image(candidate) or _is_within_any(candidate, excluded):
            continue
        unique.setdefault(_resolved(candidate), candidate)

    return sorted(unique.values(), key=lambda path: os.fspath(path).casefold())


def plan_outputs(
    inputs: Sequence[Path],
    *,
    explicit_output: Path | None = None,
    output_dir: Path | None = None,
    source_root: Path | None = None,
    overwrite: bool = False,
) -> list[OutputPlan]:
    """Resolve and validate all batch destinations before writing anything."""
    if explicit_output is not None:
        if len(inputs) != 1:
            raise ValueError("An explicit output requires exactly one input image.")
        plans = [OutputPlan(inputs[0], explicit_output)]
    else:
        if output_dir is None:
            raise ValueError("Batch processing requires an output directory.")
        plans = [
            OutputPlan(
                input_path,
                _output_for(input_path, output_dir, source_root=source_root),
            )
            for input_path in inputs
        ]

    destinations: dict[str, OutputPlan] = {}
    for plan in plans:
        input_resolved = _resolved(plan.input_path)
        output_resolved = _resolved(plan.output_path)
        if input_resolved == output_resolved or _is_same_file(
            plan.input_path, plan.output_path
        ):
            raise ValueError(f"Input and output are the same file: {plan.input_path}")
        if plan.output_path.exists() and not overwrite:
            raise FileExistsError(
                f"Output already exists: {plan.output_path}. "
                "Set overwrite=True or use --force to replace it."
            )
        key = os.fspath(output_resolved).casefold()
        previous = destinations.get(key)
        if previous is not None:
            if _resolved(previous.output_path) == output_resolved:
                raise ValueError(
                    "Multiple inputs resolve to the same output "
                    f"{plan.output_path}: {previous.input_path} and "
                    f"{plan.input_path}"
                )
            raise ValueError(
                "Outputs differ only by letter case and collide on "
                f"case-insensitive filesystems: {previous.output_path} and "
                f"{plan.output_path}"
            )
        destinations[key] = plan

    return plans


def process_file(
    input_path: Pathish,
    output_path: Pathish,
    *,
    settings: CleanSettings | None = None,
    preset: str | None = None,
    median: int | None = None,
    spatial_radius: int | None = None,
    color_radius: int | None = None,
    pyramid_levels: int | None = None,
    passes: int | None = None,
    white_threshold: int | None = None,
    collect_stats: bool = False,
    overwrite: bool = False,
) -> CleanResult:
    """Clean one file and return metadata used by the CLI."""
    source = Path(input_path)
    destination = Path(output_path)
    plan_outputs([source], explicit_output=destination, overwrite=overwrite)

    image = read_image(source)
    before = count_unique_colors(image) if collect_stats else None
    cleaned = clean_image(
        image,
        settings=settings,
        preset=preset,
        median=median,
        spatial_radius=spatial_radius,
        color_radius=color_radius,
        pyramid_levels=pyramid_levels,
        passes=passes,
        white_threshold=white_threshold,
    )
    after = count_unique_colors(cleaned) if collect_stats else None
    write_image(destination, cleaned, overwrite=overwrite)

    stats = None
    if before is not None and after is not None:
        stats = ColorStats(before=before, after=after)
    return CleanResult(source, destination, stats)


def clean(
    input_path: Pathish,
    output_path: Pathish,
    *,
    settings: CleanSettings | None = None,
    preset: str | None = None,
    median: int | None = None,
    spatial_radius: int | None = None,
    color_radius: int | None = None,
    pyramid_levels: int | None = None,
    passes: int | None = None,
    white_threshold: int | None = None,
    overwrite: bool = False,
) -> Path:
    """Clean one image file and return its output path.

    Existing outputs are protected unless ``overwrite=True``. Input and output
    may never refer to the same file. Pass either pre-validated ``settings``
    or a preset with overrides, not both.
    """
    result = process_file(
        input_path,
        output_path,
        settings=settings,
        preset=preset,
        median=median,
        spatial_radius=spatial_radius,
        color_radius=color_radius,
        pyramid_levels=pyramid_levels,
        passes=passes,
        white_threshold=white_threshold,
        overwrite=overwrite,
    )
    return result.output_path


def _output_for(
    input_path: Path, output_dir: Path, *, source_root: Path | None
) -> Path:
    if source_root is not None:
        try:
            return output_dir / input_path.relative_to(source_root)
        except ValueError:
            pass
    return output_dir / input_path.name


def _resolved(path: Path) -> Path:
    return path.expanduser().resolve(strict=False)


def _is_same_file(first: Path, second: Path) -> bool:
    """Report whether two paths name one existing file, hard links included."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _is_within_any(path: Path, directories: tuple[Path, ...]) -> bool:
    resolved = _resolved(path)
    return any(resolved.is_relative_to(directory) for directory in directories)


def _create_temporary_output(output_path: Path) -> Path:
    """Create a sibling temporary file using the process's normal umask."""
    flags = os.O_CREAT | os.O_EXCL | os.O_RDWR
    for _ in range(100):
        candidate = output_path.with_name(
            f".{output_path.stem}.{secrets.token_hex(8)}{output_path.suffix}"
        )
        try:
            descriptor = os.open(candidate, flags, 0o666)
        except FileExistsError:
            continue
        os.close(descriptor)
        return candidate
    raise FileExistsError(f"Could not allocate a temporary output near: {output_path}")


def _existing_mode(path: Path) -> int | None:
    try:
        return stat.S_IMODE(path.stat().st_mode)
    except FileNotFoundError:
        return None
