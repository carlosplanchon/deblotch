"""Command-line interface for deblotch."""

from __future__ import annotations

import argparse
import glob
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from deblotch import __version__
from deblotch.core import PRESETS, resolve_settings
from deblotch.files import collect_inputs, plan_outputs, process_file


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser used by the console and module entry points."""
    parser = argparse.ArgumentParser(
        prog="deblotch",
        description=(
            "Remove color blotches from flat illustrations while preserving edges."
        ),
    )
    parser.add_argument(
        "input",
        help="Input file, directory, or glob pattern (for example, '*.png').",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        help="Output image path. Use --output-dir for batch processing.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory for one or more input images.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into directories and recursive glob patterns.",
    )
    parser.add_argument(
        "--preset",
        choices=tuple(PRESETS),
        default="flat",
        help="Cleanup preset (default: flat).",
    )
    parser.add_argument(
        "--median",
        type=int,
        help="Median-filter kernel size; 0 or 1 disables it.",
    )
    parser.add_argument(
        "--spatial",
        type=int,
        help="Mean-shift spatial radius (must be at least 1).",
    )
    parser.add_argument(
        "--color",
        type=int,
        help="Mean-shift color radius; higher values flatten more colors.",
    )
    parser.add_argument(
        "--levels",
        type=int,
        help="Mean-shift pyramid levels (must be between 0 and 8).",
    )
    parser.add_argument(
        "--passes",
        type=int,
        help="Number of mean-shift passes (must be at least 1).",
    )
    parser.add_argument(
        "--white-threshold",
        type=int,
        help=(
            "Snap pixels at or above this value in every channel to white "
            "(must be between 1 and 255)."
        ),
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Print unique-color counts before and after cleanup.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing output files.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run deblotch and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        settings = resolve_settings(
            args.preset,
            median=args.median,
            spatial_radius=args.spatial,
            color_radius=args.color,
            pyramid_levels=args.levels,
            passes=args.passes,
            white_threshold=args.white_threshold,
        )
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))

    if args.output is not None and args.output_dir is not None:
        parser.error("Use either OUTPUT or --output-dir, not both.")

    source_text = os.path.expanduser(args.input)
    literal_source = Path(source_text)
    source_root = literal_source if literal_source.is_dir() else None
    discovery_root = source_root
    if discovery_root is None and glob.has_magic(source_text):
        discovery_root = _glob_root(source_text)

    excluded: tuple[Path, ...] = ()
    if (
        args.output_dir is not None
        and discovery_root is not None
        and args.output_dir.expanduser()
        .resolve(strict=False)
        .is_relative_to(discovery_root.resolve(strict=False))
    ):
        excluded = (args.output_dir,)

    inputs = collect_inputs(
        args.input,
        recursive=args.recursive,
        exclude_dirs=excluded,
    )
    if not inputs:
        parser.error(f"No supported images found for: {args.input}")

    if args.output is not None and len(inputs) != 1:
        parser.error("An explicit OUTPUT requires exactly one input image.")
    if args.output is None and args.output_dir is None:
        parser.error("Provide OUTPUT for one image or --output-dir for batch mode.")

    try:
        plans = plan_outputs(
            inputs,
            explicit_output=args.output,
            output_dir=args.output_dir,
            source_root=source_root,
            overwrite=args.force,
        )
    except (FileExistsError, ValueError) as exc:
        parser.error(str(exc))

    failures = 0
    for plan in plans:
        try:
            result = process_file(
                plan.input_path,
                plan.output_path,
                settings=settings,
                collect_stats=args.stats,
                overwrite=args.force,
            )
        except Exception as exc:  # keep batch processing independent per file
            failures += 1
            print(f"error processing {plan.input_path}: {exc}", file=sys.stderr)
            continue

        print(f"{result.input_path} -> {result.output_path}")
        if result.stats is not None:
            print(
                f"  unique colors: {result.stats.before:,} -> "
                f"{result.stats.after:,} "
                f"({result.stats.reduction_percent:.1f}% reduction)"
            )

    if failures:
        print(
            f"Finished with {failures} failure(s) out of {len(plans)} file(s).",
            file=sys.stderr,
        )
        return 1

    if len(plans) > 1 or args.output is None:
        print(f"Processed {len(plans)} file(s).")
    return 0


def _glob_root(pattern: str) -> Path:
    """Return the non-pattern prefix that bounds a glob's discovery tree."""
    candidate = Path(pattern)
    while glob.has_magic(os.fspath(candidate)):
        parent = candidate.parent
        if parent == candidate:
            break
        candidate = parent
    return candidate
