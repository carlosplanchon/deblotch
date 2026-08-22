from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from deblotch import __version__, clean, clean_image, resolve_settings
from deblotch.cli import main


def _write_fixture(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = np.full((5, 5, 3), (20, 90, 180), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)


def test_public_api_is_importable() -> None:
    assert callable(clean)
    assert callable(clean_image)
    assert callable(resolve_settings)
    assert __version__ != "0+unknown"


def test_importing_dunder_main_does_not_run_cli() -> None:
    importlib.import_module("deblotch.__main__")


def test_single_file_cli_and_stats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    _write_fixture(source)

    exit_code = main([str(source), str(destination), "--stats"])

    assert exit_code == 0
    assert destination.exists()
    output = capsys.readouterr()
    assert f"{source} -> {destination}" in output.out
    assert "unique colors:" in output.out
    assert output.err == ""


def test_cli_protects_output_and_force_replaces_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    _write_fixture(source)
    _write_fixture(destination)

    with pytest.raises(SystemExit) as raised:
        main([str(source), str(destination)])
    assert raised.value.code == 2
    assert "use --force" in capsys.readouterr().err

    assert main([str(source), str(destination), "--force"]) == 0


def test_recursive_batch_preserves_layout_and_skips_output_tree(
    tmp_path: Path,
) -> None:
    source = tmp_path / "assets"
    output = source / "cleaned"
    _write_fixture(source / "one.png")
    _write_fixture(source / "nested" / "two.png")
    _write_fixture(output / "previous.png")

    exit_code = main(
        [str(source), "--output-dir", str(output), "--recursive", "--force"]
    )

    assert exit_code == 0
    assert (output / "one.png").exists()
    assert (output / "nested" / "two.png").exists()
    assert not (output / "cleaned" / "previous.png").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--passes", "0"],
        ["--spatial", "0"],
        ["--levels", "-1"],
        ["--levels", "9"],
        ["--white-threshold", "0"],
        ["--white-threshold", "256"],
    ],
)
def test_cli_rejects_invalid_cleanup_parameters(
    tmp_path: Path, arguments: list[str]
) -> None:
    source = tmp_path / "source.png"
    destination = tmp_path / "output.png"
    _write_fixture(source)

    with pytest.raises(SystemExit) as raised:
        main([str(source), str(destination), *arguments])

    assert raised.value.code == 2
    assert not destination.exists()


def test_cli_detects_glob_collisions_before_writing(tmp_path: Path) -> None:
    _write_fixture(tmp_path / "a" / "same.png")
    _write_fixture(tmp_path / "b" / "same.png")
    output = tmp_path / "output"

    with pytest.raises(SystemExit) as raised:
        main([str(tmp_path / "*" / "*.png"), "--output-dir", str(output)])

    assert raised.value.code == 2
    assert not output.exists()


def test_batch_continues_after_one_image_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = tmp_path / "assets"
    output = tmp_path / "cleaned"
    _write_fixture(source / "good.png")
    (source / "broken.png").write_text("not a png")

    exit_code = main([str(source), "--output-dir", str(output)])

    assert exit_code == 1
    assert (output / "good.png").exists()
    assert not (output / "broken.png").exists()
    captured = capsys.readouterr()
    assert "error processing" in captured.err
    assert "Finished with 1 failure(s) out of 2 file(s)." in captured.err


def test_output_directory_may_be_an_ancestor_of_input_directory(
    tmp_path: Path,
) -> None:
    output = tmp_path / "assets"
    source = output / "raw"
    _write_fixture(source / "image.png")

    exit_code = main([str(source), "--output-dir", str(output)])

    assert exit_code == 0
    assert (output / "image.png").exists()


def test_module_entry_point_displays_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "deblotch", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0
    assert result.stdout.startswith("usage: deblotch")
    assert result.stderr == ""


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["--version"])

    assert raised.value.code == 0
    assert capsys.readouterr().out.strip() == f"deblotch {__version__}"
