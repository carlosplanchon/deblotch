"""Public API for :mod:`deblotch`."""

from importlib.metadata import PackageNotFoundError, version

from deblotch.core import PRESETS, CleanSettings, clean_image, resolve_settings
from deblotch.files import clean

try:
    __version__ = version("deblotch")
except PackageNotFoundError:  # pragma: no cover - only when imported without install
    __version__ = "0+unknown"

__all__ = [
    "PRESETS",
    "CleanSettings",
    "__version__",
    "clean",
    "clean_image",
    "resolve_settings",
]
