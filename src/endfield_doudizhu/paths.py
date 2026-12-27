"""Runtime resource path resolution supporting both source runs and PyInstaller bundles."""

from __future__ import annotations

import sys
from pathlib import Path


def get_bundle_root() -> Path:
    """Return the root directory containing ``assets/``, ``config/``, and ``models/``."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            return Path(meipass)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def assets_dir() -> Path:
    """Return the bundled ``assets/`` directory."""
    return get_bundle_root() / "assets"


def cards_dir() -> Path:
    """Return the card template image directory."""
    return assets_dir() / "cards"


def buttons_dir() -> Path:
    """Return the button/banner template image directory."""
    return assets_dir() / "buttons"


def config_dir() -> Path:
    """Return the bundled ``config/`` directory."""
    return get_bundle_root() / "config"


def models_dir() -> Path:
    """Return the bundled ONNX ``models/`` directory."""
    return get_bundle_root() / "models"
