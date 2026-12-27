"""Typed 1280x720 ROI configuration model and YAML serialization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from numpy.typing import NDArray
from pydantic import BaseModel, Field

from endfield_doudizhu.paths import config_dir

DEFAULT_ROI_CONFIG_PATH = config_dir() / "roi_config.yaml"

DEFAULT_ROI_SLOTS: tuple[str, ...] = (
    "my_hand",
    "bottom_cards",
    "left_played",
    "right_played",
    "my_played",
    "landlord_badge_self",
    "landlord_badge_left",
    "landlord_badge_right",
    "left_count",
    "right_count",
    "self_count",
    "btn_bid",
    "btn_pass_bid",
    "btn_play",
    "btn_pass",
    "btn_hint",
    "turn_timer",
    "error_toast",
    "btn_continue",
    "settlement_banner",
)


class RoiRect(BaseModel):
    """Axis-aligned rectangle ``[x, y, w, h]`` in reference pixel coordinates."""

    x: int = Field(ge=0)
    y: int = Field(ge=0)
    w: int = Field(gt=0)
    h: int = Field(gt=0)

    def center(self) -> tuple[int, int]:
        """Return the integer center point ``(cx, cy)`` of this rectangle."""
        return (self.x + self.w // 2, self.y + self.h // 2)

    def as_tuple(self) -> tuple[int, int, int, int]:
        """Return ``(x, y, w, h)`` tuple."""
        return (self.x, self.y, self.w, self.h)

    def crop(self, image: NDArray[Any]) -> NDArray[Any]:
        """Crop ``image`` (H x W x C or H x W) using this rectangle."""
        height, width = image.shape[:2]
        x1 = max(0, min(self.x, width))
        y1 = max(0, min(self.y, height))
        x2 = max(x1, min(self.x + self.w, width))
        y2 = max(y1, min(self.y + self.h, height))
        return image[y1:y2, x1:x2]

    def scale(self, src_w: int, src_h: int, dst_w: int = 1280, dst_h: int = 720) -> RoiRect:
        """Scale this rectangle from ``(src_w, src_h)`` to ``(dst_w, dst_h)``."""
        if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
            raise ValueError("Source and destination dimensions must be positive.")
        sx = dst_w / src_w
        sy = dst_h / src_h
        nx = max(0, round(self.x * sx))
        ny = max(0, round(self.y * sy))
        nw = max(1, round(self.w * sx))
        nh = max(1, round(self.h * sy))
        return RoiRect(x=nx, y=ny, w=nw, h=nh)


def _default_slots() -> dict[str, RoiRect | None]:
    return {name: None for name in DEFAULT_ROI_SLOTS}


class TableRoiConfig(BaseModel):
    """Collection of named table ROI slots calibrated at 1280x720."""

    reference_width: int = Field(default=1280, gt=0)
    reference_height: int = Field(default=720, gt=0)
    calibrated: bool = Field(default=False)
    slots: dict[str, RoiRect | None] = Field(default_factory=_default_slots)

    def missing_slots(self) -> list[str]:
        """Return names of slots that have not been calibrated yet."""
        return [name for name, rect in self.slots.items() if rect is None]

    def get_slot(self, name: str) -> RoiRect | None:
        """Return the configured rectangle for ``name``, or ``None`` if unset."""
        return self.slots.get(name)


def load_roi_config(path: Path | None = None) -> TableRoiConfig:
    """Load ROI configuration from YAML; returns uncalibrated defaults if file is missing."""
    cfg_path = path or DEFAULT_ROI_CONFIG_PATH
    if not cfg_path.is_file():
        return TableRoiConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    config = TableRoiConfig.model_validate(raw)
    # Ensure any newly introduced default slots are present.
    for slot_name in DEFAULT_ROI_SLOTS:
        config.slots.setdefault(slot_name, None)
    return config


def save_roi_config(config: TableRoiConfig, path: Path | None = None) -> None:
    """Persist ROI configuration to YAML with clean formatting."""
    cfg_path = path or DEFAULT_ROI_CONFIG_PATH
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "reference_width": config.reference_width,
        "reference_height": config.reference_height,
        "calibrated": config.calibrated,
        "slots": {name: (None if rect is None else rect.model_dump()) for name, rect in config.slots.items()},
    }
    cfg_path.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
