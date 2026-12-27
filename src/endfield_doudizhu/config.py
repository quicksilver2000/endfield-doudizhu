"""Configuration types and models for the standalone read-only card tracker."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from endfield_doudizhu.paths import config_dir, models_dir


class BidThreshold(StrEnum):
    """Aggressiveness preset for grabbing landlord (夺权)."""

    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    AGGRESSIVE = "aggressive"


class ModelProfile(StrEnum):
    """Pretrained DouZero ONNX model style selectable live in the HUD."""

    ADP = "adp"
    WP = "wp"
    SL = "sl"


class Position(StrEnum):
    """Seat position in Dou Di Zhu (环带斗牌)."""

    LANDLORD = "landlord"
    LANDLORD_UP = "landlord_up"
    LANDLORD_DOWN = "landlord_down"


DEFAULT_MODELS_DIR = models_dir()
DEFAULT_RULES_CONFIG_PATH = config_dir() / "rules.yaml"


class RuleConfig(BaseModel):
    """Configurable rule toggles adapting DouZero candidate moves to 环带斗牌."""

    allow_triple_only: bool = Field(default=True, description="允许三不带（规则表：三张）。")
    allow_four_two_singles: bool = Field(default=True, description="允许四带两张。")
    allow_four_two_pairs: bool = Field(default=True, description="允许四带两对。")
    allow_airplane_only: bool = Field(default=True, description="允许飞机不带（规则表：也可不带）。")
    allow_four_two_same_singles: bool = Field(
        default=False,
        description="四带两张是否允许两张同点数（规则表要求：两张不同的单牌）。",
    )
    allow_kicker_duplicate_pair: bool = Field(
        default=False,
        description="四带两对是否允许拆一个四张充当两对相同点数（规则表要求：两个不同的对子）。",
    )
    allow_kicker_with_rocket: bool = Field(
        default=False,
        description="飞机/四带二是否允许携带大小王（王炸）。",
    )
    allow_kicker_from_quad: bool = Field(
        default=False,
        description="飞机/三带是否允许拆四张同点数（炸弹）作为附带牌。",
    )
    allow_airplane_single_duplicate: bool = Field(
        default=True,
        description="飞机带单牌时是否允许带两张同点数单牌。",
    )
    turn_order: Literal["clockwise", "counter_clockwise"] = Field(
        default="clockwise",
        description="出牌顺序：实机截图确认环带斗牌为顺时针（左→右→己）。",
    )
    turn_timeout_sec: int = Field(default=20, ge=1, description="每回合倒计时秒数（实机为 20s）。")


def load_rule_config(path: Path | None = None) -> RuleConfig:
    """Load rule configuration from YAML, returning defaults if missing."""
    import yaml

    cfg_path = path or DEFAULT_RULES_CONFIG_PATH
    if not cfg_path.is_file():
        return RuleConfig()
    raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    return RuleConfig.model_validate(raw)


class EngineConfig(BaseModel):
    """Configuration for the local ONNX DouZero inference engine."""

    models_dir: Path = Field(default=DEFAULT_MODELS_DIR, description="Directory containing DouZero .onnx models.")
    model_profile: ModelProfile = Field(
        default=ModelProfile.ADP,
        description="Selected profile: 'adp' (aggressive score), 'wp' (win-rate), or 'sl' (human).",
    )
    allow_untrained: bool = Field(
        default=False,
        description="If true, allow deterministic dummy scorer when .onnx files are missing (unit tests only).",
    )
    bid_threshold: BidThreshold = Field(
        default=BidThreshold.BALANCED,
        description="Default aggressiveness preset for grabbing landlord (夺权).",
    )
    top_k: int = Field(default=5, ge=1, le=20, description="Number of top candidate moves to return.")
    num_threads: int | None = Field(
        default=None,
        ge=1,
        description="Optional ONNX Runtime intra-op CPU thread count override.",
    )
