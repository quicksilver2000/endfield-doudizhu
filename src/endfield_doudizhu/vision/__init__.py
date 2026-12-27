"""Vision utilities, ROI configuration, card detection, and table analysis."""

from endfield_doudizhu.vision.card_detector import (
    DEFAULT_CARDS_TEMPLATE_DIR,
    CardDetector,
    DetectedCard,
    TemplateCardDetector,
)
from endfield_doudizhu.vision.roi_config import (
    DEFAULT_ROI_CONFIG_PATH,
    DEFAULT_ROI_SLOTS,
    RoiRect,
    TableRoiConfig,
    load_roi_config,
    save_roi_config,
)
from endfield_doudizhu.vision.table_analyzer import (
    DEFAULT_BUTTONS_TEMPLATE_DIR,
    SeatName,
    TableAnalyzer,
    TableObservation,
    TableStage,
)

__all__ = [
    "DEFAULT_BUTTONS_TEMPLATE_DIR",
    "DEFAULT_CARDS_TEMPLATE_DIR",
    "DEFAULT_ROI_CONFIG_PATH",
    "DEFAULT_ROI_SLOTS",
    "CardDetector",
    "DetectedCard",
    "RoiRect",
    "SeatName",
    "TableAnalyzer",
    "TableObservation",
    "TableRoiConfig",
    "TableStage",
    "TemplateCardDetector",
    "load_roi_config",
    "save_roi_config",
]
