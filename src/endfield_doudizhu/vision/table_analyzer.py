"""Full-table visual analyzer extracting stage, cards, badges, buttons, and error toast."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from numpy.typing import NDArray

from endfield_doudizhu.paths import buttons_dir
from endfield_doudizhu.vision.card_detector import CardDetector, DetectedCard, TemplateCardDetector
from endfield_doudizhu.vision.roi_config import RoiRect, TableRoiConfig, load_roi_config

SeatName = Literal["self", "left", "right"]
TableStage = Literal["bidding", "my_turn", "waiting", "settled", "idle"]

DEFAULT_BUTTONS_TEMPLATE_DIR = buttons_dir()


@dataclass(frozen=True, slots=True)
class TableObservation:
    """Single-frame visual perception output mapped to 1280x720 coordinates."""

    stage: TableStage
    hand_cards: list[DetectedCard]
    bottom_cards: list[DetectedCard]
    left_played: list[DetectedCard]
    right_played: list[DetectedCard]
    left_passed: bool
    right_passed: bool
    landlord_seat: SeatName | None
    play_button_active: bool
    error_toast_visible: bool
    frame_size: tuple[int, int]
    pass_button_visible: bool = True

    def hand_ranks(self) -> list[int]:
        """Return recognized hand card ranks in descending/left-to-right display order."""
        return [c.rank for c in self.hand_cards]

    def raised_ranks(self) -> list[int]:
        """Return ranks of currently lifted/selected cards in hand."""
        return [c.rank for c in self.hand_cards if c.raised]


def _normalize_frame(image: NDArray[Any], ref_w: int = 1280, ref_h: int = 720) -> NDArray[Any]:
    h, w = image.shape[:2]
    if w == ref_w and h == ref_h:
        return image
    return cv2.resize(image, (ref_w, ref_h), interpolation=cv2.INTER_AREA)


def _read_template(path: Path) -> NDArray[Any] | None:
    if not path.is_file():
        return None
    raw = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(raw, cv2.IMREAD_COLOR)


def _classify_badge(patch: NDArray[Any]) -> Literal["landlord", "farmer", "none"]:
    if patch.size == 0:
        return "none"
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Green shield = landlord (军阀); yellow crossed-pickaxes = farmer (拓荒者)
    green_px = int(((hsv[:, :, 0] >= 40) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 80)).sum())
    yellow_px = int(((hsv[:, :, 0] >= 20) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 160) & (hsv[:, :, 2] > 160)).sum())
    if green_px >= 400 and green_px > yellow_px * 2:
        return "landlord"
    if yellow_px >= 400 and yellow_px > green_px * 2:
        return "farmer"
    return "none"


def _analyze_action_button(patch: NDArray[Any]) -> tuple[Literal["bid", "play_active", "play_dim", "none"], int, int]:
    """Classify bottom-right primary button using HSV color distribution."""
    if patch.size == 0:
        return "none", 0, 0
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Bright green = 夺权 (bidding stage)
    green_px = int(((hsv[:, :, 0] >= 38) & (hsv[:, :, 0] <= 75) & (hsv[:, :, 1] > 100) & (hsv[:, :, 2] > 110)).sum())
    # Bright vivid yellow = 出牌 (highlighted / clickable)
    bright_yellow_px = int(
        ((hsv[:, :, 0] >= 22) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 180) & (hsv[:, :, 2] > 180)).sum()
    )
    # Dim olive-yellow = 出牌 (unselected / disabled appearance)
    olive_px = int(
        (
            (hsv[:, :, 0] >= 22)
            & (hsv[:, :, 0] <= 40)
            & (hsv[:, :, 1] > 70)
            & (hsv[:, :, 2] >= 75)
            & (hsv[:, :, 2] <= 175)
        ).sum()
    )

    if green_px >= 3000:
        return "bid", green_px, bright_yellow_px
    if bright_yellow_px >= 3000:
        return "play_active", green_px, bright_yellow_px
    if olive_px >= 3000:
        return "play_dim", green_px, bright_yellow_px
    return "none", green_px, bright_yellow_px


class TableAnalyzer:
    """Analyze a single game frame using calibrated ROIs and a pluggable :class:`CardDetector`."""

    def __init__(
        self,
        roi_config: TableRoiConfig | None = None,
        card_detector: CardDetector | None = None,
        buttons_dir: Path | None = None,
    ) -> None:
        self.roi_config = roi_config or load_roi_config()
        self.card_detector = card_detector or TemplateCardDetector()
        self.buttons_dir = buttons_dir or DEFAULT_BUTTONS_TEMPLATE_DIR
        self._opponent_pass_tpl: NDArray[Any] | None = None
        tpl = _read_template(self.buttons_dir / "opponent_pass.png")
        if tpl is not None:
            self._opponent_pass_tpl = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        self._settlement_hdr_tpl: NDArray[Any] | None = None
        sh = _read_template(self.buttons_dir / "settlement_header.png")
        if sh is not None:
            self._settlement_hdr_tpl = cv2.cvtColor(sh, cv2.COLOR_BGR2GRAY)
        self._btn_continue_tpl: NDArray[Any] | None = None
        bc = _read_template(self.buttons_dir / "btn_continue.png")
        if bc is not None:
            self._btn_continue_tpl = cv2.cvtColor(bc, cv2.COLOR_BGR2GRAY)

    def _crop_slot(self, frame: NDArray[Any], name: str) -> tuple[RoiRect, NDArray[Any]] | None:
        rect = self.roi_config.get_slot(name)
        if rect is None:
            return None
        return rect, rect.crop(frame)

    def _detect_passed(self, frame: NDArray[Any], slot_name: str) -> bool:
        if self._opponent_pass_tpl is None:
            return False
        slot = self._crop_slot(frame, slot_name)
        if slot is None:
            return False
        _, patch = slot
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        th, tw = self._opponent_pass_tpl.shape[:2]
        if th > gray.shape[0] or tw > gray.shape[1]:
            return False
        score = float(cv2.matchTemplate(gray, self._opponent_pass_tpl, cv2.TM_CCOEFF_NORMED).max())
        return score >= 0.72

    def _detect_error_toast(self, frame: NDArray[Any]) -> bool:
        """Detect the semi-transparent ``选择的牌型不符合规则`` banner near the top ring."""
        slot = self._crop_slot(frame, "error_toast")
        if slot is None:
            return False
        _, patch = slot
        if patch.size == 0:
            return False
        # The toast banner is a bright-text, low-saturation horizontal bar overlaying the ring edge.
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        # Check for dense crisp white text pixels inside a muted gray translucent box.
        mid_row = gray[gray.shape[0] // 4 : (gray.shape[0] * 3) // 4, :]
        white_text = int(((mid_row > 225) & (hsv[gray.shape[0] // 4 : (gray.shape[0] * 3) // 4, :, 1] < 35)).sum())
        gray_bg = int(
            ((mid_row >= 65) & (mid_row <= 135) & (hsv[gray.shape[0] // 4 : (gray.shape[0] * 3) // 4, :, 1] < 45)).sum()
        )
        return white_text >= 180 and gray_bg >= 1800

    def _detect_settlement(self, frame: NDArray[Any]) -> bool:
        """Detect the ``环带斗牌 结算`` screen before button-color checks so yellow 再来一局 isn't mistaken for 出牌."""
        checks = [
            ("settlement_banner", self._settlement_hdr_tpl, 0.78),
            ("btn_continue", self._btn_continue_tpl, 0.80),
        ]
        for slot_name, tpl, thresh in checks:
            if tpl is None:
                continue
            slot = self._crop_slot(frame, slot_name)
            if slot is None:
                continue
            gray = cv2.cvtColor(slot[1], cv2.COLOR_BGR2GRAY)
            th, tw = tpl.shape[:2]
            if th <= gray.shape[0] and tw <= gray.shape[1]:
                score = float(cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED).max())
                if score >= thresh:
                    return True
        return False

    def _detect_pass_button(self, frame: NDArray[Any]) -> bool:
        """Detect the bottom-left ``放弃`` / ``不出`` button (normal gray or orange-unbeatable)."""
        slot = self._crop_slot(frame, "btn_pass")
        if slot is None:
            return True
        patch = slot[1]
        if patch.size == 0:
            return True
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        dark_neutral_ratio = float(((hsv[:, :, 1] < 45) & (hsv[:, :, 2] >= 25) & (hsv[:, :, 2] <= 125)).mean())
        warm_orange_ratio = float(
            ((hsv[:, :, 0] >= 5) & (hsv[:, :, 0] <= 28) & (hsv[:, :, 1] >= 70) & (hsv[:, :, 2] >= 90)).mean()
        )
        return dark_neutral_ratio >= 0.40 or warm_orange_ratio >= 0.40

    def _has_card_table_controls(self, frame: NDArray[Any]) -> bool:
        """Guard against mistaking lobby / mode-select yellow ``开始匹配`` for in-game ``出牌``."""
        return self._detect_pass_button(frame)

    def analyze(self, image: NDArray[Any], *, detect_cards: bool = True) -> TableObservation:
        """Analyze a BGR frame and return a :class:`TableObservation` in 1280x720 space."""
        raw_h, raw_w = image.shape[:2]
        frame = _normalize_frame(image, self.roi_config.reference_width, self.roi_config.reference_height)

        if self._detect_settlement(frame):
            return TableObservation(
                stage="settled",
                hand_cards=[],
                bottom_cards=[],
                left_played=[],
                right_played=[],
                left_passed=False,
                right_passed=False,
                landlord_seat=None,
                play_button_active=False,
                error_toast_visible=False,
                frame_size=(raw_w, raw_h),
                pass_button_visible=False,
            )

        hand_cards: list[DetectedCard] = []
        bottom_cards: list[DetectedCard] = []
        left_played: list[DetectedCard] = []
        right_played: list[DetectedCard] = []

        if detect_cards:
            hand_roi = self.roi_config.get_slot("my_hand")
            if hand_roi is not None:
                hand_cards = self.card_detector.detect_cards(
                    frame,
                    hand_roi,
                    is_hand=True,
                    scales=(1.0,),
                    threshold=0.80,
                )

        on_table_for_btn = (
            (bool(hand_cards) or self._has_card_table_controls(frame))
            if detect_cards
            else (self._has_card_table_controls(frame))
        )
        btn_state: Literal["bid", "play_active", "play_dim", "none"] = "none"
        btn_slot = self._crop_slot(frame, "btn_play") or self._crop_slot(frame, "btn_bid")
        if btn_slot is not None and on_table_for_btn:
            btn_state, _, _ = _analyze_action_button(btn_slot[1])

        if btn_state == "bid":
            stage: TableStage = "bidding"
            play_active = False
        elif btn_state == "play_active":
            stage = "my_turn"
            play_active = True
        elif btn_state == "play_dim":
            stage = "my_turn"
            play_active = False
        else:
            stage = "waiting"
            play_active = False

        on_table = (
            (bool(hand_cards) or stage in ("bidding", "my_turn"))
            if detect_cards
            else (stage in ("bidding", "my_turn") or on_table_for_btn)
        )

        # Detect landlord badge (green shield) only when actually on the card table past bidding.
        landlord_seat: SeatName | None = None
        if on_table and stage != "bidding":
            for seat in ("self", "left", "right"):
                slot = self._crop_slot(frame, f"landlord_badge_{seat}")
                if slot is not None and _classify_badge(slot[1]) == "landlord":
                    landlord_seat = seat
                    break

        left_passed = self._detect_passed(frame, "left_played") if on_table and stage != "bidding" else False
        right_passed = self._detect_passed(frame, "right_played") if on_table and stage != "bidding" else False
        pass_button_visible = self._detect_pass_button(frame) if stage == "my_turn" else False
        error_toast = self._detect_error_toast(frame) if stage == "my_turn" else False

        if detect_cards and on_table and stage != "bidding":
            bottom_roi = self.roi_config.get_slot("bottom_cards")
            if bottom_roi is not None:
                bottom_cards = self.card_detector.detect_cards(
                    frame,
                    bottom_roi,
                    is_hand=False,
                    scales=(0.80,),
                    threshold=0.82,
                )
            left_roi = self.roi_config.get_slot("left_played")
            if left_roi is not None and not left_passed:
                left_played = self.card_detector.detect_cards(
                    frame,
                    left_roi,
                    is_hand=False,
                    scales=(0.56, 0.62, 0.66),
                    threshold=0.63,
                )
            right_roi = self.roi_config.get_slot("right_played")
            if right_roi is not None and not right_passed:
                right_played = self.card_detector.detect_cards(
                    frame,
                    right_roi,
                    is_hand=False,
                    scales=(0.56, 0.62, 0.66),
                    threshold=0.63,
                )

        return TableObservation(
            stage=stage,
            hand_cards=hand_cards,
            bottom_cards=bottom_cards,
            left_played=left_played,
            right_played=right_played,
            left_passed=left_passed,
            right_passed=right_passed,
            landlord_seat=landlord_seat,
            play_button_active=play_active,
            error_toast_visible=error_toast,
            frame_size=(raw_w, raw_h),
            pass_button_visible=pass_button_visible,
        )
