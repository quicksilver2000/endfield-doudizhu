"""End-to-end tests for StandaloneAdvisor frame processing and live HUD controls."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from endfield_doudizhu.app import StandaloneAdvisor
from endfield_doudizhu.config import BidThreshold, ModelProfile
from endfield_doudizhu.engine import parse_cards
from endfield_doudizhu.state import GameTracker
from endfield_doudizhu.vision import DetectedCard, RoiRect, TableObservation


def _obs(
    stage: str,
    ranks: list[int],
    *,
    landlord_seat: str | None = None,
    right_played: list[int] | None = None,
    pass_button_visible: bool = True,
) -> TableObservation:
    return TableObservation(
        stage=stage,  # type: ignore[arg-type]
        hand_cards=[
            DetectedCard(
                rank=r, box=RoiRect(x=320 + i * 35, y=462, w=30, h=31), center=(335 + i * 35, 510), confidence=0.98
            )
            for i, r in enumerate(ranks)
        ],
        bottom_cards=[],
        left_played=[],
        right_played=[
            DetectedCard(
                rank=r, box=RoiRect(x=700 + i * 24, y=240, w=24, h=26), center=(712 + i * 24, 253), confidence=0.9
            )
            for i, r in enumerate(right_played or [])
        ],
        left_passed=False,
        right_passed=False,
        landlord_seat=landlord_seat,  # type: ignore[arg-type]
        play_button_active=False,
        error_toast_visible=False,
        frame_size=(1280, 720),
        pass_button_visible=pass_button_visible,
    )


class ScriptedAnalyzer:
    def __init__(self, items: list[TableObservation]) -> None:
        self._items = items
        self._idx = 0

    def analyze(self, frame: Any, *, detect_cards: bool = True) -> TableObservation:
        obs = self._items[min(self._idx, len(self._items) - 1)]
        self._idx += 1
        return obs


def test_advisor_bid_rebid_play_controls_and_reset(tmp_path: Path) -> None:
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    borderline = parse_cards("2 2 A A K 9 8 7 6 5 5 4 4 3 3 J Q")
    hand_play = parse_cards("5 10 J A A")

    analyzer = ScriptedAnalyzer(
        [
            _obs("bidding", borderline),
            _obs("bidding", borderline),  # still on 1st bid -> stays deduplicated
            _obs("waiting", borderline),  # transitions bidding -> waiting
            _obs("bidding", borderline),  # re-bid appears -> switches to 二次夺权!
            _obs("my_turn", hand_play, landlord_seat="left", right_played=[9]),
            _obs("settled", []),
        ]
    )
    advisor = StandaloneAdvisor(
        models_root=tmp_path,
        allow_untrained=True,
        table_analyzer=analyzer,  # type: ignore[arg-type]
        game_tracker=GameTracker(turn_order="clockwise", debounce_frames=1),
    )

    s1 = advisor.process_frame(dummy_frame, window_label="1600×900")
    assert s1 is not None and s1.stage == "bidding" and s1.is_rebid is False
    assert s1.bid_should_bid is True
    assert "二抢预判" in s1.bid_rebid_hint

    # Duplicate 1st bid frame must stay deduplicated and not flip to rebid.
    assert advisor.process_frame(dummy_frame) is None

    # Waiting closes 1st bid round; next bidding triggers rebid!
    advisor.process_frame(dummy_frame)
    s2 = advisor.process_frame(dummy_frame)
    assert s2 is not None and s2.stage == "bidding" and s2.is_rebid is True
    assert s2.bid_should_bid is False
    assert "[二抢]" in s2.bid_reason

    # Live control cycling works without restart.
    s_prof = advisor.cycle_profile()
    assert s_prof.model_profile == ModelProfile.WP.value
    s_bid = advisor.cycle_bid_threshold()
    assert s_bid.bid_threshold == BidThreshold.AGGRESSIVE.value

    # Play turn produces candidates.
    s_play = advisor.process_frame(dummy_frame)
    assert s_play is not None and s_play.stage == "my_turn" and len(s_play.candidates) >= 1

    # Settlement resets cleanly.
    s_end = advisor.process_frame(dummy_frame)
    assert s_end is not None and s_end.stage == "settled"

    s_rst = advisor.manual_reset()
    assert s_rst.stage == "idle"


def test_real_sample_screenshot_end_to_end() -> None:
    sample_env = os.environ.get("ENDFIELD_DOUDIZHU_SAMPLE_IMG", "").strip()
    if not sample_env:
        pytest.skip("Set ENDFIELD_DOUDIZHU_SAMPLE_IMG to run real screenshot replay test")
    sample = Path(sample_env)
    if not sample.is_file():
        pytest.skip(f"Sample screenshot not present: {sample}")

    raw = np.fromfile(str(sample), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    assert frame is not None

    advisor = StandaloneAdvisor(initial_profile=ModelProfile.ADP)
    state = advisor.process_frame(frame, window_label="1280×720")
    assert state is not None
    assert state.stage == "my_turn"
    assert state.rival_move == (30,)
    assert state.candidates and state.candidates[0][0] == ()


def test_advisor_all_pass_redeal_resets_to_fresh_first_bid(tmp_path: Path) -> None:
    dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    hand_a = parse_cards("3 3 4 4 5 6 7 8 9 9 10 10 J J Q K 6")
    # Borderline hand: passes 1st bid (6.5) and skips 2nd re-bid (8.0).
    hand_b = parse_cards("2 2 A A K 9 8 7 6 5 5 4 4 3 3 J Q")

    analyzer = ScriptedAnalyzer(
        [
            _obs("bidding", hand_a),  # Deal 1: 1st bid
            _obs("waiting", hand_a),  # All 3 pass -> waiting
            _obs("bidding", hand_b),  # Deal 2 (流局重发): MUST reset to 1st bid!
            _obs("waiting", hand_b),  # User grabbed Deal 2, someone re-bids
            _obs("bidding", hand_b),  # True 2nd re-bid on Deal 2
        ]
    )
    advisor = StandaloneAdvisor(
        models_root=tmp_path,
        allow_untrained=True,
        table_analyzer=analyzer,  # type: ignore[arg-type]
        game_tracker=GameTracker(turn_order="clockwise", debounce_frames=1),
    )

    s1 = advisor.process_frame(dummy_frame)
    assert s1 is not None and s1.stage == "bidding" and s1.is_rebid is False
    assert advisor.bid_count == 1

    advisor.process_frame(dummy_frame)

    s_redeal = advisor.process_frame(dummy_frame)
    assert s_redeal is not None and s_redeal.stage == "bidding"
    assert s_redeal.is_rebid is False
    assert s_redeal.bid_should_bid is True
    assert "二抢预判" in s_redeal.bid_rebid_hint
    assert advisor.bid_count == 1

    advisor.process_frame(dummy_frame)

    s_rebid = advisor.process_frame(dummy_frame)
    assert s_rebid is not None and s_rebid.stage == "bidding"
    assert s_rebid.is_rebid is True
    assert s_rebid.bid_should_bid is False
    assert "[二抢]" in s_rebid.bid_reason
