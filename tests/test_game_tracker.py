"""Unit tests for GameTracker state machine, free-lead guard, debouncing, and repair."""

from __future__ import annotations

from endfield_doudizhu.config import Position
from endfield_doudizhu.engine import parse_cards
from endfield_doudizhu.state import (
    GameTracker,
    resolve_live_rival_move,
    resolve_seat_roles,
    sanitize_observed_move,
)
from endfield_doudizhu.vision import DetectedCard, RoiRect, TableObservation


def _card(rank: int, x: int, y: int = 462) -> DetectedCard:
    return DetectedCard(rank=rank, box=RoiRect(x=x, y=y, w=30, h=31), center=(x + 15, y + 48), confidence=0.95)


def _obs(
    stage: str = "my_turn",
    hand: list[int] | None = None,
    *,
    landlord_seat: str | None = "left",
    left_played: list[int] | None = None,
    right_played: list[int] | None = None,
    left_passed: bool = False,
    right_passed: bool = False,
    pass_button_visible: bool = True,
) -> TableObservation:
    return TableObservation(
        stage=stage,  # type: ignore[arg-type]
        hand_cards=[_card(r, 320 + i * 35) for i, r in enumerate(hand or [])],
        bottom_cards=[],
        left_played=[_card(r, 400 + i * 25, y=250) for i, r in enumerate(left_played or [])],
        right_played=[_card(r, 700 + i * 25, y=250) for i, r in enumerate(right_played or [])],
        left_passed=left_passed,
        right_passed=right_passed,
        landlord_seat=landlord_seat,  # type: ignore[arg-type]
        play_button_active=False,
        error_toast_visible=False,
        frame_size=(1280, 720),
        pass_button_visible=pass_button_visible,
    )


def test_clockwise_roles() -> None:
    assert resolve_seat_roles("left", turn_order="clockwise") == {
        "left": Position.LANDLORD,
        "right": Position.LANDLORD_DOWN,
        "self": Position.LANDLORD_UP,
    }


def test_debounce_and_overflow_sanitizer() -> None:
    tracker = GameTracker(turn_order="clockwise", debounce_frames=2)
    tracker.set_landlord("left")
    real_hand = parse_cards("A A A K Q")
    tracker.observe(_obs("my_turn", real_hand))
    assert tracker.my_hand == []
    tracker.observe(_obs("my_turn", real_hand))
    assert tracker.my_hand == real_hand

    tracker.played_cards["landlord"] = parse_cards("A A")
    infoset = tracker.to_infoset()
    assert infoset.played_cards["landlord"] == [14]


def test_sanitize_observed_move_repairs_q_10_straight() -> None:
    assert sanitize_observed_move([6, 7, 8, 9, 12]) == [6, 7, 8, 9, 10]
    assert sanitize_observed_move([3, 7, 12]) is None


def test_self_won_trick_is_always_free_lead() -> None:
    tracker = GameTracker(turn_order="clockwise", debounce_frames=1)
    tracker.set_landlord("left")
    tracker.my_hand = parse_cards("5 10 J A A 7 Q Q Q")
    tracker.record_move("self", parse_cards("7 Q Q Q"))

    infoset = tracker.to_infoset(live_obs=_obs("my_turn", tracker.my_hand, landlord_seat="left"))
    assert infoset.last_move == []
    assert infoset.card_play_action_seq[-2:] == [[], []]
    assert [] not in infoset.legal_actions

    beaten = tracker.to_infoset(live_obs=_obs("my_turn", tracker.my_hand, landlord_seat="left", right_played=[30]))
    assert beaten.last_move == [30]
    # Visual signal: hidden pass button on empty my_turn directly resolves to free lead.
    assert resolve_live_rival_move(_obs("my_turn", pass_button_visible=False)) == []


def test_redeal_during_bidding_auto_resets_tracker() -> None:
    tracker = GameTracker(turn_order="clockwise", debounce_frames=1)
    hand_a = parse_cards("3 3 4 4 5 5 6 6 7 7 8 8 9 9 10 10 J")
    hand_b = parse_cards("2 2 A A K K Q Q J J 10 9 8 7 6 5 4")

    tracker.observe(_obs("bidding", hand_a, landlord_seat=None))
    assert tracker.my_hand == hand_a
    before_count = tracker.match_count

    tracker.observe(_obs("waiting", hand_a, landlord_seat=None))
    tracker.observe(_obs("bidding", hand_b, landlord_seat=None))
    assert tracker.match_count == before_count + 1
    assert tracker.my_hand == hand_b
