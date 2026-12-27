"""Unit tests for the ONNX Runtime DouZero engine, rule filtering, and Monte-Carlo bidding."""

from __future__ import annotations

from pathlib import Path

import pytest

from endfield_doudizhu.config import BidThreshold, EngineConfig, ModelProfile, Position, RuleConfig
from endfield_doudizhu.engine import (
    BiddingEvaluator,
    OnnxDouZeroEngine,
    RuleFilter,
    build_infoset,
    estimate_landlord_bid_value,
    parse_cards,
)
from endfield_doudizhu.paths import models_dir


def test_untrained_fallback_predicts_and_filters(tmp_path: Path) -> None:
    eng = OnnxDouZeroEngine(EngineConfig(models_dir=tmp_path, allow_untrained=True))
    assert eng.all_weights_loaded is False
    assert eng.device_name == "onnx-cpu"

    hand = parse_cards("3 3 3 4 5 6 7 8 9 10 J Q K")
    infoset = build_infoset(
        Position.LANDLORD_UP,
        hand,
        num_cards_left_dict={"landlord": 13, "landlord_up": 13, "landlord_down": 13},
        last_move=[],
    )
    dec = eng.predict(infoset)
    assert dec.best_move
    assert len(dec.candidates) >= 1


def test_rule_filter_blocks_rocket_kicker_and_same_single_four_two() -> None:
    rf = RuleFilter(RuleConfig())
    assert rf.check_action(parse_cards("4 4 4 4 3 3"))[0] is False
    assert rf.check_action(parse_cards("4 4 4 4 SJ BJ"))[0] is False
    assert rf.check_action(parse_cards("4 4 4 4 5 6"))[0] is True


def test_real_onnx_models_load_infer_and_bid() -> None:
    root = models_dir()
    if not all((root / p.value / "landlord.onnx").is_file() for p in ModelProfile):
        pytest.skip("ONNX models not exported yet")

    hand = parse_cards("SJ BJ 2 2 2 A A A K K 9 9 8 7 6 5 4")
    weak = parse_cards("3 4 5 7 8 9 10 10 J Q 3 5 7 9 J Q 6")
    infoset = build_infoset(
        Position.LANDLORD,
        hand + parse_cards("3 5 6"),
        num_cards_left_dict={"landlord": 20, "landlord_up": 17, "landlord_down": 17},
        three_landlord_cards=parse_cards("3 5 6"),
        last_move=[],
    )

    for profile in (ModelProfile.ADP, ModelProfile.WP, ModelProfile.SL):
        eng = OnnxDouZeroEngine(EngineConfig(models_dir=root / profile.value, model_profile=profile))
        assert eng.all_weights_loaded is True
        dec = eng.predict(infoset)
        assert dec.best_move
        assert dec.latency_ms < 200.0

        # SL is a supervised policy logit model rather than a value network.
        if profile in (ModelProfile.ADP, ModelProfile.WP):
            val_strong = estimate_landlord_bid_value(eng, hand, num_samples=4)
            val_weak = estimate_landlord_bid_value(eng, weak, num_samples=4)
            assert val_strong is not None and val_weak is not None
            assert val_strong > val_weak

    evaluator = BiddingEvaluator()
    assert evaluator.evaluate(hand, preset=BidThreshold.BALANCED, is_rebid=False).should_bid is True
    assert evaluator.evaluate(weak, preset=BidThreshold.BALANCED, is_rebid=True).should_bid is False
