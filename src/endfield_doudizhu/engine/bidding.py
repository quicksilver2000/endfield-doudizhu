"""Hand strength evaluation and landlord grabbing (夺权) decision module."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from endfield_doudizhu.config import BidThreshold, Position
from endfield_doudizhu.engine.card_utils import normalize_cards, remaining_cards
from endfield_doudizhu.engine.infoset import build_infoset

BID_THRESHOLDS: dict[BidThreshold, float] = {
    BidThreshold.CONSERVATIVE: 9.0,
    BidThreshold.BALANCED: 6.5,
    BidThreshold.AGGRESSIVE: 4.5,
}
REBID_THRESHOLD_BONUS = 1.5


def estimate_landlord_bid_value(
    engine: Any,
    hand_cards: Sequence[int],
    *,
    num_samples: int = 6,
    seed: int = 42,
) -> float | None:
    """Estimate expected landlord value via Monte-Carlo bottom-card sampling using local DouZero."""
    hand = normalize_cards(hand_cards)
    if len(hand) != 17 or num_samples <= 0:
        return None
    try:
        unknown = remaining_cards(hand)
    except ValueError:
        return None
    if len(unknown) < 3:
        return None

    rng = random.Random(seed + sum(hand) * 131)
    values: list[float] = []
    for _ in range(num_samples):
        bottom = rng.sample(unknown, 3)
        sim_hand = sorted(hand + bottom)
        infoset = build_infoset(
            Position.LANDLORD,
            sim_hand,
            num_cards_left_dict={"landlord": 20, "landlord_up": 17, "landlord_down": 17},
            three_landlord_cards=bottom,
            last_move=[],
        )
        decision = engine.predict(infoset, top_k=1)
        val = max(-1.5, min(1.5, float(decision.best_value)))
        values.append(val)

    return round(sum(values) / len(values), 4) if values else None


@dataclass(frozen=True, slots=True)
class BidDecision:
    """Result of evaluating whether to grab landlord (夺权)."""

    should_bid: bool
    score: float
    threshold: float
    preset: BidThreshold
    reason: str


def evaluate_hand_strength(hand_cards: Sequence[int]) -> tuple[float, list[str]]:
    """Compute a transparent heuristic strength score for a Dou Di Zhu hand.

    Scoring guide (for a 17-card opening hand):
    - Big Joker (大王): +4.0
    - Small Joker (小王): +3.0
    - Rocket bonus (双王): +3.0 (total +10.0 for rocket)
    - Each ``2``: +2.0
    - Each 4-of-a-kind bomb: +4.0 (on top of card value; extra for non-2 bombs)
    - Each ``A``: +1.0
    - Each ``K``: +0.5
    - Each triple (3-of-a-kind, non-bomb): +0.8
    - Straight connectivity bonus (5+ consecutive ranks in 3..A): +1.0
    - Penalty for many isolated low singles (3..7): -0.5 per isolated low single beyond 2
    """
    cards = normalize_cards(hand_cards)
    counts = Counter(cards)
    score = 0.0
    notes: list[str] = []

    has_sj = counts.get(20, 0) > 0
    has_bj = counts.get(30, 0) > 0
    if has_sj and has_bj:
        score += 10.0
        notes.append("双王(+10.0)")
    elif has_bj:
        score += 4.0
        notes.append("大王(+4.0)")
    elif has_sj:
        score += 3.0
        notes.append("小王(+3.0)")

    twos = counts.get(17, 0)
    if twos:
        pts = 2.0 * twos
        score += pts
        notes.append(f"{twos}张2(+{pts:.1f})")

    bombs = [r for r, c in counts.items() if c == 4]
    if bombs:
        pts = 4.0 * len(bombs)
        score += pts
        notes.append(f"{len(bombs)}个炸弹(+{pts:.1f})")

    aces = counts.get(14, 0)
    if aces:
        pts = 1.0 * aces
        score += pts
        notes.append(f"{aces}张A(+{pts:.1f})")

    kings = counts.get(13, 0)
    if kings:
        pts = 0.5 * kings
        score += pts
        notes.append(f"{kings}张K(+{pts:.1f})")

    triples = [r for r, c in counts.items() if c == 3]
    if triples:
        pts = 0.8 * len(triples)
        score += pts
        notes.append(f"{len(triples)}组三条(+{pts:.1f})")

    straight_ranks = sorted(r for r in counts if 3 <= r <= 14)
    longest_run = 0
    cur_run = 0
    prev: int | None = None
    for r in straight_ranks:
        if prev is not None and r == prev + 1:
            cur_run += 1
        else:
            cur_run = 1
        longest_run = max(longest_run, cur_run)
        prev = r
    if longest_run >= 5:
        score += 1.0
        notes.append(f"顺子潜力{longest_run}连(+1.0)")

    isolated_low = sum(
        1 for r in range(3, 8) if counts.get(r, 0) == 1 and counts.get(r - 1, 0) == 0 and counts.get(r + 1, 0) == 0
    )
    if isolated_low > 2:
        penalty = 0.5 * (isolated_low - 2)
        score -= penalty
        notes.append(f"孤立小单{isolated_low}张(-{penalty:.1f})")

    return round(score, 2), notes


class BiddingEvaluator:
    """Evaluate whether to grab landlord (夺权) under a configured threshold preset."""

    def __init__(
        self,
        preset: BidThreshold = BidThreshold.BALANCED,
        *,
        model_value_weight: float = 2.0,
        rebid_threshold_bonus: float = REBID_THRESHOLD_BONUS,
    ) -> None:
        self.preset = preset
        self.threshold = BID_THRESHOLDS[preset]
        self.model_value_weight = model_value_weight
        self.rebid_threshold_bonus = rebid_threshold_bonus

    def evaluate(
        self,
        hand_cards: Sequence[int],
        *,
        preset: BidThreshold | None = None,
        landlord_model_value: float | None = None,
        is_rebid: bool = False,
    ) -> BidDecision:
        """Return a :class:`BidDecision` for grabbing landlord (夺权 / 二次夺权)."""
        active_preset = preset or self.preset
        bonus = self.rebid_threshold_bonus if is_rebid else 0.0
        threshold = round(BID_THRESHOLDS[active_preset] + bonus, 2)
        score, notes = evaluate_hand_strength(hand_cards)

        if landlord_model_value is not None:
            clamped = max(-1.5, min(1.5, float(landlord_model_value)))
            adjustment = round(self.model_value_weight * clamped, 2)
            score = round(score + adjustment, 2)
            notes.append(f"AI蒙特卡洛估值({clamped:+.2f}→{adjustment:+.2f})")

        should_bid = score >= threshold
        summary = "，".join(notes) if notes else "无明显强牌"
        verdict = ("夺权[二抢]" if should_bid else "不夺权[二抢]") if is_rebid else ("夺权" if should_bid else "不夺权")
        preset_note = f"{active_preset.value}+{self.rebid_threshold_bonus:.1f}" if is_rebid else active_preset.value
        reason = f"{verdict}：评分 {score:.2f} / 阈值 {threshold:.2f}（{preset_note}）；{summary}"
        return BidDecision(
            should_bid=should_bid,
            score=score,
            threshold=threshold,
            preset=active_preset,
            reason=reason,
        )
