"""Configurable action filter adapting DouZero legal moves to 环带斗牌 rules."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from endfield_doudizhu.config import RuleConfig
from endfield_doudizhu.engine import move_detector as md


@dataclass(frozen=True, slots=True)
class FilterResult:
    """Result of applying :class:`RuleFilter` to candidate moves."""

    allowed: list[list[int]]
    rejected: list[tuple[list[int], str]]
    used_fallback: bool = False


class RuleFilter:
    """Filter DouZero candidate moves according to :class:`RuleConfig`."""

    def __init__(self, config: RuleConfig | None = None) -> None:
        self.config = config or RuleConfig()

    def _check_kickers_common(self, kickers: Sequence[int]) -> str | None:
        if not kickers:
            return None
        counts = Counter(kickers)
        if not self.config.allow_kicker_with_rocket and 20 in counts and 30 in counts:
            return "kicker_with_rocket"
        if not self.config.allow_kicker_from_quad and any(c == 4 for c in counts.values()):
            return "kicker_from_quad"
        return None

    def check_action(self, action: Sequence[int]) -> tuple[bool, str | None]:
        """Return ``(is_allowed, reject_reason)`` for a single DouZero move."""
        cards = sorted(action)
        if not cards:
            return True, None

        info = md.get_move_type(cards)
        move_type = info["type"]
        counts = Counter(cards)
        cfg = self.config

        if move_type == md.TYPE_15_WRONG:
            if (
                not cfg.allow_kicker_from_quad
                and any(c == 4 for c in counts.values())
                and sum(1 for c in counts.values() if c == 3) >= 2
            ):
                return False, "kicker_from_quad"
            return False, "invalid_move_type"

        if move_type == md.TYPE_3_TRIPLE and not cfg.allow_triple_only:
            return False, "triple_only_disabled"

        if move_type == md.TYPE_10_SERIAL_TRIPLE and not cfg.allow_airplane_only:
            return False, "airplane_only_disabled"

        if move_type == md.TYPE_11_SERIAL_3_1:
            body_len = info.get("len", 2)
            body_rank = info["rank"]
            body_set = set(range(body_rank, body_rank + body_len))
            kickers = [c for c in cards if c not in body_set]
            common_err = self._check_kickers_common(kickers)
            if common_err:
                return False, common_err
            if not cfg.allow_airplane_single_duplicate and any(c >= 2 for c in Counter(kickers).values()):
                return False, "airplane_single_duplicate"

        if move_type == md.TYPE_12_SERIAL_3_2:
            body_len = info.get("len", 2)
            body_rank = info["rank"]
            body_set = set(range(body_rank, body_rank + body_len))
            kickers = [c for c in cards if c not in body_set]
            common_err = self._check_kickers_common(kickers)
            if common_err:
                return False, common_err
            kicker_counts = Counter(kickers)
            if not cfg.allow_kicker_duplicate_pair and any(c > 2 for c in kicker_counts.values()):
                return False, "kicker_duplicate_pair"

        if move_type == md.TYPE_13_4_2:
            if not cfg.allow_four_two_singles:
                return False, "four_two_singles_disabled"
            main_rank = next(r for r, c in counts.items() if c == 4)
            kickers = [c for c in cards if c != main_rank]
            if not cfg.allow_kicker_with_rocket and 20 in kickers and 30 in kickers:
                return False, "kicker_with_rocket"
            if not cfg.allow_four_two_same_singles and len(set(kickers)) < 2:
                return False, "four_two_same_singles"

        if move_type == md.TYPE_14_4_22:
            if not cfg.allow_four_two_pairs:
                return False, "four_two_pairs_disabled"
            quad_ranks = [r for r, c in counts.items() if c == 4]
            if len(quad_ranks) == 2:
                # One quad serves as main body, the other quad acts as two identical pairs!
                if not cfg.allow_kicker_duplicate_pair:
                    return False, "kicker_duplicate_pair"
                if not cfg.allow_kicker_from_quad:
                    return False, "kicker_from_quad"
            else:
                main_rank = quad_ranks[0]
                kickers = [c for c in cards if c != main_rank]
                common_err = self._check_kickers_common(kickers)
                if common_err:
                    return False, common_err
                if not cfg.allow_kicker_duplicate_pair and any(c > 2 for c in Counter(kickers).values()):
                    return False, "kicker_duplicate_pair"

        return True, None

    def filter_actions(
        self,
        actions: Sequence[Sequence[int]],
        *,
        hand_cards: Sequence[int] = (),
        rival_move: Sequence[int] = (),
    ) -> FilterResult:
        """Filter candidate actions and apply safe fallback if everything is rejected."""
        allowed: list[list[int]] = []
        rejected: list[tuple[list[int], str]] = []

        for action in actions:
            cards = sorted(action)
            ok, reason = self.check_action(cards)
            if ok:
                allowed.append(cards)
            else:
                rejected.append((cards, reason or "rule_rejected"))

        if allowed:
            return FilterResult(allowed=allowed, rejected=rejected, used_fallback=False)

        # Fallback: PASS when following; otherwise basic singles/pairs from hand.
        if rival_move:
            return FilterResult(allowed=[[]], rejected=rejected, used_fallback=True)

        fallback: list[list[int]] = []
        hand_counts = Counter(hand_cards)
        for rank in sorted(hand_counts):
            fallback.append([rank])
            if hand_counts[rank] >= 2:
                fallback.append([rank, rank])
        return FilterResult(allowed=fallback or [[]], rejected=rejected, used_fallback=True)
