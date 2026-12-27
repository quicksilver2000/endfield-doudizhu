"""Standalone read-only game loop controller driving vision, GameTracker, and ONNX AI."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

from endfield_doudizhu.config import BidThreshold, EngineConfig, ModelProfile, load_rule_config
from endfield_doudizhu.engine import BiddingEvaluator, OnnxDouZeroEngine, RuleFilter, estimate_landlord_bid_value
from endfield_doudizhu.paths import models_dir
from endfield_doudizhu.state import GameTracker
from endfield_doudizhu.state.game_tracker import is_redeal_hand
from endfield_doudizhu.ui.overlay import (
    OverlayState,
    compute_remaining_counts,
    format_bid_recommendation,
    format_play_recommendation,
)
from endfield_doudizhu.vision import TableAnalyzer, TableObservation, load_roi_config

logger = logging.getLogger(__name__)

_PROFILE_ORDER: tuple[ModelProfile, ...] = (ModelProfile.ADP, ModelProfile.WP, ModelProfile.SL)
_BID_ORDER: tuple[BidThreshold, ...] = (
    BidThreshold.BALANCED,
    BidThreshold.AGGRESSIVE,
    BidThreshold.CONSERVATIVE,
)


def _resolve_profile_dir(base_models_dir: Path, profile: ModelProfile) -> Path:
    sub = base_models_dir / profile.value
    if (sub / "landlord.onnx").is_file():
        return sub
    return base_models_dir


class StandaloneAdvisor:
    """Thread-safe pure read-only advisor pipeline (frame BGR -> OverlayState)."""

    def __init__(
        self,
        *,
        models_root: Path | None = None,
        initial_profile: ModelProfile = ModelProfile.ADP,
        initial_bid_threshold: BidThreshold = BidThreshold.BALANCED,
        allow_untrained: bool = False,
        table_analyzer: TableAnalyzer | None = None,
        game_tracker: GameTracker | None = None,
        bidding: BiddingEvaluator | None = None,
        rule_filter: RuleFilter | None = None,
        bid_mc_samples: int = 4,
    ) -> None:
        self._lock = threading.RLock()
        self.models_root = models_root or models_dir()
        self.allow_untrained = allow_untrained
        self.active_profile = initial_profile
        self.bid_threshold = initial_bid_threshold
        self.bid_mc_samples = bid_mc_samples

        rule_cfg = load_rule_config()
        self.rule_filter = rule_filter or RuleFilter(rule_cfg)
        self.bidding = bidding or BiddingEvaluator(preset=initial_bid_threshold)
        self.table_analyzer = table_analyzer or TableAnalyzer(roi_config=load_roi_config())
        self.game_tracker = game_tracker or GameTracker(turn_order=rule_cfg.turn_order)

        self._engines: dict[ModelProfile, OnnxDouZeroEngine] = {}
        self.bid_count = 0
        self.bid_round_closed = False
        self.last_bid_hand: tuple[int, ...] = ()
        self._tracker_match_count = self.game_tracker.match_count
        self.bid_value_cache: dict[tuple[str, tuple[int, ...]], float | None] = {}
        self.last_stage = "idle"
        self.last_fingerprint = ""
        self.last_obs: TableObservation | None = None
        self.last_state: OverlayState = OverlayState(
            stage="idle",
            model_profile=self.active_profile.value,
            bid_threshold=self.bid_threshold.value,
            status_text="等待检测到《终末地》窗口...",
        )

    def get_engine(self, profile: ModelProfile | None = None) -> OnnxDouZeroEngine:
        """Return cached ONNX engine for ``profile``, lazily loading on first switch."""
        with self._lock:
            target = profile or self.active_profile
            cached = self._engines.get(target)
            if cached is not None:
                return cached
            cfg = EngineConfig(
                models_dir=_resolve_profile_dir(self.models_root, target),
                model_profile=target,
                allow_untrained=self.allow_untrained,
            )
            eng = OnnxDouZeroEngine(cfg, rule_filter=self.rule_filter)
            self._engines[target] = eng
            logger.info("Loaded ONNX profile=%s from %s", target.value, cfg.models_dir)
            return eng

    def _clear_bidding_state_unlocked(self) -> None:
        self.bid_count = 0
        self.bid_round_closed = False
        self.last_bid_hand = ()
        self.bid_value_cache.clear()

    def _reset_match_unlocked(self, status_text: str) -> OverlayState:
        self._clear_bidding_state_unlocked()
        self.last_stage = "idle"
        self.last_fingerprint = ""
        self.last_obs = None
        self.game_tracker.reset()
        self._tracker_match_count = self.game_tracker.match_count
        self.last_state = OverlayState(
            stage="idle",
            model_profile=self.active_profile.value,
            bid_threshold=self.bid_threshold.value,
            status_text=status_text,
        )
        return self.last_state

    def manual_reset(self) -> OverlayState:
        """Reset tracked match state from the HUD button."""
        with self._lock:
            return self._reset_match_unlocked("已手动重置记牌器，等待新局...")

    def cycle_profile(self) -> OverlayState:
        """Cycle AI model style (ADP -> WP -> SL -> ADP) and immediately re-evaluate if possible."""
        with self._lock:
            idx = _PROFILE_ORDER.index(self.active_profile)
            self.active_profile = _PROFILE_ORDER[(idx + 1) % len(_PROFILE_ORDER)]
            self.last_fingerprint = ""
            # Warm/load the selected engine right away.
            self.get_engine(self.active_profile)
            if self.last_obs is not None and self.last_obs.stage in ("bidding", "my_turn"):
                refreshed = self._evaluate_obs_unlocked(
                    self.last_obs,
                    committed=False,
                    window_label=self.last_state.window_label,
                    window_pinned=self.last_state.window_pinned,
                )
                if refreshed is not None:
                    return refreshed
            cur = self.last_state
            self.last_state = OverlayState(
                stage=cur.stage,
                position=cur.position,
                model_profile=self.active_profile.value,
                bid_threshold=self.bid_threshold.value,
                bomb_num=cur.bomb_num,
                latency_ms=cur.latency_ms,
                my_hand=cur.my_hand,
                remaining_counts=cur.remaining_counts,
                num_cards_left=cur.num_cards_left,
                rival_move=cur.rival_move,
                candidates=cur.candidates,
                filtered_out_count=cur.filtered_out_count,
                bid_should_bid=cur.bid_should_bid,
                bid_reason=cur.bid_reason,
                bid_rebid_hint=cur.bid_rebid_hint,
                is_rebid=cur.is_rebid,
                status_text=cur.status_text,
                window_label=cur.window_label,
                window_pinned=cur.window_pinned,
            )
            return self.last_state

    def cycle_bid_threshold(self) -> OverlayState:
        """Cycle bid threshold preset (均衡 -> 激进 -> 保守 -> 均衡) and refresh bidding advice."""
        with self._lock:
            idx = _BID_ORDER.index(self.bid_threshold)
            self.bid_threshold = _BID_ORDER[(idx + 1) % len(_BID_ORDER)]
            self.last_fingerprint = ""
            if self.last_obs is not None and self.last_obs.stage == "bidding":
                refreshed = self._evaluate_obs_unlocked(
                    self.last_obs,
                    committed=False,
                    window_label=self.last_state.window_label,
                    window_pinned=self.last_state.window_pinned,
                )
                if refreshed is not None:
                    return refreshed
            cur = self.last_state
            self.last_state = OverlayState(
                stage=cur.stage,
                position=cur.position,
                model_profile=self.active_profile.value,
                bid_threshold=self.bid_threshold.value,
                bomb_num=cur.bomb_num,
                latency_ms=cur.latency_ms,
                my_hand=cur.my_hand,
                remaining_counts=cur.remaining_counts,
                num_cards_left=cur.num_cards_left,
                rival_move=cur.rival_move,
                candidates=cur.candidates,
                filtered_out_count=cur.filtered_out_count,
                bid_should_bid=cur.bid_should_bid,
                bid_reason=cur.bid_reason,
                bid_rebid_hint=cur.bid_rebid_hint,
                is_rebid=cur.is_rebid,
                status_text=cur.status_text,
                window_label=cur.window_label,
                window_pinned=cur.window_pinned,
            )
            return self.last_state

    def _get_bid_model_value(self, engine: OnnxDouZeroEngine, hand_ranks: list[int]) -> float | None:
        # SL is a supervised policy logit model, not a win-rate/ADP value network;
        # use ADP for Monte-Carlo bidding evaluation when SL is selected for card play.
        bid_profile = ModelProfile.ADP if self.active_profile == ModelProfile.SL else self.active_profile
        cache_key = (bid_profile.value, tuple(hand_ranks))
        if cache_key in self.bid_value_cache:
            return self.bid_value_cache[cache_key]
        bid_engine = self.get_engine(bid_profile) if bid_profile != self.active_profile else engine
        if len(hand_ranks) != 17 or not bid_engine.all_weights_loaded:
            return None
        val = estimate_landlord_bid_value(bid_engine, hand_ranks, num_samples=self.bid_mc_samples)
        self.bid_value_cache[cache_key] = val
        return val

    def _evaluate_obs_unlocked(
        self,
        obs: TableObservation,
        *,
        committed: bool,
        window_label: str,
        window_pinned: bool = False,
    ) -> OverlayState | None:
        if obs.stage == "settled":
            if self.last_stage != "settled":
                self._clear_bidding_state_unlocked()
                self.last_fingerprint = ""
                self.game_tracker.reset()
                self._tracker_match_count = self.game_tracker.match_count
                self.last_stage = "settled"
                self.last_state = OverlayState(
                    stage="settled",
                    model_profile=self.active_profile.value,
                    bid_threshold=self.bid_threshold.value,
                    status_text="本局已结束，等待下一局...",
                    window_label=window_label,
                    window_pinned=window_pinned,
                )
                return self.last_state
            return None

        if obs.stage == "bidding":
            hand_ranks = sorted(obs.hand_ranks())
            if not hand_ranks:
                return None
            if self.last_bid_hand and is_redeal_hand(self.last_bid_hand, hand_ranks):
                logger.info("Redeal (流局) detected during bidding; resetting bidding state for new hand.")
                self._clear_bidding_state_unlocked()
                self.last_fingerprint = ""
                self.game_tracker.reset()
                self._tracker_match_count = self.game_tracker.match_count
            is_rebid = self.bid_count >= 2 or (self.bid_count >= 1 and self.bid_round_closed)
            fp = f"bid:{self.active_profile.value}:{self.bid_threshold.value}:{int(is_rebid)}:{hand_ranks}"
            if fp == self.last_fingerprint:
                return None

            engine = self.get_engine()
            model_val = self._get_bid_model_value(engine, hand_ranks)
            bid_decision = self.bidding.evaluate(
                hand_ranks,
                preset=self.bid_threshold,
                landlord_model_value=model_val,
                is_rebid=is_rebid,
            )
            rebid_preview = (
                self.bidding.evaluate(
                    hand_ranks,
                    preset=self.bid_threshold,
                    landlord_model_value=model_val,
                    is_rebid=True,
                )
                if not is_rebid
                else None
            )
            rebid_hint = (
                f"若他人抢夺·二抢预判：{'建议再抢' if rebid_preview.should_bid else '建议放弃二抢'}"
                f"（阈值 {rebid_preview.threshold:.2f}）"
                if rebid_preview is not None
                else ""
            )

            self.last_fingerprint = fp
            self.bid_count += 1
            self.bid_round_closed = False
            self.last_bid_hand = tuple(hand_ranks)
            self.last_stage = "bidding"
            logger.info("\n%s", format_bid_recommendation(bid_decision, hand_ranks, rebid_decision=rebid_preview))
            self.last_state = OverlayState(
                stage="bidding",
                model_profile=self.active_profile.value,
                bid_threshold=self.bid_threshold.value,
                my_hand=tuple(hand_ranks),
                remaining_counts=compute_remaining_counts(hand_ranks, {}),
                bid_should_bid=bid_decision.should_bid,
                bid_reason=bid_decision.reason,
                bid_rebid_hint=rebid_hint,
                is_rebid=is_rebid,
                window_label=window_label,
                window_pinned=window_pinned,
            )
            return self.last_state

        if obs.stage == "my_turn":
            if self.bid_count > 0 or self.last_bid_hand:
                self._clear_bidding_state_unlocked()
            if obs.landlord_seat is not None and self.game_tracker.landlord_seat is None:
                self.game_tracker.set_landlord(obs.landlord_seat)
            if obs.hand_cards:
                live_ranks = sorted(obs.hand_ranks())
                if not self.game_tracker.my_hand or len(live_ranks) > len(self.game_tracker.my_hand):
                    self.game_tracker.my_hand = live_ranks
                if live_ranks == self.game_tracker.my_hand:
                    self.game_tracker.my_hand_cards = list(obs.hand_cards)
                if self.game_tracker.my_position is not None:
                    self.game_tracker.num_cards_left[self.game_tracker.my_position.value] = len(
                        self.game_tracker.my_hand
                    )
            if self.game_tracker.my_position is None or not obs.hand_cards:
                return None

            infoset = self.game_tracker.to_infoset(live_obs=obs)
            engine = self.get_engine()
            decision = engine.predict(infoset)
            fp = (
                f"play:{self.active_profile.value}:{infoset.player_position.value}:"
                f"{infoset.player_hand_cards}:{infoset.last_move}:{decision.best_move}"
            )
            self.last_stage = "my_turn"
            if fp == self.last_fingerprint:
                return None
            self.last_fingerprint = fp
            logger.info(
                "\n%s",
                format_play_recommendation(
                    decision,
                    my_hand=infoset.player_hand_cards,
                    played_cards=infoset.played_cards,
                    rival_move=infoset.last_move,
                    bomb_num=infoset.bomb_num,
                    num_cards_left=infoset.num_cards_left_dict,
                    model_profile=self.active_profile.value,
                ),
            )
            self.last_state = OverlayState(
                stage="my_turn",
                position=infoset.player_position,
                model_profile=self.active_profile.value,
                bid_threshold=self.bid_threshold.value,
                bomb_num=infoset.bomb_num,
                latency_ms=decision.latency_ms,
                my_hand=tuple(infoset.player_hand_cards),
                remaining_counts=compute_remaining_counts(infoset.player_hand_cards, infoset.played_cards),
                num_cards_left=dict(infoset.num_cards_left_dict),
                rival_move=tuple(infoset.last_move),
                candidates=tuple((tuple(c.cards), c.value) for c in decision.candidates[:4]),
                filtered_out_count=decision.filtered_out_count,
                window_label=window_label,
                window_pinned=window_pinned,
            )
            return self.last_state

        # obs.stage == "waiting"
        if obs.landlord_seat is not None and (self.bid_count > 0 or self.last_bid_hand):
            self._clear_bidding_state_unlocked()
        if self.last_stage == "bidding":
            self.last_stage = "waiting"
            self.bid_round_closed = True
            self.last_fingerprint = ""
        elif self.last_stage == "my_turn":
            self.last_stage = "waiting"
            self.last_fingerprint = ""

        if committed and self.game_tracker.my_position is not None and self.game_tracker.my_hand:
            safe_hand, safe_played = self.game_tracker.sanitized_snapshot()
            self.last_state = OverlayState(
                stage="waiting",
                position=self.game_tracker.my_position,
                model_profile=self.active_profile.value,
                bid_threshold=self.bid_threshold.value,
                bomb_num=self.game_tracker.bomb_num,
                my_hand=tuple(safe_hand),
                remaining_counts=compute_remaining_counts(safe_hand, safe_played),
                num_cards_left=dict(self.game_tracker.num_cards_left),
                status_text="等待己方回合，记牌器实时同步中...",
                window_label=window_label,
                window_pinned=window_pinned,
            )
            return self.last_state
        return None

    def process_frame(
        self,
        frame_bgr: Any,
        *,
        window_label: str = "",
        window_pinned: bool = False,
    ) -> OverlayState | None:
        """Analyze one captured BGR frame and return an updated :class:`OverlayState` if changed."""
        if frame_bgr is None or frame_bgr.size == 0:
            return None
        with self._lock:
            obs = self.table_analyzer.analyze(frame_bgr, detect_cards=True)
            self.last_obs = obs
            committed = self.game_tracker.observe(obs)
            if self.game_tracker.match_count != self._tracker_match_count:
                self._tracker_match_count = self.game_tracker.match_count
                self._clear_bidding_state_unlocked()
                self.last_fingerprint = ""
            return self._evaluate_obs_unlocked(
                obs,
                committed=committed,
                window_label=window_label,
                window_pinned=window_pinned,
            )
