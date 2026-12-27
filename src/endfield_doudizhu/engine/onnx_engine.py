"""Resident local DouZero inference engine powered by ONNX Runtime (CPU)."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from endfield_doudizhu.config import EngineConfig, Position, load_rule_config
from endfield_doudizhu.engine.infoset import DouZeroInfoSet, encode_obs
from endfield_doudizhu.engine.rule_filter import RuleFilter

logger = logging.getLogger(__name__)

MODEL_FILENAMES: dict[Position, str] = {
    Position.LANDLORD: "landlord.onnx",
    Position.LANDLORD_UP: "landlord_up.onnx",
    Position.LANDLORD_DOWN: "landlord_down.onnx",
}


@dataclass(frozen=True, slots=True)
class CandidateMove:
    """A legal move scored by DouZero."""

    cards: list[int]
    value: float


@dataclass(frozen=True, slots=True)
class PlayDecision:
    """Output decision returned by :meth:`OnnxDouZeroEngine.predict`."""

    position: Position
    best_move: list[int]
    best_value: float
    candidates: list[CandidateMove]
    latency_ms: float
    short_circuited: bool = False
    filtered_out_count: int = 0
    used_rule_fallback: bool = False


class OnnxDouZeroEngine:
    """Load and run DouZero ONNX value networks for all 3 seat positions on CPU."""

    def __init__(
        self,
        config: EngineConfig | None = None,
        *,
        rule_filter: RuleFilter | None = None,
    ) -> None:
        self.config = config or EngineConfig()
        self.rule_filter = rule_filter if rule_filter is not None else RuleFilter(load_rule_config())
        self._threads = self.config.num_threads or min(4, max(1, os.cpu_count() or 4))
        self._sessions: dict[Position, Any] = {}
        self.loaded_weights: dict[Position, bool] = {}
        self._load_all_models()

    @property
    def device_name(self) -> str:
        """Human-readable active inference device name."""
        return "onnx-cpu"

    @property
    def all_weights_loaded(self) -> bool:
        """Return True if real ``.onnx`` models were loaded for all 3 positions."""
        return all(self.loaded_weights.values())

    def model_path(self, position: Position) -> Path:
        """Return the expected ONNX model path for ``position``."""
        return self.config.models_dir / MODEL_FILENAMES[position]

    def _load_all_models(self) -> None:
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self._threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        for position in Position:
            onnx_path = self.model_path(position)
            if onnx_path.is_file():
                session = ort.InferenceSession(
                    str(onnx_path),
                    sess_options=sess_opts,
                    providers=["CPUExecutionProvider"],
                )
                self._sessions[position] = session
                self.loaded_weights[position] = True
                logger.info("Loaded ONNX DouZero model for %s from %s", position.value, onnx_path)
            elif self.config.allow_untrained:
                self._sessions[position] = None
                self.loaded_weights[position] = False
                logger.warning(
                    "Missing ONNX model %s; using deterministic test scorer for %s.",
                    onnx_path,
                    position.value,
                )
            else:
                raise FileNotFoundError(f"ONNX DouZero model not found for {position.value}: {onnx_path}")

    def predict(
        self,
        infoset: DouZeroInfoSet,
        *,
        top_k: int | None = None,
        rule_filter: RuleFilter | None = None,
    ) -> PlayDecision:
        """Choose the highest-value legal action for ``infoset`` after rule filtering."""
        t0 = time.perf_counter()
        raw_legal = infoset.legal_actions
        if not raw_legal:
            raise ValueError("No legal actions available in infoset.")

        active_filter = rule_filter if rule_filter is not None else self.rule_filter
        filtered = active_filter.filter_actions(
            raw_legal,
            hand_cards=infoset.player_hand_cards,
            rival_move=infoset.last_move,
        )
        legal = filtered.allowed
        filtered_out_count = len(filtered.rejected)

        if len(legal) == 1:
            only_move = list(legal[0])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return PlayDecision(
                position=infoset.player_position,
                best_move=only_move,
                best_value=0.0,
                candidates=[CandidateMove(cards=only_move, value=0.0)],
                latency_ms=elapsed_ms,
                short_circuited=True,
                filtered_out_count=filtered_out_count,
                used_rule_fallback=filtered.used_fallback,
            )

        session = self._sessions[infoset.player_position]
        if session is None:
            # Deterministic lightweight scorer for allow_untrained unit tests.
            values = [float(len(a) * 0.1 - (sum(a) / 200.0 if a else 0.5)) for a in legal]
        else:
            filtered_infoset = DouZeroInfoSet(
                player_position=infoset.player_position,
                player_hand_cards=infoset.player_hand_cards,
                num_cards_left_dict=infoset.num_cards_left_dict,
                three_landlord_cards=infoset.three_landlord_cards,
                card_play_action_seq=infoset.card_play_action_seq,
                other_hand_cards=infoset.other_hand_cards,
                legal_actions=legal,
                last_move=infoset.last_move,
                last_move_dict=infoset.last_move_dict,
                played_cards=infoset.played_cards,
                bomb_num=infoset.bomb_num,
            )
            obs = encode_obs(filtered_infoset)
            outputs = session.run(
                ["value"],
                {"z": obs["z_batch"], "x": obs["x_batch"]},
            )
            values = np.asarray(outputs[0], dtype=np.float32).reshape(-1).tolist()

        ranked = sorted(
            (CandidateMove(cards=list(action), value=float(val)) for action, val in zip(legal, values, strict=True)),
            key=lambda c: c.value,
            reverse=True,
        )
        k = self.config.top_k if top_k is None else max(1, int(top_k))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best = ranked[0]
        return PlayDecision(
            position=infoset.player_position,
            best_move=best.cards,
            best_value=best.value,
            candidates=ranked[:k],
            latency_ms=elapsed_ms,
            short_circuited=False,
            filtered_out_count=filtered_out_count,
            used_rule_fallback=filtered.used_fallback,
        )
