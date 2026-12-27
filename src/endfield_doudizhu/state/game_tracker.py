"""In-memory single-match state machine with multi-frame debouncing and auto reset."""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

from endfield_doudizhu.config import Position
from endfield_doudizhu.engine import move_detector as md
from endfield_doudizhu.engine.card_utils import CARD_LABELS, FULL_DECK_COUNTS, normalize_cards, sort_cards
from endfield_doudizhu.engine.infoset import DouZeroInfoSet, build_infoset
from endfield_doudizhu.vision.card_detector import DetectedCard
from endfield_doudizhu.vision.table_analyzer import SeatName, TableObservation, TableStage

logger = logging.getLogger(__name__)

TurnOrder = Literal["clockwise", "counter_clockwise"]


def resolve_seat_roles(
    landlord_seat: SeatName,
    *,
    turn_order: TurnOrder = "clockwise",
) -> dict[SeatName, Position]:
    """Map physical screen seats (``self``, ``left``, ``right``) to DouZero roles.

    In 环带斗牌 (verified from live screenshots), turn order is CLOCKWISE:
    ``left → right → self → left``.
    """
    if turn_order == "clockwise":
        if landlord_seat == "self":
            return {"self": Position.LANDLORD, "left": Position.LANDLORD_DOWN, "right": Position.LANDLORD_UP}
        if landlord_seat == "left":
            return {"left": Position.LANDLORD, "right": Position.LANDLORD_DOWN, "self": Position.LANDLORD_UP}
        return {"right": Position.LANDLORD, "self": Position.LANDLORD_DOWN, "left": Position.LANDLORD_UP}

    # Counter-clockwise fallback: right -> left -> self -> right
    if landlord_seat == "self":
        return {"self": Position.LANDLORD, "right": Position.LANDLORD_DOWN, "left": Position.LANDLORD_UP}
    if landlord_seat == "left":
        return {"left": Position.LANDLORD, "self": Position.LANDLORD_DOWN, "right": Position.LANDLORD_UP}
    return {"right": Position.LANDLORD, "left": Position.LANDLORD_DOWN, "self": Position.LANDLORD_UP}


def sanitize_observed_move(cards: Sequence[int]) -> list[int] | None:
    """Validate an observed move and apply targeted Q<->10 straight repair when unambiguous.

    Returns ``[]`` for empty/PASS, a sorted legal move list if valid (or repaired), or
    ``None`` when the observation is an invalid OCR glitch (``TYPE_15_WRONG``).
    """
    if not cards:
        return []
    sorted_cards = sort_cards(cards)
    if md.get_move_type(sorted_cards)["type"] != md.TYPE_15_WRONG:
        return sorted_cards

    # Targeted Q (12) <-> 10 (10) single-card OCR repair inside a strict straight (>=5 unique ranks).
    if len(sorted_cards) >= 5 and len(set(sorted_cards)) == len(sorted_cards):
        for bad, good in ((12, 10), (10, 12)):
            if bad in sorted_cards and good not in sorted_cards:
                cand = sort_cards([good if c == bad else c for c in sorted_cards])
                if md.get_move_type(cand)["type"] == md.TYPE_8_SERIAL_SINGLE:
                    logger.warning(
                        "Repaired observed straight OCR glitch %s -> %s",
                        sorted_cards,
                        cand,
                    )
                    return cand

    logger.debug("Ignoring invalid observed move (TYPE_15_WRONG): %s", sorted_cards)
    return None


def resolve_live_rival_move(
    obs: TableObservation,
    *,
    turn_order: TurnOrder = "clockwise",
) -> list[int] | None:
    """Infer the active rival move directly from the current frame's played cards.

    Returns:
        - ``list[int]`` when a rival's active move is visible on screen and valid.
        - ``[]`` when both opponents explicitly show ``放弃`` (guaranteed free lead).
        - ``None`` when the table shows neither valid cards nor pass badges (fall back to ``card_play_action_seq``).
    """
    seats = (
        (("right", obs.right_played, obs.right_passed), ("left", obs.left_played, obs.left_passed))
        if turn_order == "clockwise"
        else (("left", obs.left_played, obs.left_passed), ("right", obs.right_played, obs.right_passed))
    )
    for _, played, passed in seats:
        if played and not passed:
            cleaned = sanitize_observed_move([c.rank for c in played])
            if cleaned:
                return cleaned
    if obs.left_passed and obs.right_passed:
        return []
    if obs.stage == "my_turn" and not obs.left_played and not obs.right_played and not obs.pass_button_visible:
        return []
    return None


def match_cards_to_centers(
    target_cards: Sequence[int],
    detected_hand: Sequence[DetectedCard],
) -> list[DetectedCard]:
    """Map a target DouZero move (including duplicate ranks) onto distinct live :class:`DetectedCard` objects."""
    if not target_cards:
        return []
    need = Counter(normalize_cards(target_cards))
    chosen: list[DetectedCard] = []

    # Group available cards by rank, picking rightmost-to-leftmost for clean determinism.
    by_rank: dict[int, list[DetectedCard]] = {}
    for card in detected_hand:
        by_rank.setdefault(card.rank, []).append(card)

    for rank, count in need.items():
        pool = by_rank.get(rank, [])
        if len(pool) < count:
            raise ValueError(f"Cannot match rank {rank} x{count} against detected hand (only {len(pool)} available).")
        chosen.extend(pool[:count])
    return chosen


def _is_bomb_move(cards: Sequence[int]) -> bool:
    if not cards:
        return False
    mtype = md.get_move_type(sorted(cards))["type"]
    return mtype in (md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB)


def is_redeal_hand(prev_hand: Sequence[int], new_hand: Sequence[int], *, max_diff: int = 3) -> bool:
    """Return True if two hands differ by more than ``max_diff`` cards (indicating a 流局 redeal)."""
    if not prev_hand or not new_hand:
        return False
    overlap = sum((Counter(prev_hand) & Counter(new_hand)).values())
    return overlap < min(len(prev_hand), len(new_hand)) - max_diff


@dataclass
class GameTracker:
    """Tracks one Dou Di Zhu match with multi-frame debouncing and automatic new-game reset."""

    turn_order: TurnOrder = "clockwise"
    debounce_frames: int = 2

    match_count: int = 0
    stage: TableStage = "idle"
    landlord_seat: SeatName | None = None
    seat_roles: dict[SeatName, Position] = field(default_factory=dict)
    my_hand: list[int] = field(default_factory=list)
    my_hand_cards: list[DetectedCard] = field(default_factory=list)
    three_landlord_cards: list[int] = field(default_factory=list)
    num_cards_left: dict[str, int] = field(
        default_factory=lambda: {"landlord": 20, "landlord_up": 17, "landlord_down": 17}
    )
    played_cards: dict[str, list[int]] = field(
        default_factory=lambda: {"landlord": [], "landlord_up": [], "landlord_down": []}
    )
    last_move_dict: dict[str, list[int]] = field(
        default_factory=lambda: {"landlord": [], "landlord_up": [], "landlord_down": []}
    )
    card_play_action_seq: list[list[int]] = field(default_factory=list)
    bomb_num: int = 0

    # Debounce buffers
    _pending_stage: TableStage | None = field(default=None, init=False, repr=False)
    _pending_stage_count: int = field(default=0, init=False, repr=False)
    _pending_landlord: SeatName | None = field(default=None, init=False, repr=False)
    _pending_landlord_count: int = field(default=0, init=False, repr=False)
    _pending_hand: tuple[int, ...] | None = field(default=None, init=False, repr=False)
    _pending_hand_count: int = field(default=0, init=False, repr=False)
    _pending_opp_play: dict[SeatName, tuple[int, ...]] = field(
        default_factory=lambda: {"left": (), "right": ()},
        init=False,
        repr=False,
    )
    _pending_opp_count: dict[SeatName, int] = field(
        default_factory=lambda: {"left": 0, "right": 0},
        init=False,
        repr=False,
    )
    _opp_empty_count: dict[SeatName, int] = field(
        default_factory=lambda: {"left": 0, "right": 0},
        init=False,
        repr=False,
    )
    _last_seen_opponent_play: dict[SeatName, tuple[int, ...]] = field(
        default_factory=lambda: {"left": (), "right": ()},
        init=False,
        repr=False,
    )
    _saw_my_turn: bool = field(default=False, init=False, repr=False)
    _self_acted_in_turn: bool = field(default=False, init=False, repr=False)
    _waiting_after_my_turn_count: int = field(default=0, init=False, repr=False)
    _last_non_empty_seat: SeatName | None = field(default=None, init=False, repr=False)

    @property
    def my_position(self) -> Position | None:
        """DouZero role assigned to ``self`` once ``landlord_seat`` is known."""
        return self.seat_roles.get("self")

    def reset(self) -> None:
        """Reset all per-match state for a new game."""
        self.match_count += 1
        self.stage = "idle"
        self.landlord_seat = None
        self.seat_roles = {}
        self.my_hand = []
        self.my_hand_cards = []
        self.three_landlord_cards = []
        self.num_cards_left = {"landlord": 20, "landlord_up": 17, "landlord_down": 17}
        self.played_cards = {"landlord": [], "landlord_up": [], "landlord_down": []}
        self.last_move_dict = {"landlord": [], "landlord_up": [], "landlord_down": []}
        self.card_play_action_seq = []
        self.bomb_num = 0
        self._pending_stage = None
        self._pending_stage_count = 0
        self._pending_landlord = None
        self._pending_landlord_count = 0
        self._pending_hand = None
        self._pending_hand_count = 0
        self._pending_opp_play = {"left": (), "right": ()}
        self._pending_opp_count = {"left": 0, "right": 0}
        self._opp_empty_count = {"left": 0, "right": 0}
        self._last_seen_opponent_play = {"left": (), "right": ()}
        self._saw_my_turn = False
        self._self_acted_in_turn = False
        self._waiting_after_my_turn_count = 0
        self._last_non_empty_seat = None
        logger.info("GameTracker reset for match #%d (turn_order=%s).", self.match_count, self.turn_order)

    def set_landlord(self, seat: SeatName) -> None:
        """Assign landlord seat and derive clockwise/counter-clockwise DouZero roles."""
        self.landlord_seat = seat
        self.seat_roles = resolve_seat_roles(seat, turn_order=self.turn_order)

    def record_move(self, seat: SeatName, cards: Sequence[int]) -> None:
        """Record a committed play (or PASS when ``cards`` is empty) for ``seat``."""
        if not self.seat_roles:
            raise RuntimeError("Cannot record move before landlord_seat is set.")
        role = self.seat_roles[seat].value
        move = normalize_cards(cards)
        self.card_play_action_seq.append(move)
        self.last_move_dict[role] = list(move)
        if move:
            self._last_non_empty_seat = seat
            self.played_cards[role] = sort_cards(self.played_cards[role] + move)
            self.num_cards_left[role] = max(0, self.num_cards_left[role] - len(move))
            if _is_bomb_move(move):
                self.bomb_num += 1
            if seat == "self":
                self._self_acted_in_turn = True
                rem = list(self.my_hand)
                for c in move:
                    if c in rem:
                        rem.remove(c)
                self.my_hand = sort_cards(rem)
        elif seat == "self":
            self._self_acted_in_turn = True

    def _debounce_stage(self, observed: TableStage) -> bool:
        if observed == self._pending_stage:
            self._pending_stage_count += 1
        else:
            self._pending_stage = observed
            self._pending_stage_count = 1
        if self._pending_stage_count >= self.debounce_frames:
            changed = observed != self.stage
            self.stage = observed
            return changed
        return False

    def _debounce_hand(self, observed_ranks: tuple[int, ...], cards: list[DetectedCard]) -> bool:
        if observed_ranks == self._pending_hand:
            self._pending_hand_count += 1
        else:
            self._pending_hand = observed_ranks
            self._pending_hand_count = 1
        if self._pending_hand_count >= self.debounce_frames:
            self.my_hand = sort_cards(observed_ranks)
            self.my_hand_cards = list(cards)
            return True
        return False

    def observe(self, obs: TableObservation) -> bool:
        """Ingest one frame's :class:`TableObservation` with debouncing and auto-reset.

        Returns ``True`` if a state update was committed on this frame.
        """
        committed = False

        # Auto reset on new game detection:
        # 1) settled -> bidding
        # 2) fresh bidding phase when stale landlord/played state remains
        # 3) hand size jumps back up noticeably to full opening hand (>=17)
        # 4) all-pass redeal (流局): bidding shows a brand-new ~17-card hand
        if (
            (self.stage == "settled" and obs.stage == "bidding")
            or (obs.stage == "bidding" and (self.landlord_seat is not None or any(self.played_cards.values())))
            or (len(self.my_hand) > 0 and len(self.my_hand) < 15 and len(obs.hand_cards) >= 17)
            or (
                obs.stage == "bidding"
                and len(self.my_hand) >= 15
                and len(obs.hand_cards) >= 15
                and is_redeal_hand(self.my_hand, obs.hand_ranks())
            )
        ):
            self.reset()
            committed = True

        if self._debounce_stage(obs.stage):
            committed = True

        # Ignore cutscene/loading frames without any visible hand cards.
        if obs.stage == "waiting" and not obs.hand_cards:
            return committed

        if obs.stage == "my_turn" and not self._saw_my_turn:
            self._saw_my_turn = True
            self._self_acted_in_turn = False
            self._waiting_after_my_turn_count = 0

        if obs.landlord_seat is not None and obs.stage != "bidding":
            if obs.landlord_seat == self._pending_landlord:
                self._pending_landlord_count += 1
            else:
                self._pending_landlord = obs.landlord_seat
                self._pending_landlord_count = 1
            if self._pending_landlord_count >= self.debounce_frames and obs.landlord_seat != self.landlord_seat:
                self.set_landlord(obs.landlord_seat)
                committed = True

        if obs.bottom_cards and len(obs.bottom_cards) == 3:
            self.three_landlord_cards = sort_cards(c.rank for c in obs.bottom_cards)

        if obs.hand_cards:
            has_raised = any(c.raised for c in obs.hand_cards)
            allow_shrink = obs.stage != "my_turn" and not has_raised
            is_shrinking = bool(self.my_hand) and len(obs.hand_cards) < len(self.my_hand)
            if allow_shrink or not is_shrinking:
                prev_hand = list(self.my_hand)
                hand_key = tuple(sort_cards(c.rank for c in obs.hand_cards))
                if self._debounce_hand(hand_key, obs.hand_cards):
                    committed = True
                    # In assist mode, capture manual plays by diffing confirmed post-turn hand shrinkage.
                    if (
                        allow_shrink
                        and prev_hand
                        and self.seat_roles
                        and 0 < len(prev_hand) - len(self.my_hand) <= 12
                        and Counter(self.my_hand) <= Counter(prev_hand)
                    ):
                        diff = sort_cards((Counter(prev_hand) - Counter(self.my_hand)).elements())
                        self.my_hand = prev_hand
                        self.record_move("self", diff)
                    elif self.my_position is not None:
                        self.num_cards_left[self.my_position.value] = len(self.my_hand)

        # Keep live click coordinates up-to-date even before debounce triggers a rank change.
        if obs.hand_cards and tuple(sort_cards(c.rank for c in obs.hand_cards)) == tuple(self.my_hand):
            self.my_hand_cards = list(obs.hand_cards)

        # In assist mode, record self PASS after leaving my_turn with unchanged hand so LSTM stays 3-player aligned.
        if obs.stage == "waiting" and self._saw_my_turn and self.seat_roles:
            self._waiting_after_my_turn_count += 1
            if self._waiting_after_my_turn_count >= self.debounce_frames:
                if not self._self_acted_in_turn:
                    self.record_move("self", [])
                    committed = True
                self._saw_my_turn = False
                self._self_acted_in_turn = False
                self._waiting_after_my_turn_count = 0

        # Track debounced opponent plays/passes once roles are established and past bidding.
        # Skip transient glitch frames where landlord badge vanished (e.g. click animation / occlusion).
        opp_frame_trustworthy = self.landlord_seat is None or obs.landlord_seat is not None
        if self.seat_roles and obs.stage != "bidding" and opp_frame_trustworthy:
            empty_clear_frames = max(3, self.debounce_frames + 1)
            for seat, played, passed in (
                ("left", obs.left_played, obs.left_passed),
                ("right", obs.right_played, obs.right_passed),
            ):
                event: tuple[int, ...] | None
                if passed:
                    event = (-1,)
                elif played:
                    cleaned_move = sanitize_observed_move([c.rank for c in played])
                    event = tuple(cleaned_move) if cleaned_move else None
                else:
                    event = None

                if event is None:
                    self._opp_empty_count[seat] += 1
                    self._pending_opp_play[seat] = ()
                    self._pending_opp_count[seat] = 0
                    if self._opp_empty_count[seat] >= empty_clear_frames:
                        self._last_seen_opponent_play[seat] = ()
                    continue

                self._opp_empty_count[seat] = 0
                if event == self._pending_opp_play[seat]:
                    self._pending_opp_count[seat] += 1
                else:
                    self._pending_opp_play[seat] = event
                    self._pending_opp_count[seat] = 1

                if (
                    self._pending_opp_count[seat] >= self.debounce_frames
                    and event != self._last_seen_opponent_play[seat]
                ):
                    self._last_seen_opponent_play[seat] = event
                    self.record_move(seat, [] if event == (-1,) else list(event))
                    committed = True

        return committed

    def _sanitize_deck(self) -> tuple[list[int], dict[str, list[int]]]:
        """Trim any OCR/debounce duplicate rank overflow so InfoSet never crashes."""
        safe_hand = list(self.my_hand)
        safe_played = {role: list(cards) for role, cards in self.played_cards.items()}

        total = Counter(safe_hand)
        for cards in safe_played.values():
            total.update(cards)

        for rank, count in list(total.items()):
            limit = FULL_DECK_COUNTS.get(rank, 4)
            if count <= limit:
                continue
            over = count - limit
            logger.warning(
                "Deck overflow detected for rank %s (excess=%d); trimming stale played_cards to keep inference alive.",
                CARD_LABELS.get(rank, str(rank)),
                over,
            )
            while over > 0:
                best_role = max(safe_played, key=lambda r: safe_played[r].count(rank))
                if safe_played[best_role].count(rank) == 0:
                    break
                safe_played[best_role].remove(rank)
                over -= 1
            while over > 0 and rank in safe_hand:
                safe_hand.remove(rank)
                over -= 1

        return sort_cards(safe_hand), safe_played

    def sanitized_snapshot(self) -> tuple[list[int], dict[str, list[int]]]:
        """Return deck-safe copies of ``(my_hand, played_cards)`` without mutating tracked state."""
        return self._sanitize_deck()

    def to_infoset(self, *, live_obs: TableObservation | None = None) -> DouZeroInfoSet:
        """Convert current tracked state into a :class:`DouZeroInfoSet` for DouZero inference."""
        if self.my_position is None:
            raise RuntimeError("Cannot build InfoSet before landlord_seat is determined.")
        if not self.my_hand:
            raise RuntimeError("Cannot build InfoSet with empty hand.")
        safe_hand, safe_played = self._sanitize_deck()
        # Clamp remaining counts into DouZero's valid one-hot range [1, max].
        safe_left = {
            "landlord": max(1, min(20, self.num_cards_left["landlord"])),
            "landlord_up": max(1, min(17, self.num_cards_left["landlord_up"])),
            "landlord_down": max(1, min(17, self.num_cards_left["landlord_down"])),
        }
        live_rival = resolve_live_rival_move(live_obs, turn_order=self.turn_order) if live_obs is not None else None
        if live_rival and md.get_move_type(live_rival)["type"] == md.TYPE_15_WRONG:
            live_rival = None
        effective_seq = [list(m) for m in self.card_play_action_seq]
        # Never treat self's own previous play as the rival move when we regain lead on an empty table.
        if live_rival is None and self._last_non_empty_seat == "self":
            live_rival = []
        if live_rival == [] and self._last_non_empty_seat == "self" and effective_seq:
            trailing_passes = 0
            for m in reversed(effective_seq):
                if m:
                    break
                trailing_passes += 1
            while trailing_passes < 2:
                effective_seq.append([])
                trailing_passes += 1
        return build_infoset(
            self.my_position,
            safe_hand,
            num_cards_left_dict=safe_left,
            three_landlord_cards=self.three_landlord_cards,
            card_play_action_seq=effective_seq,
            played_cards=safe_played,
            last_move_dict=self.last_move_dict,
            bomb_num=self.bomb_num,
            last_move=live_rival,
        )
