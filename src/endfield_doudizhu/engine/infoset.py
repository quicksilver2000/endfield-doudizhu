"""InfoSet representation and DouZero observation tensor encoding."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from endfield_doudizhu.config import Position
from endfield_doudizhu.engine.card_utils import CARD_TO_COLUMN, normalize_cards, remaining_cards
from endfield_doudizhu.engine.move_generator import generate_legal_moves

_NUM_ONES_TO_ARRAY: dict[int, NDArray[np.int8]] = {
    0: np.array([0, 0, 0, 0], dtype=np.int8),
    1: np.array([1, 0, 0, 0], dtype=np.int8),
    2: np.array([1, 1, 0, 0], dtype=np.int8),
    3: np.array([1, 1, 1, 0], dtype=np.int8),
    4: np.array([1, 1, 1, 1], dtype=np.int8),
}


@dataclass(frozen=True, slots=True)
class DouZeroInfoSet:
    """Snapshot of observable game state required for DouZero inference."""

    player_position: Position
    player_hand_cards: list[int]
    num_cards_left_dict: dict[str, int]
    three_landlord_cards: list[int]
    card_play_action_seq: list[list[int]]
    other_hand_cards: list[int]
    legal_actions: list[list[int]]
    last_move: list[int]
    last_move_dict: dict[str, list[int]]
    played_cards: dict[str, list[int]]
    bomb_num: int


def cards_to_array(cards: Sequence[int]) -> NDArray[np.int8]:
    """Encode a list of DouZero card IDs into a 54-dim binary matrix vector."""
    if not cards:
        return np.zeros(54, dtype=np.int8)

    matrix = np.zeros((4, 13), dtype=np.int8)
    jokers = np.zeros(2, dtype=np.int8)
    for card, count in Counter(cards).items():
        if card < 20:
            matrix[:, CARD_TO_COLUMN[card]] = _NUM_ONES_TO_ARRAY[count]
        elif card == 20:
            jokers[0] = 1
        elif card == 30:
            jokers[1] = 1
    return np.concatenate((matrix.flatten("F"), jokers))


def _one_hot_cards_left(num_left: int, max_cards: int) -> NDArray[np.float64]:
    if not (1 <= num_left <= max_cards):
        raise ValueError(f"num_left={num_left} out of valid range [1, {max_cards}]")
    one_hot = np.zeros(max_cards, dtype=np.float64)
    one_hot[num_left - 1] = 1.0
    return one_hot


def _one_hot_bomb(bomb_num: int) -> NDArray[np.float64]:
    if not (0 <= bomb_num < 15):
        raise ValueError(f"bomb_num={bomb_num} out of valid range [0, 14]")
    one_hot = np.zeros(15, dtype=np.float64)
    one_hot[bomb_num] = 1.0
    return one_hot


def _process_action_seq(sequence: Sequence[Sequence[int]], length: int = 15) -> list[list[int]]:
    tail = [list(m) for m in sequence[-length:]]
    if len(tail) < length:
        return [[] for _ in range(length - len(tail))] + tail
    return tail


def _action_seq_to_array(action_seq_list: Sequence[Sequence[int]]) -> NDArray[np.float64]:
    arr = np.zeros((len(action_seq_list), 54), dtype=np.float64)
    for row, cards in enumerate(action_seq_list):
        arr[row, :] = cards_to_array(cards)
    return arr.reshape(5, 162)


def encode_obs(infoset: DouZeroInfoSet) -> dict[str, NDArray[np.float32]]:
    """Encode ``infoset`` into batched ``z_batch`` and ``x_batch`` float32 arrays.

    Shapes:
    - ``z_batch``: ``(N, 5, 162)``
    - ``x_batch``: ``(N, 373)`` for ``landlord``, ``(N, 484)`` for ``landlord_up`` / ``landlord_down``
    where ``N = len(infoset.legal_actions)``.
    """
    n_actions = len(infoset.legal_actions)
    if n_actions == 0:
        raise ValueError("Cannot encode observation with zero legal actions.")

    my_hand = cards_to_array(infoset.player_hand_cards)
    my_hand_b = np.repeat(my_hand[np.newaxis, :], n_actions, axis=0)

    other_hand = cards_to_array(infoset.other_hand_cards)
    other_hand_b = np.repeat(other_hand[np.newaxis, :], n_actions, axis=0)

    last_action = cards_to_array(infoset.last_move)
    last_action_b = np.repeat(last_action[np.newaxis, :], n_actions, axis=0)

    my_action_b = np.zeros((n_actions, 54), dtype=np.float64)
    for idx, action in enumerate(infoset.legal_actions):
        my_action_b[idx, :] = cards_to_array(action)

    bomb_b = np.repeat(_one_hot_bomb(infoset.bomb_num)[np.newaxis, :], n_actions, axis=0)

    if infoset.player_position == Position.LANDLORD:
        up_left_b = np.repeat(
            _one_hot_cards_left(infoset.num_cards_left_dict["landlord_up"], 17)[np.newaxis, :],
            n_actions,
            axis=0,
        )
        down_left_b = np.repeat(
            _one_hot_cards_left(infoset.num_cards_left_dict["landlord_down"], 17)[np.newaxis, :],
            n_actions,
            axis=0,
        )
        up_played_b = np.repeat(cards_to_array(infoset.played_cards["landlord_up"])[np.newaxis, :], n_actions, axis=0)
        down_played_b = np.repeat(
            cards_to_array(infoset.played_cards["landlord_down"])[np.newaxis, :],
            n_actions,
            axis=0,
        )
        x_batch = np.hstack(
            (
                my_hand_b,
                other_hand_b,
                last_action_b,
                up_played_b,
                down_played_b,
                up_left_b,
                down_left_b,
                bomb_b,
                my_action_b,
            )
        )
    else:
        teammate_pos = "landlord_down" if infoset.player_position == Position.LANDLORD_UP else "landlord_up"
        landlord_played_b = np.repeat(
            cards_to_array(infoset.played_cards["landlord"])[np.newaxis, :],
            n_actions,
            axis=0,
        )
        teammate_played_b = np.repeat(
            cards_to_array(infoset.played_cards[teammate_pos])[np.newaxis, :],
            n_actions,
            axis=0,
        )
        last_landlord_b = np.repeat(
            cards_to_array(infoset.last_move_dict["landlord"])[np.newaxis, :],
            n_actions,
            axis=0,
        )
        last_teammate_b = np.repeat(
            cards_to_array(infoset.last_move_dict[teammate_pos])[np.newaxis, :],
            n_actions,
            axis=0,
        )
        landlord_left_b = np.repeat(
            _one_hot_cards_left(infoset.num_cards_left_dict["landlord"], 20)[np.newaxis, :],
            n_actions,
            axis=0,
        )
        teammate_left_b = np.repeat(
            _one_hot_cards_left(infoset.num_cards_left_dict[teammate_pos], 17)[np.newaxis, :],
            n_actions,
            axis=0,
        )
        x_batch = np.hstack(
            (
                my_hand_b,
                other_hand_b,
                landlord_played_b,
                teammate_played_b,
                last_action_b,
                last_landlord_b,
                last_teammate_b,
                landlord_left_b,
                teammate_left_b,
                bomb_b,
                my_action_b,
            )
        )

    z = _action_seq_to_array(_process_action_seq(infoset.card_play_action_seq))
    z_batch = np.repeat(z[np.newaxis, :, :], n_actions, axis=0)
    return {
        "z_batch": z_batch.astype(np.float32),
        "x_batch": x_batch.astype(np.float32),
    }


def _resolve_rival_move(action_seq: Sequence[Sequence[int]]) -> list[int]:
    if not action_seq:
        return []
    if action_seq[-1]:
        return list(action_seq[-1])
    if len(action_seq) >= 2:
        return list(action_seq[-2])
    return []


def build_infoset(
    position: Position | str,
    hand_cards: Sequence[int],
    *,
    num_cards_left_dict: Mapping[str, int],
    three_landlord_cards: Sequence[int] = (),
    card_play_action_seq: Sequence[Sequence[int]] = (),
    played_cards: Mapping[str, Sequence[int]] | None = None,
    last_move_dict: Mapping[str, Sequence[int]] | None = None,
    bomb_num: int = 0,
    last_move: Sequence[int] | None = None,
    legal_actions: Sequence[Sequence[int]] | None = None,
) -> DouZeroInfoSet:
    """Construct a validated :class:`DouZeroInfoSet` from observable state."""
    pos = Position(position)
    hand = normalize_cards(hand_cards)
    seq = [normalize_cards(m) for m in card_play_action_seq]
    played: dict[str, list[int]] = {
        "landlord": normalize_cards((played_cards or {}).get("landlord", ())),
        "landlord_up": normalize_cards((played_cards or {}).get("landlord_up", ())),
        "landlord_down": normalize_cards((played_cards or {}).get("landlord_down", ())),
    }
    last_dict: dict[str, list[int]] = {
        "landlord": normalize_cards((last_move_dict or {}).get("landlord", ())),
        "landlord_up": normalize_cards((last_move_dict or {}).get("landlord_up", ())),
        "landlord_down": normalize_cards((last_move_dict or {}).get("landlord_down", ())),
    }
    rival = normalize_cards(last_move) if last_move is not None else _resolve_rival_move(seq)
    all_seen = hand + played["landlord"] + played["landlord_up"] + played["landlord_down"]
    others = remaining_cards(all_seen)
    actions = (
        [normalize_cards(a) for a in legal_actions] if legal_actions is not None else generate_legal_moves(hand, rival)
    )
    return DouZeroInfoSet(
        player_position=pos,
        player_hand_cards=hand,
        num_cards_left_dict={k: int(v) for k, v in num_cards_left_dict.items()},
        three_landlord_cards=normalize_cards(three_landlord_cards),
        card_play_action_seq=seq,
        other_hand_cards=others,
        legal_actions=actions,
        last_move=rival,
        last_move_dict=last_dict,
        played_cards=played,
        bomb_num=int(bomb_num),
    )
