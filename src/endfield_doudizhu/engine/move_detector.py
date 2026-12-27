"""Dou Di Zhu move type detection matching DouZero's rules."""

from __future__ import annotations

import collections
from collections.abc import Sequence
from typing import TypedDict

MIN_SINGLE_CARDS = 5
MIN_PAIRS = 3
MIN_TRIPLES = 2

TYPE_0_PASS = 0
TYPE_1_SINGLE = 1
TYPE_2_PAIR = 2
TYPE_3_TRIPLE = 3
TYPE_4_BOMB = 4
TYPE_5_KING_BOMB = 5
TYPE_6_3_1 = 6
TYPE_7_3_2 = 7
TYPE_8_SERIAL_SINGLE = 8
TYPE_9_SERIAL_PAIR = 9
TYPE_10_SERIAL_TRIPLE = 10
TYPE_11_SERIAL_3_1 = 11
TYPE_12_SERIAL_3_2 = 12
TYPE_13_4_2 = 13
TYPE_14_4_22 = 14
TYPE_15_WRONG = 15


class MoveTypeInfo(TypedDict, total=False):
    """Structured result returned by :func:`get_move_type`."""

    type: int
    rank: int
    len: int


def is_continuous_seq(move: Sequence[int]) -> bool:
    """Return True if ``move`` consists of consecutive integer card IDs."""
    return all(move[i + 1] - move[i] == 1 for i in range(len(move) - 1))


def get_move_type(move: Sequence[int]) -> MoveTypeInfo:
    """Classify a sorted Dou Di Zhu move into one of DouZero's move types."""
    cards = sorted(move)
    move_size = len(cards)
    move_dict = collections.Counter(cards)

    if move_size == 0:
        return {"type": TYPE_0_PASS}

    if move_size == 1:
        return {"type": TYPE_1_SINGLE, "rank": cards[0]}

    if move_size == 2:
        if cards[0] == cards[1]:
            return {"type": TYPE_2_PAIR, "rank": cards[0]}
        if cards == [20, 30]:
            return {"type": TYPE_5_KING_BOMB}
        return {"type": TYPE_15_WRONG}

    if move_size == 3:
        if len(move_dict) == 1:
            return {"type": TYPE_3_TRIPLE, "rank": cards[0]}
        return {"type": TYPE_15_WRONG}

    if move_size == 4:
        if len(move_dict) == 1:
            return {"type": TYPE_4_BOMB, "rank": cards[0]}
        if len(move_dict) == 2 and (cards[0] == cards[1] == cards[2] or cards[1] == cards[2] == cards[3]):
            return {"type": TYPE_6_3_1, "rank": cards[1]}
        return {"type": TYPE_15_WRONG}

    if is_continuous_seq(cards):
        return {"type": TYPE_8_SERIAL_SINGLE, "rank": cards[0], "len": move_size}

    if move_size == 5:
        if len(move_dict) == 2:
            return {"type": TYPE_7_3_2, "rank": cards[2]}
        return {"type": TYPE_15_WRONG}

    count_dict: dict[int, int] = collections.defaultdict(int)
    for n in move_dict.values():
        count_dict[n] += 1

    if (
        move_size == 6
        and len(move_dict) in (2, 3)
        and count_dict.get(4) == 1
        and (count_dict.get(2) == 1 or count_dict.get(1) == 2)
    ):
        return {"type": TYPE_13_4_2, "rank": cards[2]}

    if move_size == 8 and (
        (len(move_dict) in (2, 3) and count_dict.get(4) == 1 and count_dict.get(2) == 2) or count_dict.get(4) == 2
    ):
        return {"type": TYPE_14_4_22, "rank": max(c for c, n in move_dict.items() if n == 4)}

    mdkeys = sorted(move_dict.keys())
    if len(move_dict) == count_dict.get(2) and is_continuous_seq(mdkeys):
        return {"type": TYPE_9_SERIAL_PAIR, "rank": mdkeys[0], "len": len(mdkeys)}

    if len(move_dict) == count_dict.get(3) and is_continuous_seq(mdkeys):
        return {"type": TYPE_10_SERIAL_TRIPLE, "rank": mdkeys[0], "len": len(mdkeys)}

    if count_dict.get(3, 0) >= MIN_TRIPLES:
        serial_3: list[int] = []
        single: list[int] = []
        pair: list[int] = []

        for k, v in move_dict.items():
            if v == 3:
                serial_3.append(k)
            elif v == 1:
                single.append(k)
            elif v == 2:
                pair.append(k)
            else:
                return {"type": TYPE_15_WRONG}

        serial_3.sort()
        if is_continuous_seq(serial_3):
            if len(serial_3) == len(single) + len(pair) * 2:
                return {"type": TYPE_11_SERIAL_3_1, "rank": serial_3[0], "len": len(serial_3)}
            if len(serial_3) == len(pair) and len(move_dict) == len(serial_3) * 2:
                return {"type": TYPE_12_SERIAL_3_2, "rank": serial_3[0], "len": len(serial_3)}

        if len(serial_3) == 4:
            if is_continuous_seq(serial_3[1:]):
                return {"type": TYPE_11_SERIAL_3_1, "rank": serial_3[1], "len": len(serial_3) - 1}
            if is_continuous_seq(serial_3[:-1]):
                return {"type": TYPE_11_SERIAL_3_1, "rank": serial_3[0], "len": len(serial_3) - 1}

    return {"type": TYPE_15_WRONG}
