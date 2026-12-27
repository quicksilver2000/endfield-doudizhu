"""Legal move generation and response filtering matching DouZero rules."""

from __future__ import annotations

import collections
import itertools
from collections.abc import Sequence

from endfield_doudizhu.engine import move_detector as md


def _select(cards: Sequence[int], num: int) -> list[list[int]]:
    return [list(combo) for combo in itertools.combinations(cards, num)]


def _dedupe_sorted(moves: Sequence[list[int]]) -> list[list[int]]:
    seen: set[tuple[int, ...]] = set()
    unique: list[list[int]] = []
    for move in moves:
        s = sorted(move)
        key = tuple(s)
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


class MovesGenerator:
    """Generate all legal Dou Di Zhu card combinations from a hand."""

    def __init__(self, cards_list: Sequence[int]) -> None:
        self.cards_list: list[int] = sorted(cards_list)
        self.cards_dict: dict[int, int] = collections.defaultdict(int)
        for card in self.cards_list:
            self.cards_dict[card] += 1

        self.single_card_moves = self.gen_type_1_single()
        self.pair_moves = self.gen_type_2_pair()
        self.triple_cards_moves = self.gen_type_3_triple()
        self.bomb_moves = self.gen_type_4_bomb()
        self.final_bomb_moves = self.gen_type_5_king_bomb()

    def _gen_serial_moves(
        self,
        cards: Sequence[int],
        min_serial: int,
        repeat: int = 1,
        repeat_num: int = 0,
    ) -> list[list[int]]:
        if repeat_num < min_serial:
            repeat_num = 0

        single_cards = sorted(set(cards))
        seq_records: list[tuple[int, int]] = []
        moves: list[list[int]] = []

        start = i = 0
        longest = 1
        while i < len(single_cards):
            if i + 1 < len(single_cards) and single_cards[i + 1] - single_cards[i] == 1:
                longest += 1
                i += 1
            else:
                seq_records.append((start, longest))
                i += 1
                start = i
                longest = 1

        for start, longest in seq_records:
            if longest < min_serial:
                continue
            longest_list = single_cards[start : start + longest]

            if repeat_num == 0:
                steps = min_serial
                while steps <= longest:
                    index = 0
                    while steps + index <= longest:
                        moves.append(sorted(longest_list[index : index + steps] * repeat))
                        index += 1
                    steps += 1
            else:
                if longest < repeat_num:
                    continue
                index = 0
                while index + repeat_num <= longest:
                    moves.append(sorted(longest_list[index : index + repeat_num] * repeat))
                    index += 1

        return moves

    def gen_type_1_single(self) -> list[list[int]]:
        return [[card] for card in sorted(set(self.cards_list))]

    def gen_type_2_pair(self) -> list[list[int]]:
        return [[k, k] for k, v in sorted(self.cards_dict.items()) if v >= 2]

    def gen_type_3_triple(self) -> list[list[int]]:
        return [[k, k, k] for k, v in sorted(self.cards_dict.items()) if v >= 3]

    def gen_type_4_bomb(self) -> list[list[int]]:
        return [[k, k, k, k] for k, v in sorted(self.cards_dict.items()) if v == 4]

    def gen_type_5_king_bomb(self) -> list[list[int]]:
        if 20 in self.cards_dict and 30 in self.cards_dict:
            return [[20, 30]]
        return []

    def gen_type_6_3_1(self) -> list[list[int]]:
        return [
            sorted(single + triple)
            for single in self.single_card_moves
            for triple in self.triple_cards_moves
            if single[0] != triple[0]
        ]

    def gen_type_7_3_2(self) -> list[list[int]]:
        return [
            sorted(pair + triple)
            for pair in self.pair_moves
            for triple in self.triple_cards_moves
            if pair[0] != triple[0]
        ]

    def gen_type_8_serial_single(self, repeat_num: int = 0) -> list[list[int]]:
        return self._gen_serial_moves(self.cards_list, md.MIN_SINGLE_CARDS, repeat=1, repeat_num=repeat_num)

    def gen_type_9_serial_pair(self, repeat_num: int = 0) -> list[list[int]]:
        pairs = [k for k, v in self.cards_dict.items() if v >= 2]
        return self._gen_serial_moves(pairs, md.MIN_PAIRS, repeat=2, repeat_num=repeat_num)

    def gen_type_10_serial_triple(self, repeat_num: int = 0) -> list[list[int]]:
        triples = [k for k, v in self.cards_dict.items() if v >= 3]
        return self._gen_serial_moves(triples, md.MIN_TRIPLES, repeat=3, repeat_num=repeat_num)

    def gen_type_11_serial_3_1(self, repeat_num: int = 0) -> list[list[int]]:
        serial_3_moves = self.gen_type_10_serial_triple(repeat_num=repeat_num)
        serial_3_1_moves: list[list[int]] = []
        for s3 in serial_3_moves:
            s3_set = set(s3)
            new_cards = [c for c in self.cards_list if c not in s3_set]
            for kickers in _select(new_cards, len(s3_set)):
                serial_3_1_moves.append(s3 + kickers)
        return _dedupe_sorted(serial_3_1_moves)

    def gen_type_12_serial_3_2(self, repeat_num: int = 0) -> list[list[int]]:
        serial_3_moves = self.gen_type_10_serial_triple(repeat_num=repeat_num)
        pair_set = sorted(k for k, v in self.cards_dict.items() if v >= 2)
        serial_3_2_moves: list[list[int]] = []
        for s3 in serial_3_moves:
            s3_set = set(s3)
            pair_candidates = [p for p in pair_set if p not in s3_set]
            for kickers in _select(pair_candidates, len(s3_set)):
                serial_3_2_moves.append(sorted(s3 + kickers * 2))
        return _dedupe_sorted(serial_3_2_moves)

    def gen_type_13_4_2(self) -> list[list[int]]:
        four_cards = [k for k, v in sorted(self.cards_dict.items()) if v == 4]
        result: list[list[int]] = []
        for fc in four_cards:
            others = [c for c in self.cards_list if c != fc]
            for kickers in _select(others, 2):
                result.append([fc] * 4 + kickers)
        return _dedupe_sorted(result)

    def gen_type_14_4_22(self) -> list[list[int]]:
        four_cards = [k for k, v in sorted(self.cards_dict.items()) if v == 4]
        result: list[list[int]] = []
        for fc in four_cards:
            pair_candidates = [k for k, v in sorted(self.cards_dict.items()) if k != fc and v >= 2]
            for kickers in _select(pair_candidates, 2):
                result.append([fc] * 4 + [kickers[0], kickers[0], kickers[1], kickers[1]])
        return _dedupe_sorted(result)

    def gen_moves(self) -> list[list[int]]:
        moves: list[list[int]] = []
        moves.extend(self.gen_type_1_single())
        moves.extend(self.gen_type_2_pair())
        moves.extend(self.gen_type_3_triple())
        moves.extend(self.gen_type_4_bomb())
        moves.extend(self.gen_type_5_king_bomb())
        moves.extend(self.gen_type_6_3_1())
        moves.extend(self.gen_type_7_3_2())
        moves.extend(self.gen_type_8_serial_single())
        moves.extend(self.gen_type_9_serial_pair())
        moves.extend(self.gen_type_10_serial_triple())
        moves.extend(self.gen_type_11_serial_3_1())
        moves.extend(self.gen_type_12_serial_3_2())
        moves.extend(self.gen_type_13_4_2())
        moves.extend(self.gen_type_14_4_22())
        return _dedupe_sorted(moves)


def _filter_by_first(moves: Sequence[list[int]], rival_move: Sequence[int]) -> list[list[int]]:
    rival_rank = sorted(rival_move)[0]
    return [sorted(m) for m in moves if sorted(m)[0] > rival_rank]


def _filter_by_index(moves: Sequence[list[int]], rival_move: Sequence[int], idx: int) -> list[list[int]]:
    rival_rank = sorted(rival_move)[idx]
    return [sorted(m) for m in moves if sorted(m)[idx] > rival_rank]


def _filter_by_count(moves: Sequence[list[int]], rival_move: Sequence[int], target_count: int) -> list[list[int]]:
    rival_counter = collections.Counter(rival_move)
    rival_rank = max(k for k, v in rival_counter.items() if v == target_count)
    filtered: list[list[int]] = []
    for move in moves:
        counter = collections.Counter(move)
        my_rank = max(k for k, v in counter.items() if v == target_count)
        if my_rank > rival_rank:
            filtered.append(sorted(move))
    return filtered


def generate_legal_moves(hand_cards: Sequence[int], rival_move: Sequence[int] | None = None) -> list[list[int]]:
    """Return all sorted, deduplicated legal actions given ``hand_cards`` and ``rival_move``.

    When ``rival_move`` is empty or None, the player is leading and ``[]`` (PASS) is NOT legal.
    When ``rival_move`` is non-empty, ``[]`` (PASS) is always included as a legal option.
    """
    rival = sorted(rival_move) if rival_move else []
    mg = MovesGenerator(hand_cards)

    rival_type = md.get_move_type(rival)
    move_type = rival_type["type"]
    move_len = rival_type.get("len", 1)

    if move_type == md.TYPE_15_WRONG:
        raise ValueError(f"Invalid rival move: {rival!r}")

    moves: list[list[int]]
    if move_type == md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif move_type == md.TYPE_1_SINGLE:
        moves = _filter_by_first(mg.gen_type_1_single(), rival)
    elif move_type == md.TYPE_2_PAIR:
        moves = _filter_by_first(mg.gen_type_2_pair(), rival)
    elif move_type == md.TYPE_3_TRIPLE:
        moves = _filter_by_first(mg.gen_type_3_triple(), rival)
    elif move_type == md.TYPE_4_BOMB:
        moves = _filter_by_first(mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rival)
    elif move_type == md.TYPE_5_KING_BOMB:
        moves = []
    elif move_type == md.TYPE_6_3_1:
        moves = _filter_by_index(mg.gen_type_6_3_1(), rival, 1)
    elif move_type == md.TYPE_7_3_2:
        moves = _filter_by_index(mg.gen_type_7_3_2(), rival, 2)
    elif move_type == md.TYPE_8_SERIAL_SINGLE:
        moves = _filter_by_first(mg.gen_type_8_serial_single(repeat_num=move_len), rival)
    elif move_type == md.TYPE_9_SERIAL_PAIR:
        moves = _filter_by_first(mg.gen_type_9_serial_pair(repeat_num=move_len), rival)
    elif move_type == md.TYPE_10_SERIAL_TRIPLE:
        moves = _filter_by_first(mg.gen_type_10_serial_triple(repeat_num=move_len), rival)
    elif move_type == md.TYPE_11_SERIAL_3_1:
        moves = _filter_by_count(mg.gen_type_11_serial_3_1(repeat_num=move_len), rival, 3)
    elif move_type == md.TYPE_12_SERIAL_3_2:
        moves = _filter_by_count(mg.gen_type_12_serial_3_2(repeat_num=move_len), rival, 3)
    elif move_type == md.TYPE_13_4_2:
        moves = _filter_by_index(mg.gen_type_13_4_2(), rival, 2)
    elif move_type == md.TYPE_14_4_22:
        moves = _filter_by_count(mg.gen_type_14_4_22(), rival, 4)
    else:
        moves = []

    if move_type not in (md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB):
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if rival:
        moves.append([])

    return _dedupe_sorted(moves)
