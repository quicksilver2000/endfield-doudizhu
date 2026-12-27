"""Card rank encoding and helper utilities matching DouZero conventions.

Integer card IDs used by DouZero:
- 3..10 -> 3..10
- J -> 11, Q -> 12, K -> 13, A -> 14
- 2 -> 17 (intentionally non-consecutive with A so straights cannot include 2)
- Small Joker (小王 / X / SJ) -> 20
- Big Joker (大王 / D / BJ) -> 30
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence

ALL_CARD_RANKS: tuple[int, ...] = (3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 17, 20, 30)

CARD_LABELS: dict[int, str] = {
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
    17: "2",
    20: "SJ",
    30: "BJ",
}

CARD_DISPLAY_ZH: dict[int, str] = {
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
    17: "2",
    20: "小王",
    30: "大王",
}

_LABEL_TO_ID: dict[str, int] = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 17,
    "X": 20,
    "SJ": 20,
    "SMALL_JOKER": 20,
    "BLACK_JOKER": 20,
    "小王": 20,
    "D": 30,
    "BJ": 30,
    "BIG_JOKER": 30,
    "RED_JOKER": 30,
    "大王": 30,
}

FULL_DECK_COUNTS: dict[int, int] = {rank: (1 if rank in (20, 30) else 4) for rank in ALL_CARD_RANKS}

FULL_DECK: tuple[int, ...] = tuple(rank for rank in ALL_CARD_RANKS for _ in range(FULL_DECK_COUNTS[rank]))

CARD_TO_COLUMN: dict[int, int] = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
}


def parse_card(card: int | str) -> int:
    """Convert a card rank string or integer into a DouZero integer card ID."""
    if isinstance(card, bool):
        raise ValueError(f"Invalid card rank: {card!r}")
    if isinstance(card, int):
        if card in CARD_LABELS:
            return card
        raise ValueError(f"Invalid DouZero card ID: {card!r}")
    token = card.strip().upper()
    if token in _LABEL_TO_ID:
        return _LABEL_TO_ID[token]
    if card.strip() in _LABEL_TO_ID:
        return _LABEL_TO_ID[card.strip()]
    raise ValueError(f"Unknown card rank label: {card!r}")


def parse_cards(cards: str | Iterable[int | str]) -> list[int]:
    """Parse a card sequence (iterable of labels/IDs or compact/space-separated string)."""
    if isinstance(cards, str):
        stripped = cards.strip()
        if not stripped or stripped.lower() == "pass":
            return []
        if " " in stripped or "," in stripped:
            tokens = [t for t in stripped.replace(",", " ").split() if t]
            return sort_cards(parse_card(t) for t in tokens)
        result: list[int] = []
        i = 0
        while i < len(stripped):
            if stripped.startswith("10", i):
                result.append(10)
                i += 2
            elif stripped.startswith(("小王", "大王"), i) or stripped[i : i + 2].upper() in ("SJ", "BJ"):
                result.append(parse_card(stripped[i : i + 2]))
                i += 2
            else:
                result.append(parse_card(stripped[i]))
                i += 1
        return sort_cards(result)
    return sort_cards(parse_card(c) for c in cards)


def normalize_cards(cards: Iterable[int]) -> list[int]:
    """Validate and sort integer DouZero card IDs."""
    validated: list[int] = []
    for c in cards:
        if c not in CARD_LABELS:
            raise ValueError(f"Invalid DouZero card ID: {c!r}")
        validated.append(int(c))
    validated.sort()
    return validated


def sort_cards(cards: Iterable[int]) -> list[int]:
    """Sort card IDs in ascending DouZero rank order."""
    return sorted(cards)


def cards_to_counter(cards: Iterable[int]) -> Counter[int]:
    """Return a Counter of DouZero card IDs after validation."""
    return Counter(normalize_cards(cards))


def remaining_cards(excluded_cards: Sequence[int]) -> list[int]:
    """Return the remaining cards in a 54-card deck excluding ``excluded_cards``."""
    excluded = cards_to_counter(excluded_cards)
    rem: list[int] = []
    for rank in ALL_CARD_RANKS:
        left = FULL_DECK_COUNTS[rank] - excluded.get(rank, 0)
        if left < 0:
            raise ValueError(f"Card rank {CARD_LABELS[rank]} exceeds 54-card deck count (excess {-left}).")
        rem.extend([rank] * left)
    return rem


def format_cards(cards: Sequence[int], *, zh: bool = False) -> str:
    """Format a card list for display (empty list formats as PASS / 不出)."""
    if not cards:
        return "不出" if zh else "PASS"
    table = CARD_DISPLAY_ZH if zh else CARD_LABELS
    return " ".join(table[c] for c in sort_cards(cards))
