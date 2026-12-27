"""Card detection abstraction and template-matching implementation.

Provides dynamic real-time card bounding boxes and click centers (never fixed slot coordinates),
and defines a clean :class:`CardDetector` interface so a lightweight ONNX/YOLO detector can be
plugged in later without changing callers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from endfield_doudizhu.engine.card_utils import parse_card
from endfield_doudizhu.paths import cards_dir
from endfield_doudizhu.vision.roi_config import RoiRect

DEFAULT_CARDS_TEMPLATE_DIR = cards_dir()

# Hand card geometry measured at 1280x720:
# - Normal top edge y=458, raised (selected) top edge y=443 (~15px lift).
# - Rank corner glyph occupies y=462..493 (~30x31), overlapping neighbor cards spaced ~35-36px apart.
HAND_RAISED_DELTA_PX = 9
HAND_CLICK_OFFSET_Y = 48
HAND_CLICK_OFFSET_X = 16


@dataclass(frozen=True, slots=True)
class DetectedCard:
    """A single recognized card with real-time coordinates in full-frame space."""

    rank: int
    box: RoiRect
    center: tuple[int, int]
    confidence: float
    raised: bool = False


class CardDetector(ABC):
    """Abstract card detector interface (swap TemplateCardDetector for ONNX/YOLO seamlessly)."""

    @abstractmethod
    def detect_cards(
        self,
        image: NDArray[Any],
        roi: RoiRect,
        *,
        is_hand: bool = False,
        scales: Sequence[float] = (1.0,),
        threshold: float = 0.78,
    ) -> list[DetectedCard]:
        """Detect cards inside ``roi`` and return coordinates in ``image`` space."""


def _read_image_unicode(path: Path) -> NDArray[Any]:
    raw = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Failed to decode template image: {path}")
    return image


def _parse_rank_from_stem(stem: str) -> int | None:
    base = stem.split("_", 1)[0].strip()
    if not base:
        return None
    try:
        return parse_card(base)
    except ValueError:
        return None


def _is_pink_foreground(bgr_patch: NDArray[Any]) -> bool:
    """Distinguish pink Big Joker (大王, rank 30) from black Small Joker (小王, rank 20)."""
    if bgr_patch.size == 0:
        return False
    b, g, r = (
        bgr_patch[:, :, 0].astype(np.int16),
        bgr_patch[:, :, 1].astype(np.int16),
        bgr_patch[:, :, 2].astype(np.int16),
    )
    # Ink pixels are visibly darker than white card background.
    ink_mask = (g < 200) | (r < 200) | (b < 200)
    if int(ink_mask.sum()) < 15:
        return False
    pink_mask = ink_mask & ((r - g) > 45) & (r > 130)
    return float(pink_mask.sum()) / float(ink_mask.sum()) >= 0.35


@dataclass(frozen=True, slots=True)
class _TemplateEntry:
    rank: int
    gray: NDArray[Any]
    is_joker: bool
    is_played_variant: bool = False


def _ink_gray(bgr: NDArray[Any]) -> NDArray[Any]:
    """Channel-minimum grayscale so both pink and black card ink have identical dark contrast."""
    return np.min(bgr, axis=2)


class TemplateCardDetector(CardDetector):
    """Grayscale NCC template matcher with Joker color disambiguation and horizontal NMS."""

    def __init__(self, templates_dir: Path | None = None) -> None:
        self.templates_dir = templates_dir or DEFAULT_CARDS_TEMPLATE_DIR
        self._templates: list[_TemplateEntry] = []
        self._load_templates()

    @property
    def loaded_ranks(self) -> set[int]:
        """Set of DouZero rank IDs for which at least one template is loaded."""
        return {entry.rank for entry in self._templates}

    def _load_templates(self) -> None:
        if not self.templates_dir.is_dir():
            return
        for path in sorted(self.templates_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
                continue
            rank = _parse_rank_from_stem(path.stem)
            if rank is None:
                continue
            color_img = _read_image_unicode(path)
            gray = _ink_gray(color_img)
            self._templates.append(
                _TemplateEntry(
                    rank=rank,
                    gray=gray,
                    is_joker=rank in (20, 30),
                    is_played_variant="_" in path.stem,
                )
            )

    def detect_cards(
        self,
        image: NDArray[Any],
        roi: RoiRect,
        *,
        is_hand: bool = False,
        scales: Sequence[float] = (1.0,),
        threshold: float = 0.78,
    ) -> list[DetectedCard]:
        """Detect cards dynamically inside ``roi``, returning full-frame centers and raised flags."""
        if not self._templates or image.size == 0:
            return []

        crop_bgr = roi.crop(image)
        if crop_bgr.size == 0:
            return []
        crop_gray = _ink_gray(crop_bgr)
        ch, cw = crop_gray.shape[:2]

        # Collect raw detections: (score, x, y, w, h, rank, is_joker)
        candidates: list[tuple[float, int, int, int, int, int, bool]] = []
        joker_matched_for_scale: set[float] = set()

        for scale in scales:
            if scale <= 0:
                continue
            for entry in self._templates:
                if is_hand and entry.is_played_variant:
                    continue
                # BJ and SJ have identical grayscale glyphs; match once per scale and disambiguate via chroma.
                if entry.is_joker:
                    if scale in joker_matched_for_scale:
                        continue
                    joker_matched_for_scale.add(scale)

                # Perspective shear on played cards reduces full vertical JOKER template score;
                # match upper 55px ("JOK") slice for non-hand Jokers while keeping full glyph in hand.
                src_gray = (
                    entry.gray[: min(55, entry.gray.shape[0]), :] if (entry.is_joker and not is_hand) else (entry.gray)
                )
                th = max(4, round(src_gray.shape[0] * scale))
                tw = max(4, round(src_gray.shape[1] * scale))
                if th > ch or tw > cw:
                    continue

                tpl = (
                    src_gray
                    if abs(scale - 1.0) < 1e-6
                    else cv2.resize(
                        src_gray,
                        (tw, th),
                        interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC,
                    )
                )
                result = cv2.matchTemplate(crop_gray, tpl, cv2.TM_CCOEFF_NORMED)
                if entry.is_joker and is_hand:
                    min_score = threshold - 0.04
                elif entry.is_played_variant:
                    min_score = max(threshold, 0.78)
                else:
                    min_score = threshold
                ys, xs = np.where(result >= min_score)

                for py, px in zip(ys.tolist(), xs.tolist(), strict=True):
                    score = float(result[py, px])
                    rank = entry.rank
                    if entry.is_joker:
                        patch = crop_bgr[py : py + th, px : px + tw]
                        rank = 30 if _is_pink_foreground(patch) else 20
                        # Reject faint false positives on plain white card strips
                        if not _has_enough_ink(patch):
                            continue
                    else:
                        patch = crop_bgr[py : py + th, px : px + tw]
                        if not _has_enough_ink(patch):
                            continue
                    candidates.append((score, px, py, tw, th, rank, entry.is_joker))

        if not candidates:
            return []

        # Non-maximum suppression keeping highest score per card slot.
        # Hand cards are spaced ~35px apart at scale 1.0; played cards ~22px apart at scale ~0.625.
        min_scale = min(scales) if scales else 1.0
        min_dx = max(12, round(24 * min_scale))
        min_dy = max(14, round(28 * min_scale))

        candidates.sort(key=lambda c: c[0], reverse=True)
        accepted: list[tuple[float, int, int, int, int, int, bool]] = []
        for cand in candidates:
            score, x, y, w, h, rank, is_joker = cand
            cx = x + w * 0.5
            if any(abs(cx - (a[1] + a[3] * 0.5)) < min_dx and abs(y - a[2]) < min_dy for a in accepted):
                continue
            accepted.append(cand)

        # For non-hand rows (bottom_cards, played cards), discard suit-icon false positives
        # that appear below the card rank row.
        if not is_hand and accepted:
            top_y = min(c[2] for c in accepted)
            row_tol = max(10, round(16 * min_scale))
            accepted = [c for c in accepted if abs(c[2] - top_y) <= row_tol]

        # Sort left-to-right for stable reading order.
        accepted.sort(key=lambda c: c[1])

        # Compute baseline y for raised-card detection in hand row.
        baseline_y = max(c[2] for c in accepted) if is_hand else 0
        results: list[DetectedCard] = []
        for score, x, y, w, h, rank, is_joker in accepted:
            abs_x = roi.x + x
            abs_y = roi.y + y
            box = RoiRect(x=abs_x, y=abs_y, w=w, h=h)
            if is_hand:
                raised = (baseline_y - y) >= HAND_RAISED_DELTA_PX
                click_x = abs_x + min(w // 2, HAND_CLICK_OFFSET_X)
                click_y = abs_y + (h // 2 if is_joker else HAND_CLICK_OFFSET_Y)
                center = (click_x, min(roi.y + roi.h - 4, click_y))
            else:
                raised = False
                center = box.center()
            results.append(DetectedCard(rank=rank, box=box, center=center, confidence=round(score, 4), raised=raised))

        return results


def _has_enough_ink(bgr_patch: NDArray[Any], min_ratio: float = 0.04) -> bool:
    if bgr_patch.size == 0:
        return False
    gray = _ink_gray(bgr_patch)
    dark_ratio = float((gray < 185).mean())
    white_ratio = float((gray > 210).mean())
    # Must sit on a bright white card face with visible dark/pink glyph strokes.
    return dark_ratio >= min_ratio and white_ratio >= 0.35
