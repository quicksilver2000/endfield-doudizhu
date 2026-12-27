"""Pure read-only Windows client-area capture (no clicks, no injection, no memory access)."""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

DEFAULT_TITLE_KEYWORDS: tuple[str, ...] = ("Endfield", "明日方舟：终末地", "终末地")
SELF_WINDOW_EXCLUDE_KEYWORDS: tuple[str, ...] = ("环带斗牌",)

_PW_CLIENTONLY = 0x00000001
_PW_RENDERFULLCONTENT = 0x00000002
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0


@dataclass(frozen=True, slots=True)
class WindowInfo:
    """Metadata for a discovered visible top-level window."""

    hwnd: int
    title: str
    width: int
    height: int


def enable_dpi_awareness() -> None:
    """Enable per-monitor DPI awareness on Windows for accurate client capture rects."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except Exception:
        pass
    with contextlib.suppress(Exception):
        ctypes.windll.user32.SetProcessDPIAware()


def _match_keyword_rank(title_low: str, lowered_kw: Sequence[str]) -> int | None:
    for idx, kw in enumerate(lowered_kw):
        if title_low == kw:
            return idx * 2
        if kw in title_low:
            return idx * 2 + 1
    return None


def filter_and_sort_windows(
    windows: Sequence[WindowInfo],
    *,
    title_keywords: Sequence[str] = DEFAULT_TITLE_KEYWORDS,
    exclude_keywords: Sequence[str] = SELF_WINDOW_EXCLUDE_KEYWORDS,
    min_width: int = 320,
    min_height: int = 200,
) -> list[WindowInfo]:
    """Filter usable windows and sort keyword matches first, then largest client area."""
    lowered_kw = [kw.strip().lower() for kw in title_keywords if kw.strip()]
    lowered_ex = [kw.strip().lower() for kw in exclude_keywords if kw.strip()]
    ranked: list[tuple[int, int, int, WindowInfo]] = []

    for win in windows:
        if win.width < min_width or win.height < min_height:
            continue
        title_low = win.title.strip().lower()
        if not title_low:
            continue
        if any(ex in title_low for ex in lowered_ex):
            continue
        kw_rank = _match_keyword_rank(title_low, lowered_kw)
        group = 0 if kw_rank is not None else 1
        sub_rank = kw_rank if kw_rank is not None else 0
        ranked.append((group, sub_rank, -(win.width * win.height), win))

    ranked.sort(key=lambda item: (item[0], item[1], item[2]))
    return [item[3] for item in ranked]


def select_best_window(
    windows: Sequence[WindowInfo],
    *,
    title_keywords: Sequence[str] = DEFAULT_TITLE_KEYWORDS,
    exclude_keywords: Sequence[str] = SELF_WINDOW_EXCLUDE_KEYWORDS,
    min_width: int = 320,
    min_height: int = 200,
) -> WindowInfo | None:
    """Pick the best matching game window from candidate visible windows."""
    lowered_kw = [kw.strip().lower() for kw in title_keywords if kw.strip()]
    lowered_ex = [kw.strip().lower() for kw in exclude_keywords if kw.strip()]
    candidates: list[tuple[int, int, WindowInfo]] = []

    for win in windows:
        if win.width < min_width or win.height < min_height:
            continue
        title_low = win.title.strip().lower()
        if not title_low:
            continue
        if any(ex in title_low for ex in lowered_ex):
            continue
        matched_rank = _match_keyword_rank(title_low, lowered_kw)
        if matched_rank is not None:
            candidates.append((matched_rank, -(win.width * win.height), win))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1]))
    return candidates[0][2]


def _enumerate_visible_windows() -> list[WindowInfo]:
    if sys.platform != "win32":
        return []

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    found: list[WindowInfo] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def _enum_cb(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
        rect = wintypes.RECT()
        if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
            return True
        w = int(rect.right - rect.left)
        h = int(rect.bottom - rect.top)
        if w > 0 and h > 0:
            found.append(WindowInfo(hwnd=int(hwnd), title=title, width=w, height=h))
        return True

    user32.EnumWindows(_enum_cb, 0)
    return found


def list_candidate_windows(
    *,
    title_keywords: Sequence[str] = DEFAULT_TITLE_KEYWORDS,
    exclude_keywords: Sequence[str] = SELF_WINDOW_EXCLUDE_KEYWORDS,
    min_width: int = 320,
    min_height: int = 200,
) -> list[WindowInfo]:
    """Enumerate visible top-level windows sorted with game matches first."""
    return filter_and_sort_windows(
        _enumerate_visible_windows(),
        title_keywords=title_keywords,
        exclude_keywords=exclude_keywords,
        min_width=min_width,
        min_height=min_height,
    )


def get_window_info(hwnd: int, *, min_width: int = 320, min_height: int = 200) -> WindowInfo | None:
    """Return live :class:`WindowInfo` for a pinned ``hwnd`` if still visible and non-minimized."""
    if sys.platform != "win32" or hwnd <= 0:
        return None

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None
    rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(rect)):
        return None
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w < min_width or h < min_height:
        return None
    length = user32.GetWindowTextLengthW(hwnd)
    title = ""
    if length > 0:
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value
    return WindowInfo(hwnd=int(hwnd), title=title, width=w, height=h)


def find_game_window(
    title_keywords: Sequence[str] = DEFAULT_TITLE_KEYWORDS,
    *,
    exclude_keywords: Sequence[str] = SELF_WINDOW_EXCLUDE_KEYWORDS,
) -> WindowInfo | None:
    """Enumerate visible top-level Windows and return the best matching Endfield client window."""
    return select_best_window(
        _enumerate_visible_windows(),
        title_keywords=title_keywords,
        exclude_keywords=exclude_keywords,
    )


def capture_window_client(hwnd: int) -> NDArray[Any] | None:
    """Capture the client area of ``hwnd`` as a BGR ``uint8`` numpy array (read-only).

    Uses ``PrintWindow(PW_CLIENTONLY | PW_RENDERFULLCONTENT)`` first, and falls back to desktop
    ``BitBlt`` over the client screen rectangle if ``PrintWindow`` fails or yields an all-black frame.
    """
    if sys.platform != "win32" or hwnd <= 0:
        return None

    import ctypes
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32

    if not user32.IsWindow(hwnd) or not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
        return None

    client_rect = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(client_rect)):
        return None
    width = int(client_rect.right - client_rect.left)
    height = int(client_rect.bottom - client_rect.top)
    if width <= 0 or height <= 0:
        return None

    class BITMAPINFOHEADER(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD),
            ("biWidth", wintypes.LONG),
            ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD),
            ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD),
            ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG),
            ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD),
            ("biClrImportant", wintypes.DWORD),
        ]

    class BITMAPINFO(ctypes.Structure):
        _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]

    def _dib_to_bgr(mem_dc: int, bitmap: int) -> NDArray[Any] | None:
        bmi = BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = width
        bmi.bmiHeader.biHeight = -height  # top-down DIB
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = _BI_RGB
        buf = ctypes.create_string_buffer(width * height * 4)
        rows = gdi32.GetDIBits(mem_dc, bitmap, 0, height, buf, ctypes.byref(bmi), _DIB_RGB_COLORS)
        if rows != height:
            return None
        bgra = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 4))
        return bgra[:, :, :3].copy()

    def _try_print_window() -> NDArray[Any] | None:
        hwnd_dc = user32.GetDC(hwnd)
        if not hwnd_dc:
            return None
        mem_dc = 0
        bitmap = 0
        old_obj = 0
        try:
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            bitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, width, height)
            if not mem_dc or not bitmap:
                return None
            old_obj = gdi32.SelectObject(mem_dc, bitmap)
            ok = user32.PrintWindow(hwnd, mem_dc, _PW_CLIENTONLY | _PW_RENDERFULLCONTENT)
            if not ok:
                return None
            return _dib_to_bgr(mem_dc, bitmap)
        finally:
            if old_obj and mem_dc:
                gdi32.SelectObject(mem_dc, old_obj)
            if bitmap:
                gdi32.DeleteObject(bitmap)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hwnd_dc)

    def _try_desktop_bitblt() -> NDArray[Any] | None:
        pt = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(hwnd, ctypes.byref(pt)):
            return None
        screen_dc = user32.GetDC(0)
        if not screen_dc:
            return None
        mem_dc = 0
        bitmap = 0
        old_obj = 0
        try:
            mem_dc = gdi32.CreateCompatibleDC(screen_dc)
            bitmap = gdi32.CreateCompatibleBitmap(screen_dc, width, height)
            if not mem_dc or not bitmap:
                return None
            old_obj = gdi32.SelectObject(mem_dc, bitmap)
            ok = gdi32.BitBlt(mem_dc, 0, 0, width, height, screen_dc, pt.x, pt.y, _SRCCOPY)
            if not ok:
                return None
            return _dib_to_bgr(mem_dc, bitmap)
        finally:
            if old_obj and mem_dc:
                gdi32.SelectObject(mem_dc, old_obj)
            if bitmap:
                gdi32.DeleteObject(bitmap)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(0, screen_dc)

    frame = _try_print_window()
    if frame is not None and int(frame.max()) > 0:
        return frame
    return _try_desktop_bitblt()
