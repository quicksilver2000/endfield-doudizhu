"""Unit tests for read-only game window selection logic."""

from __future__ import annotations

from endfield_doudizhu.capture import WindowInfo, select_best_window


def test_select_best_window_prefers_exact_endfield_and_excludes_self() -> None:
    windows = [
        WindowInfo(hwnd=1, title="环带斗牌 · 独立记牌器", width=540, height=326),
        WindowInfo(hwnd=2, title="Endfield - Notes.txt - Notepad", width=1200, height=800),
        WindowInfo(hwnd=3, title="Endfield", width=1600, height=900),
        WindowInfo(hwnd=4, title="Endfield", width=100, height=80),  # too small
    ]
    picked = select_best_window(windows)
    assert picked is not None and picked.hwnd == 3


def test_select_best_window_returns_none_when_missing() -> None:
    assert select_best_window([WindowInfo(hwnd=1, title="环带斗牌 · 独立记牌器", width=540, height=326)]) is None
