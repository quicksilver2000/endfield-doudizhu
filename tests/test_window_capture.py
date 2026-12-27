"""Unit tests for read-only game window selection logic."""

from __future__ import annotations

from endfield_doudizhu.capture import WindowInfo, filter_and_sort_windows, select_best_window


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


def test_filter_and_sort_windows_orders_game_first_then_area() -> None:
    windows = [
        WindowInfo(hwnd=1, title="环带斗牌 · 独立记牌器", width=540, height=326),
        WindowInfo(hwnd=2, title="Tiny", width=200, height=150),
        WindowInfo(hwnd=3, title="Browser - Cloud", width=1280, height=720),
        WindowInfo(hwnd=4, title="Other Big Window", width=1920, height=1080),
        WindowInfo(hwnd=5, title="Endfield - Sub", width=800, height=600),
        WindowInfo(hwnd=6, title="Endfield", width=1600, height=900),
    ]
    ordered = filter_and_sort_windows(windows)
    assert [w.hwnd for w in ordered] == [6, 5, 4, 3]
