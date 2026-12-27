"""Read-only Windows window discovery and client-area screen capture."""

from endfield_doudizhu.capture.window_capture import (
    WindowInfo,
    capture_window_client,
    enable_dpi_awareness,
    filter_and_sort_windows,
    find_game_window,
    get_window_info,
    list_candidate_windows,
    select_best_window,
)

__all__ = [
    "WindowInfo",
    "capture_window_client",
    "enable_dpi_awareness",
    "filter_and_sort_windows",
    "find_game_window",
    "get_window_info",
    "list_candidate_windows",
    "select_best_window",
]
