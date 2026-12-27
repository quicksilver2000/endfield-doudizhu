"""Read-only Windows window discovery and client-area screen capture."""

from endfield_doudizhu.capture.window_capture import (
    WindowInfo,
    capture_window_client,
    enable_dpi_awareness,
    find_game_window,
    select_best_window,
)

__all__ = [
    "WindowInfo",
    "capture_window_client",
    "enable_dpi_awareness",
    "find_game_window",
    "select_best_window",
]
