"""Entry point for the standalone read-only Endfield Doudizhu ONNX card tracker."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
from pathlib import Path

from endfield_doudizhu.app import StandaloneAdvisor
from endfield_doudizhu.capture import (
    capture_window_client,
    enable_dpi_awareness,
    find_game_window,
    get_window_info,
    list_candidate_windows,
)
from endfield_doudizhu.config import BidThreshold, ModelProfile, Position
from endfield_doudizhu.engine import build_infoset, estimate_landlord_bid_value, parse_cards
from endfield_doudizhu.paths import buttons_dir, cards_dir, config_dir, models_dir
from endfield_doudizhu.ui import AssistOverlay, OverlayState

logger = logging.getLogger(__name__)


def _setup_logging(log_file: str | None) -> None:
    handlers: list[logging.Handler] = []
    if log_file:
        p = Path(log_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(p, encoding="utf-8"))
    if sys.stderr is not None:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers or [logging.NullHandler()],
    )


def _run_self_test() -> int:
    """Verify bundled templates, configs, and ONNX models load and infer correctly."""
    from endfield_doudizhu.vision import TemplateCardDetector, load_roi_config

    assert cards_dir().is_dir(), f"Missing cards dir: {cards_dir()}"
    assert buttons_dir().is_dir(), f"Missing buttons dir: {buttons_dir()}"
    assert (config_dir() / "roi_config.yaml").is_file(), "Missing roi_config.yaml"
    assert models_dir().is_dir(), f"Missing models dir: {models_dir()}"

    roi = load_roi_config()
    assert roi.calibrated is True, "ROI config not calibrated"
    detector = TemplateCardDetector()
    assert len(detector.loaded_ranks) == 15, f"Expected 15 card templates, got {len(detector.loaded_ranks)}"

    advisor = StandaloneAdvisor(initial_profile=ModelProfile.ADP)
    hand = parse_cards("SJ BJ 2 2 A K Q J 10 9 8 7 6 5 4 3 3")
    infoset = build_infoset(
        Position.LANDLORD,
        hand + parse_cards("4 5 6"),
        num_cards_left_dict={"landlord": 20, "landlord_up": 17, "landlord_down": 17},
        three_landlord_cards=parse_cards("4 5 6"),
        last_move=[],
    )
    for profile in (ModelProfile.ADP, ModelProfile.WP, ModelProfile.SL):
        eng = advisor.get_engine(profile)
        assert eng.all_weights_loaded is True
        dec = eng.predict(infoset)
        mc = estimate_landlord_bid_value(eng, hand, num_samples=4)
        print(
            f"SELF-TEST profile={profile.value} ok=True latency_ms={dec.latency_ms:.2f} "
            f"best={dec.best_move} bid_mc={mc}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="环带斗牌独立记牌器（纯只读 + ONNX）")
    parser.add_argument("--profile", choices=[p.value for p in ModelProfile], default=ModelProfile.ADP.value)
    parser.add_argument(
        "--bid-threshold",
        choices=[b.value for b in BidThreshold],
        default=BidThreshold.BALANCED.value,
    )
    parser.add_argument("--window", default="", help="Optional custom window title keyword")
    parser.add_argument("--interval-ms", type=int, default=300, help="Screen capture polling interval in ms")
    parser.add_argument("--log-file", default="", help="Optional log file path")
    parser.add_argument("--self-test", action="store_true", help="Run headless bundle & ONNX self-test and exit")
    args = parser.parse_args()

    _setup_logging(args.log_file or None)

    if args.self_test:
        return _run_self_test()

    enable_dpi_awareness()
    interval_sec = max(0.1, args.interval_ms / 1000.0)
    keywords = (args.window,) if args.window else ("Endfield", "明日方舟：终末地", "终末地")

    advisor = StandaloneAdvisor(
        initial_profile=ModelProfile(args.profile),
        initial_bid_threshold=BidThreshold(args.bid_threshold),
    )
    stop_event = threading.Event()
    overlay_ref: list[AssistOverlay] = []
    pin_lock = threading.Lock()
    pinned_window: dict[str, int | str | None] = {"hwnd": None, "title": ""}

    def _get_pinned() -> tuple[int | None, str]:
        with pin_lock:
            raw_hwnd = pinned_window["hwnd"]
            raw_title = pinned_window["title"]
            return (int(raw_hwnd) if isinstance(raw_hwnd, int) else None, str(raw_title or ""))

    def _push(state: OverlayState | None) -> None:
        if state is not None and overlay_ref:
            overlay_ref[0].update(state)

    def _on_select_window(hwnd: int | None, title: str) -> None:
        with pin_lock:
            pinned_window["hwnd"] = hwnd
            pinned_window["title"] = title
        advisor.manual_reset()
        is_pinned = hwnd is not None
        short = title[:28] if title else ""
        msg = f"已锁定窗口：{short}，等待识别牌局..." if is_pinned else "已切回自动检测《终末地》窗口..."
        _push(
            OverlayState(
                stage="idle",
                model_profile=advisor.active_profile.value,
                bid_threshold=advisor.bid_threshold.value,
                status_text=msg,
                window_pinned=is_pinned,
            )
        )

    def _on_manual_reset() -> None:
        state = advisor.manual_reset()
        pinned_hwnd, _ = _get_pinned()
        _push(
            OverlayState(
                stage=state.stage,
                model_profile=state.model_profile,
                bid_threshold=state.bid_threshold,
                status_text=state.status_text,
                window_pinned=pinned_hwnd is not None,
            )
        )

    overlay = AssistOverlay(
        initial_state=advisor.last_state,
        on_cycle_profile=lambda: _push(advisor.cycle_profile()),
        on_cycle_bid_threshold=lambda: _push(advisor.cycle_bid_threshold()),
        on_reset=_on_manual_reset,
        on_close=stop_event.set,
        on_list_windows=lambda: list_candidate_windows(title_keywords=keywords),
        on_select_window=_on_select_window,
        get_selected_hwnd=lambda: _get_pinned()[0],
    )
    overlay_ref.append(overlay)

    def _worker() -> None:
        # Warm default ONNX model in background so HUD opens instantaneously.
        try:
            advisor.get_engine(advisor.active_profile)
        except Exception:
            logger.exception("Failed to initialize ONNX engine")
            overlay.update(
                OverlayState(
                    stage="idle",
                    model_profile=advisor.active_profile.value,
                    bid_threshold=advisor.bid_threshold.value,
                    status_text="ONNX 模型加载失败，请查看日志",
                )
            )
            return

        last_waiting_label: str | None = None
        while not stop_event.is_set():
            t0 = time.monotonic()
            try:
                pinned_hwnd, _ = _get_pinned()
                is_pinned = pinned_hwnd is not None
                if pinned_hwnd is not None:
                    win = get_window_info(pinned_hwnd)
                    missing_msg = "已锁定窗口已关闭或最小化，点击「锁▾」重选"
                else:
                    win = find_game_window(title_keywords=keywords)
                    missing_msg = "等待检测到《终末地》窗口..."

                if win is None:
                    if last_waiting_label != missing_msg:
                        last_waiting_label = missing_msg
                        overlay.update(
                            OverlayState(
                                stage="idle",
                                model_profile=advisor.active_profile.value,
                                bid_threshold=advisor.bid_threshold.value,
                                status_text=missing_msg,
                                window_pinned=is_pinned,
                            )
                        )
                else:
                    last_waiting_label = None
                    frame = capture_window_client(win.hwnd)
                    if frame is not None:
                        label = f"锁定 {win.width}×{win.height}" if is_pinned else f"{win.width}×{win.height}"
                        new_state = advisor.process_frame(frame, window_label=label, window_pinned=is_pinned)
                        if new_state is not None:
                            overlay.update(new_state)
            except Exception:
                logger.exception("Error in capture/analysis loop")

            elapsed = time.monotonic() - t0
            stop_event.wait(max(0.02, interval_sec - elapsed))

    worker = threading.Thread(target=_worker, name="endfield-doudizhu-worker", daemon=True)
    worker.start()

    try:
        overlay.run_mainloop()
    finally:
        stop_event.set()
        worker.join(timeout=2.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
