"""Arknights: Endfield-styled borderless always-on-top tactical HUD overlay (stdlib Tkinter).

Runs Tkinter cleanly on the main thread via :meth:`AssistOverlay.run_mainloop`, includes
``WDA_EXCLUDEFROMCAPTURE`` so screen capture never sees the HUD, and exposes live clickable
pills for switching AI style (ADP / WP / SL), bid threshold (保守 / 均衡 / 激进), and reset.
"""

from __future__ import annotations

import logging
import queue
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from endfield_doudizhu.capture.window_capture import WindowInfo, enable_dpi_awareness
from endfield_doudizhu.config import BidThreshold, Position
from endfield_doudizhu.engine.bidding import BidDecision
from endfield_doudizhu.engine.card_utils import ALL_CARD_RANKS, CARD_DISPLAY_ZH, format_cards, remaining_cards
from endfield_doudizhu.engine.onnx_engine import PlayDecision

logger = logging.getLogger(__name__)

OverlayStage = Literal["idle", "bidding", "my_turn", "waiting", "settled"]

_ROLE_LABELS_ZH: dict[Position, str] = {
    Position.LANDLORD: "军阀（地主）",
    Position.LANDLORD_UP: "拓荒者（地主上家）",
    Position.LANDLORD_DOWN: "拓荒者（地主下家）",
}

_ROLE_SHORT_ZH: dict[Position, str] = {
    Position.LANDLORD: "军阀",
    Position.LANDLORD_UP: "拓荒者·上",
    Position.LANDLORD_DOWN: "拓荒者·下",
}

_BID_SHORT_ZH: dict[str, str] = {
    BidThreshold.CONSERVATIVE.value: "保守",
    BidThreshold.BALANCED.value: "均衡",
    BidThreshold.AGGRESSIVE.value: "激进",
}

_GRID_RANKS: tuple[int, ...] = tuple(reversed(ALL_CARD_RANKS))
_GRID_LABELS: dict[int, str] = {
    30: "大",
    20: "小",
    17: "2",
    14: "A",
    13: "K",
    12: "Q",
    11: "J",
    10: "10",
    9: "9",
    8: "8",
    7: "7",
    6: "6",
    5: "5",
    4: "4",
    3: "3",
}

# Endfield industrial dark palette
_C_SHELL = "#121418"
_C_BORDER = "#2c3342"
_C_HEADER = "#171a21"
_C_CARD = "#181c24"
_C_CELL_IDLE = "#14171f"
_C_CELL_ACTIVE = "#202633"
_C_CELL_BOMB = "#331c27"
_C_HERO_BG = "#232217"
_C_HERO_BID_BG = "#14271d"
_C_HERO_IDLE_BG = "#1b1f29"
_C_ACCENT_YELLOW = "#f2e205"
_C_GOLD_TEXT = "#ffe45e"
_C_CYAN = "#67c8ff"
_C_EMERALD = "#52d17c"
_C_CORAL = "#ff6b6b"
_C_MAGENTA = "#ff5c93"
_C_TEXT = "#f3f6fb"
_C_TEXT_DIM = "#8b95a8"
_C_TEXT_ZERO = "#3e4656"


@dataclass(frozen=True, slots=True)
class OverlayState:
    """Structured snapshot rendered by the tactical HUD overlay."""

    stage: OverlayStage = "idle"
    position: Position | None = None
    model_profile: str = "adp"
    bid_threshold: str = "balanced"
    bomb_num: int = 0
    latency_ms: float | None = None
    my_hand: tuple[int, ...] = ()
    remaining_counts: dict[int, int] | None = None
    num_cards_left: dict[str, int] = field(default_factory=dict)
    rival_move: tuple[int, ...] = ()
    candidates: tuple[tuple[tuple[int, ...], float], ...] = ()
    filtered_out_count: int = 0
    bid_should_bid: bool | None = None
    bid_reason: str = ""
    bid_rebid_hint: str = ""
    is_rebid: bool = False
    status_text: str = ""
    window_label: str = ""
    window_pinned: bool = False


def compute_remaining_counts(
    my_hand: Sequence[int],
    played_cards: Mapping[str, Sequence[int]],
) -> dict[int, int] | None:
    """Return ``{rank: remaining_unknown_count}`` for all 15 ranks, or ``None`` on deck overflow."""
    seen: list[int] = list(my_hand)
    for cards in played_cards.values():
        seen.extend(cards)
    try:
        unknown = remaining_cards(seen)
    except ValueError:
        return None
    counts = Counter(unknown)
    return {rank: int(counts.get(rank, 0)) for rank in ALL_CARD_RANKS}


def format_remaining_tracker(my_hand: Sequence[int], played_cards: Mapping[str, Sequence[int]]) -> str:
    """Format remaining unknown cards (54 - my_hand - all played) in descending rank order."""
    counts = compute_remaining_counts(my_hand, played_cards)
    if counts is None:
        return "记牌异常（超出54张）"
    parts = [f"{CARD_DISPLAY_ZH[r]}×{counts[r]}" for r in _GRID_RANKS if counts.get(r, 0) > 0]
    return " ".join(parts) if parts else "无剩余未知牌"


def format_bid_recommendation(
    decision: BidDecision,
    hand_ranks: Sequence[int],
    *,
    rebid_decision: BidDecision | None = None,
) -> str:
    """Format a concise bidding (夺权 / 二次夺权) recommendation."""
    is_rebid = "[二抢]" in decision.reason
    title = "=== [环带斗牌 · 二次夺权建议] ===" if is_rebid else "=== [环带斗牌 · 夺权建议] ==="
    lines = [
        title,
        f"当前手牌({len(hand_ranks)}): {format_cards(hand_ranks, zh=True)}",
        f"推荐决策: {decision.reason}",
    ]
    if rebid_decision is not None and not is_rebid:
        verdict = "建议再抢" if rebid_decision.should_bid else "建议放弃二抢"
        lines.append(f"二抢预判: {verdict}（阈值 {rebid_decision.threshold:.2f}）")
    return "\n".join(lines)


def format_play_recommendation(
    decision: PlayDecision,
    *,
    my_hand: Sequence[int],
    played_cards: Mapping[str, Sequence[int]],
    rival_move: Sequence[int],
    bomb_num: int,
    num_cards_left: Mapping[str, int],
    model_profile: str | None = None,
) -> str:
    """Format card tracker, rival state, and DouZero top-K recommendations."""
    role = _ROLE_LABELS_ZH.get(decision.position, decision.position.value)
    style_part = f"风格={model_profile.upper()} | " if model_profile else ""
    lines = [
        f"=== [环带斗牌 · 出牌建议] 身份={role} | {style_part}炸弹数={bomb_num} | 推理={decision.latency_ms:.1f}ms ===",
        f"余牌数: 地主={num_cards_left.get('landlord', '?')} "
        f"上家={num_cards_left.get('landlord_up', '?')} "
        f"下家={num_cards_left.get('landlord_down', '?')}",
        f"记牌器(未出): {format_remaining_tracker(my_hand, played_cards)}",
        f"己方手牌({len(my_hand)}): {format_cards(my_hand, zh=True)}",
        f"上家压牌: {format_cards(rival_move, zh=True) if rival_move else '自由领出'}",
    ]
    if decision.filtered_out_count:
        lines.append(f"规则过滤: 已剔除 {decision.filtered_out_count} 个违规候选")
    for idx, cand in enumerate(decision.candidates, start=1):
        lines.append(f"  #{idx} {format_cards(cand.cards, zh=True):20s}  score={cand.value:+.3f}")
    return "\n".join(lines)


def _rank_header_color(rank: int) -> str:
    if rank == 30:
        return _C_MAGENTA
    if rank == 20:
        return "#7ee8fa"
    if rank in (17, 14):
        return "#ffd43b"
    return "#d7deea"


def _score_color(value: float) -> str:
    if value > 0.05:
        return _C_EMERALD
    if value < -0.05:
        return _C_CORAL
    return "#c9d1d9"


class AssistOverlay:
    """Borderless Endfield-styled always-on-top HUD overlay running on the main thread."""

    _OPACITY_STEPS = (0.94, 0.80, 0.65)

    def __init__(
        self,
        *,
        initial_state: OverlayState | None = None,
        on_cycle_profile: Callable[[], None] | None = None,
        on_cycle_bid_threshold: Callable[[], None] | None = None,
        on_reset: Callable[[], None] | None = None,
        on_close: Callable[[], None] | None = None,
        on_list_windows: Callable[[], list[WindowInfo]] | None = None,
        on_select_window: Callable[[int | None, str], None] | None = None,
        get_selected_hwnd: Callable[[], int | None] | None = None,
    ) -> None:
        self._queue: queue.Queue[OverlayState] = queue.Queue(maxsize=16)
        self._initial_state = initial_state or OverlayState(stage="idle", status_text="等待检测到《终末地》窗口...")
        self._on_cycle_profile = on_cycle_profile
        self._on_cycle_bid_threshold = on_cycle_bid_threshold
        self._on_reset = on_reset
        self._on_close = on_close
        self._on_list_windows = on_list_windows
        self._on_select_window = on_select_window
        self._get_selected_hwnd = get_selected_hwnd
        self._alive = True

    def update(self, state: OverlayState) -> None:
        """Push a structured :class:`OverlayState` update without blocking the worker thread."""
        if not self._alive:
            return
        try:
            while self._queue.full():
                self._queue.get_nowait()
            self._queue.put_nowait(state)
        except Exception:
            pass

    def run_mainloop(self) -> None:
        """Create the Tkinter window and enter the blocking UI event loop on the main thread."""
        import tkinter as tk

        enable_dpi_awareness()

        root = tk.Tk()
        root.title("环带斗牌 · 独立记牌器")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        opacity_idx = [0]
        root.attributes("-alpha", self._OPACITY_STEPS[0])
        root.geometry("540x326+72+56")
        root.configure(bg=_C_BORDER)

        if sys.platform == "win32":
            try:
                import ctypes

                root.update_idletasks()
                hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
                # WDA_EXCLUDEFROMCAPTURE keeps HUD visible to user while invisible to screen capture.
                ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, 0x00000011)
            except Exception as exc:
                logger.debug("SetWindowDisplayAffinity unavailable: %s", exc)

        shell = tk.Frame(root, bg=_C_SHELL)
        shell.pack(fill="both", expand=True, padx=1, pady=1)

        tk.Frame(shell, bg=_C_ACCENT_YELLOW, height=2).pack(fill="x")

        # --- Draggable Header Bar ---
        header = tk.Frame(shell, bg=_C_HEADER, height=34)
        header.pack(fill="x")
        header.pack_propagate(False)

        drag_offset = [0, 0]

        def _on_drag_start(event: tk.Event[tk.Misc]) -> None:
            drag_offset[0] = event.x_root - root.winfo_x()
            drag_offset[1] = event.y_root - root.winfo_y()

        def _on_drag_move(event: tk.Event[tk.Misc]) -> None:
            root.geometry(f"+{event.x_root - drag_offset[0]}+{event.y_root - drag_offset[1]}")

        def _bind_drag(widget: tk.Widget) -> None:
            widget.bind("<ButtonPress-1>", _on_drag_start)
            widget.bind("<B1-Motion>", _on_drag_move)

        _bind_drag(header)

        left_hdr = tk.Frame(header, bg=_C_HEADER)
        left_hdr.pack(side="left", padx=(10, 4), fill="y")
        _bind_drag(left_hdr)

        title_lbl = tk.Label(
            left_hdr,
            text="◆ 环带斗牌",
            bg=_C_HEADER,
            fg=_C_TEXT,
            font=("Microsoft YaHei UI", 10, "bold"),
        )
        title_lbl.pack(side="left")
        _bind_drag(title_lbl)

        stage_pill = tk.Label(
            left_hdr,
            text="待机",
            bg="#222733",
            fg=_C_TEXT_DIM,
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        stage_pill.pack(side="left", padx=(8, 0))
        _bind_drag(stage_pill)

        role_pill = tk.Label(
            left_hdr,
            text="",
            bg="#1a2720",
            fg=_C_EMERALD,
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=1,
        )
        _bind_drag(role_pill)

        # Clickable AI profile pill (ADP / WP / SL)
        style_pill = tk.Label(
            left_hdr,
            text="ADP",
            bg="#152433",
            fg=_C_CYAN,
            font=("Consolas", 8, "bold"),
            padx=6,
            pady=1,
            cursor="hand2",
        )
        style_pill.pack(side="left", padx=(6, 0))
        if self._on_cycle_profile is not None:
            cb_profile = self._on_cycle_profile
            style_pill.bind("<Button-1>", lambda _e: cb_profile())
            style_pill.bind("<Enter>", lambda _e: style_pill.configure(bg="#1f3a52"))
            style_pill.bind("<Leave>", lambda _e: style_pill.configure(bg="#152433"))

        # Clickable bid threshold pill (保守 / 均衡 / 激进)
        bid_pill = tk.Label(
            left_hdr,
            text="均衡",
            bg="#242033",
            fg="#d0bfff",
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=6,
            pady=1,
            cursor="hand2",
        )
        bid_pill.pack(side="left", padx=(5, 0))
        if self._on_cycle_bid_threshold is not None:
            cb_bid = self._on_cycle_bid_threshold
            bid_pill.bind("<Button-1>", lambda _e: cb_bid())
            bid_pill.bind("<Enter>", lambda _e: bid_pill.configure(bg="#362e4f"))
            bid_pill.bind("<Leave>", lambda _e: bid_pill.configure(bg="#242033"))

        bomb_pill = tk.Label(
            left_hdr,
            text="",
            bg=_C_CELL_BOMB,
            fg=_C_MAGENTA,
            font=("Microsoft YaHei UI", 8, "bold"),
            padx=5,
            pady=1,
        )
        _bind_drag(bomb_pill)

        # Right mini controls
        ctrl_bar = tk.Frame(header, bg=_C_HEADER)
        ctrl_bar.pack(side="right", padx=(0, 6), fill="y")

        collapsed = [False]

        def _make_ctrl_btn(text: str, command: Callable[[], None], fg: str = _C_TEXT_DIM) -> tk.Label:
            btn = tk.Label(
                ctrl_bar,
                text=text,
                bg=_C_HEADER,
                fg=fg,
                font=("Microsoft YaHei UI", 9),
                padx=6,
                cursor="hand2",
            )
            btn.pack(side="left", fill="y")
            btn.bind("<Enter>", lambda _e: btn.configure(bg="#252a36", fg=_C_TEXT))
            btn.bind("<Leave>", lambda _e: btn.configure(bg=_C_HEADER, fg=fg))
            btn.bind("<Button-1>", lambda _e: command())
            return btn

        def _cycle_opacity() -> None:
            opacity_idx[0] = (opacity_idx[0] + 1) % len(self._OPACITY_STEPS)
            root.attributes("-alpha", self._OPACITY_STEPS[opacity_idx[0]])

        def _do_reset() -> None:
            if self._on_reset is not None:
                self._on_reset()

        def _close_overlay() -> None:
            self._alive = False
            if self._on_close is not None:
                self._on_close()
            root.destroy()

        alt_frame: tk.Frame

        def _toggle_collapse() -> None:
            collapsed[0] = not collapsed[0]
            if collapsed[0]:
                alt_frame.pack_forget()
                collapse_btn.configure(text="展")
                root.geometry(f"540x234+{root.winfo_x()}+{root.winfo_y()}")
            else:
                alt_frame.pack(fill="x", padx=10, pady=(4, 8))
                collapse_btn.configure(text="收")
                root.geometry(f"540x326+{root.winfo_x()}+{root.winfo_y()}")

        win_btn: tk.Label | None = None
        if self._on_list_windows is not None and self._on_select_window is not None:
            cb_list = self._on_list_windows
            cb_select = self._on_select_window
            cb_cur = self._get_selected_hwnd

            def _open_window_menu() -> None:
                if win_btn is None:
                    return
                menu = tk.Menu(
                    root,
                    tearoff=0,
                    bg=_C_CARD,
                    fg=_C_TEXT,
                    activebackground="#2a3548",
                    activeforeground=_C_ACCENT_YELLOW,
                    font=("Microsoft YaHei UI", 9),
                    bd=1,
                    relief="solid",
                )
                cur_hwnd = cb_cur() if cb_cur is not None else None
                menu.add_command(
                    label=("✓ " if cur_hwnd is None else "   ") + "自动检测 (Endfield / 终末地)",
                    command=lambda: cb_select(None, ""),
                )
                menu.add_separator()
                try:
                    windows = cb_list()
                except Exception:
                    logger.exception("Failed to enumerate windows for selector menu")
                    windows = []
                if not windows:
                    menu.add_command(label="(未发现可用窗口)", state="disabled")
                else:
                    for w in windows:
                        short_title = w.title if len(w.title) <= 36 else f"{w.title[:35]}…"
                        prefix = "✓ " if cur_hwnd == w.hwnd else "   "
                        menu.add_command(
                            label=f"{prefix}{short_title} ({w.width}×{w.height})",
                            command=lambda hwnd=w.hwnd, title=w.title: cb_select(hwnd, title),
                        )
                try:
                    menu.tk_popup(win_btn.winfo_rootx(), win_btn.winfo_rooty() + win_btn.winfo_height())
                finally:
                    menu.grab_release()

            win_btn = _make_ctrl_btn("窗▾", _open_window_menu, fg=_C_TEXT_DIM)

        _make_ctrl_btn("重", _do_reset)
        _make_ctrl_btn("透", _cycle_opacity)
        collapse_btn = _make_ctrl_btn("收", _toggle_collapse)
        _make_ctrl_btn("×", _close_overlay, fg="#a0a9ba")

        tk.Frame(shell, bg=_C_BORDER, height=1).pack(fill="x")

        # --- 15-Column Visual Card Tracker Grid ---
        tracker_card = tk.Frame(shell, bg=_C_CARD, highlightbackground="#252c3a", highlightthickness=1)
        tracker_card.pack(fill="x", padx=10, pady=(8, 6))

        grid_frame = tk.Frame(tracker_card, bg=_C_CARD)
        grid_frame.pack(fill="x", padx=6, pady=(6, 4))

        count_labels: dict[int, tk.Label] = {}
        for col_idx, rank in enumerate(_GRID_RANKS):
            grid_frame.columnconfigure(col_idx, weight=1, uniform="rank_col")
            tk.Label(
                grid_frame,
                text=_GRID_LABELS[rank],
                bg=_C_CARD,
                fg=_rank_header_color(rank),
                font=("Consolas", 9, "bold"),
                pady=1,
            ).grid(row=0, column=col_idx, sticky="ew")

            cnt_lbl = tk.Label(
                grid_frame,
                text="—",
                bg=_C_CELL_IDLE,
                fg=_C_TEXT_ZERO,
                font=("Consolas", 10, "bold"),
                pady=3,
            )
            cnt_lbl.grid(row=1, column=col_idx, sticky="ew", padx=1, pady=(1, 0))
            count_labels[rank] = cnt_lbl

        meta_row = tk.Frame(tracker_card, bg=_C_CARD)
        meta_row.pack(fill="x", padx=8, pady=(2, 6))

        seat_pills: dict[str, tk.Label] = {}
        for key, label_txt in (("landlord", "地主"), ("landlord_up", "上家"), ("landlord_down", "下家")):
            pill = tk.Label(
                meta_row,
                text=f"{label_txt} —",
                bg="#212633",
                fg=_C_TEXT_DIM,
                font=("Microsoft YaHei UI", 8, "bold"),
                padx=6,
                pady=1,
            )
            pill.pack(side="left", padx=(0, 5))
            seat_pills[key] = pill

        hand_lbl = tk.Label(
            meta_row,
            text="",
            bg=_C_CARD,
            fg="#b6c0d2",
            font=("Consolas", 8),
            anchor="e",
        )
        hand_lbl.pack(side="right", fill="x", expand=True)

        # --- Hero Recommendation Card ---
        rec_card = tk.Frame(shell, bg=_C_CARD, highlightbackground="#252c3a", highlightthickness=1)
        rec_card.pack(fill="both", expand=True, padx=10, pady=(0, 8))

        rec_hdr = tk.Frame(rec_card, bg=_C_CARD)
        rec_hdr.pack(fill="x", padx=10, pady=(6, 4))

        rival_lbl = tk.Label(
            rec_hdr,
            text="等待牌局",
            bg=_C_CARD,
            fg=_C_TEXT_DIM,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        rival_lbl.pack(side="left")

        latency_lbl = tk.Label(
            rec_hdr,
            text="",
            bg=_C_CARD,
            fg=_C_TEXT_DIM,
            font=("Consolas", 8),
        )
        latency_lbl.pack(side="right")

        hero_outer = tk.Frame(rec_card, bg=_C_HERO_IDLE_BG)
        hero_outer.pack(fill="x", padx=8, pady=(0, 4))

        hero_bar = tk.Frame(hero_outer, bg=_C_BORDER, width=3)
        hero_bar.pack(side="left", fill="y")

        hero_inner = tk.Frame(hero_outer, bg=_C_HERO_IDLE_BG)
        hero_inner.pack(side="left", fill="both", expand=True, padx=10, pady=8)

        hero_move_lbl = tk.Label(
            hero_inner,
            text="等待识别牌局...",
            bg=_C_HERO_IDLE_BG,
            fg=_C_TEXT,
            font=("Microsoft YaHei UI", 12, "bold"),
            anchor="w",
        )
        hero_move_lbl.pack(side="left", fill="x", expand=True)

        hero_score_lbl = tk.Label(
            hero_inner,
            text="",
            bg=_C_HERO_IDLE_BG,
            fg=_C_TEXT_DIM,
            font=("Consolas", 10, "bold"),
            padx=6,
            pady=2,
        )
        hero_score_lbl.pack(side="right")

        alt_frame = tk.Frame(rec_card, bg=_C_CARD)
        alt_frame.pack(fill="x", padx=10, pady=(2, 8))

        alt_rows: list[tuple[tk.Frame, tk.Label, tk.Label, tk.Label]] = []
        for idx in (2, 3, 4):
            row_f = tk.Frame(alt_frame, bg=_C_CARD)
            row_f.pack(fill="x", pady=1)
            idx_l = tk.Label(
                row_f,
                text=f"#{idx}",
                bg=_C_CARD,
                fg=_C_TEXT_DIM,
                font=("Consolas", 9),
                width=3,
                anchor="w",
            )
            idx_l.pack(side="left")
            mv_l = tk.Label(
                row_f,
                text="",
                bg=_C_CARD,
                fg="#cfd7e6",
                font=("Microsoft YaHei UI", 9),
                anchor="w",
            )
            mv_l.pack(side="left", fill="x", expand=True)
            sc_l = tk.Label(
                row_f,
                text="",
                bg=_C_CARD,
                fg=_C_TEXT_DIM,
                font=("Consolas", 9),
                anchor="e",
            )
            sc_l.pack(side="right")
            alt_rows.append((row_f, idx_l, mv_l, sc_l))

        bid_detail_lbl = tk.Label(
            alt_frame,
            text="",
            bg=_C_CARD,
            fg="#b8c2d4",
            font=("Microsoft YaHei UI", 9),
            justify="left",
            anchor="w",
            wraplength=490,
        )

        def _set_hero_style(bg: str, bar: str, move_fg: str, font_size: int = 13) -> None:
            hero_outer.configure(bg=bg)
            hero_inner.configure(bg=bg)
            hero_bar.configure(bg=bar)
            hero_move_lbl.configure(bg=bg, fg=move_fg, font=("Microsoft YaHei UI", font_size, "bold"))
            hero_score_lbl.configure(bg=bg)

        def _render(state: OverlayState) -> None:
            stage_map = {
                "my_turn": ("你的回合", "#2e2a10", _C_ACCENT_YELLOW),
                "bidding": ("夺权阶段", "#132b1d", _C_EMERALD),
                "waiting": ("记牌中", "#1f2633", "#a9b7cc"),
                "settled": ("本局结束", "#24222c", "#b8a9d6"),
                "idle": ("待机", "#1f2430", _C_TEXT_DIM),
            }
            s_text, s_bg, s_fg = stage_map.get(state.stage, ("待机", "#1f2430", _C_TEXT_DIM))
            if state.stage == "bidding" and state.is_rebid:
                s_text = "二次夺权"
            stage_pill.configure(text=s_text, bg=s_bg, fg=s_fg)

            if state.position is not None:
                r_bg = "#132b1d" if state.position == Position.LANDLORD else "#2c2414"
                r_fg = _C_EMERALD if state.position == Position.LANDLORD else "#ffd43b"
                role_pill.configure(text=_ROLE_SHORT_ZH[state.position], bg=r_bg, fg=r_fg)
                if not role_pill.winfo_manager():
                    role_pill.pack(side="left", padx=(6, 0), before=style_pill)
            elif role_pill.winfo_manager():
                role_pill.pack_forget()

            style_pill.configure(text=state.model_profile.upper())
            bid_pill.configure(text=_BID_SHORT_ZH.get(state.bid_threshold, state.bid_threshold))
            if win_btn is not None:
                if state.window_pinned:
                    win_btn.configure(text="锁▾", fg=_C_CYAN)
                else:
                    win_btn.configure(text="窗▾", fg=_C_TEXT_DIM)

            if state.bomb_num > 0:
                bomb_pill.configure(text=f"炸×{state.bomb_num}")
                if not bomb_pill.winfo_manager():
                    bomb_pill.pack(side="left", padx=(5, 0))
            elif bomb_pill.winfo_manager():
                bomb_pill.pack_forget()

            counts = state.remaining_counts
            for rank, lbl in count_labels.items():
                if counts is None:
                    lbl.configure(text="—", bg=_C_CELL_IDLE, fg=_C_TEXT_ZERO)
                    continue
                cnt = counts.get(rank, 0)
                if cnt <= 0:
                    lbl.configure(text="0", bg=_C_CELL_IDLE, fg=_C_TEXT_ZERO)
                elif cnt >= 4:
                    lbl.configure(text=str(cnt), bg=_C_CELL_BOMB, fg=_C_MAGENTA)
                else:
                    lbl.configure(text=str(cnt), bg=_C_CELL_ACTIVE, fg=_C_TEXT)

            for key, base_label in (("landlord", "地主"), ("landlord_up", "上家"), ("landlord_down", "下家")):
                val = state.num_cards_left.get(key)
                pill = seat_pills[key]
                if val is None:
                    pill.configure(text=f"{base_label} —", bg="#212633", fg=_C_TEXT_DIM)
                elif val == 0:
                    pill.configure(text=f"{base_label} 0", bg="#212633", fg=_C_TEXT_DIM)
                elif val <= 2:
                    tag = "报单" if val == 1 else "报双"
                    pill.configure(text=f"{base_label} {val}·{tag}", bg="#381d22", fg=_C_CORAL)
                else:
                    pill.configure(text=f"{base_label} {val}", bg="#212633", fg="#d7deea")

            if state.my_hand:
                hand_str = format_cards(state.my_hand, zh=False).replace("SJ", "小").replace("BJ", "大")
                if len(hand_str) > 30:
                    hand_str = hand_str[:29] + "…"
                hand_lbl.configure(text=f"手牌({len(state.my_hand)}) {hand_str}")
            else:
                hand_lbl.configure(text=state.window_label)

            bid_detail_lbl.pack_forget()
            for row_f, _, mv_l, sc_l in alt_rows:
                mv_l.configure(text="")
                sc_l.configure(text="")
                if not row_f.winfo_manager():
                    row_f.pack(fill="x", pady=1)

            if state.stage == "my_turn" and state.candidates:
                if state.rival_move:
                    rival_lbl.configure(text=f"压牌：{format_cards(state.rival_move, zh=True)}", fg="#e4eaf5")
                else:
                    rival_lbl.configure(text="自由领出", fg=_C_EMERALD)

                meta_parts: list[str] = []
                if state.latency_ms is not None:
                    meta_parts.append(f"{state.latency_ms:.1f}ms")
                if state.filtered_out_count > 0:
                    meta_parts.append(f"过滤{state.filtered_out_count}")
                latency_lbl.configure(text=" · ".join(meta_parts))

                best_cards, best_score = state.candidates[0]
                best_text = format_cards(best_cards, zh=True) if best_cards else "不出"
                _set_hero_style(_C_HERO_BG, _C_ACCENT_YELLOW, _C_GOLD_TEXT, font_size=14)
                hero_move_lbl.configure(text=f"#1  {best_text}")
                if len(state.candidates) == 1 and abs(best_score) < 1e-6:
                    hero_score_lbl.configure(text="必选", bg="#2a2d36", fg="#cfd7e6")
                else:
                    sc_bg = "#142a1e" if best_score > 0.05 else ("#351e22" if best_score < -0.05 else "#262b36")
                    hero_score_lbl.configure(text=f"{best_score:+.3f}", bg=sc_bg, fg=_score_color(best_score))

                for idx_offset, (_, _, mv_l, sc_l) in enumerate(alt_rows, start=1):
                    if idx_offset < len(state.candidates):
                        c_cards, c_score = state.candidates[idx_offset]
                        mv_l.configure(text=format_cards(c_cards, zh=True) if c_cards else "不出")
                        sc_l.configure(text=f"{c_score:+.3f}", fg=_score_color(c_score))
            elif state.stage == "bidding":
                rival_lbl.configure(
                    text="二次夺权评估（已提高门槛）" if state.is_rebid else "夺权评估",
                    fg=_C_EMERALD,
                )
                latency_lbl.configure(text=state.window_label)
                if state.bid_should_bid:
                    _set_hero_style(_C_HERO_BID_BG, _C_EMERALD, _C_EMERALD, font_size=13)
                    hero_move_lbl.configure(text="建议二次夺权（抢地主）" if state.is_rebid else "建议夺权（叫地主）")
                else:
                    _set_hero_style(_C_HERO_IDLE_BG, _C_TEXT_DIM, "#cfd7e6", font_size=13)
                    hero_move_lbl.configure(text="建议放弃二次夺权" if state.is_rebid else "建议放弃夺权")
                hero_score_lbl.configure(text="", bg=hero_inner.cget("bg"))
                for row_f, _, _, _ in alt_rows:
                    row_f.pack_forget()
                detail_text = (
                    f"{state.bid_reason}\n{state.bid_rebid_hint}" if state.bid_rebid_hint else state.bid_reason
                )
                bid_detail_lbl.configure(text=detail_text)
                bid_detail_lbl.pack(fill="x", pady=(2, 0))
            else:
                rival_lbl.configure(text="实时记牌中" if state.stage == "waiting" else "状态", fg=_C_TEXT_DIM)
                latency_lbl.configure(text=state.window_label)
                _set_hero_style(_C_HERO_IDLE_BG, _C_BORDER, "#b8c2d4", font_size=11)
                hero_move_lbl.configure(text=state.status_text or "等待识别牌局...")
                hero_score_lbl.configure(text="", bg=_C_HERO_IDLE_BG)
                for row_f, _, _, _ in alt_rows:
                    row_f.pack_forget()

        def _poll() -> None:
            latest: OverlayState | None = None
            try:
                while True:
                    latest = self._queue.get_nowait()
            except queue.Empty:
                pass
            if latest is not None:
                _render(latest)
            if self._alive:
                root.after(100, _poll)

        root.protocol("WM_DELETE_WINDOW", _close_overlay)
        _render(self._initial_state)
        root.after(100, _poll)
        root.mainloop()
