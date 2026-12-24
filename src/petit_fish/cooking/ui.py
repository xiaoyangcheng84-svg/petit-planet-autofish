"""自动做菜侧栏（直做模式）。玩家自行打开想做的菜后直接启动，无需图寻菜谱。"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from petit_fish.gui.island import FIELD, FG, INK, MINT, MUTED, PANEL, SUN
from .task import CookConfig


class CookPanel:
    def __init__(self, parent, app, px, font):
        self.parent, self.app, self.px, self.font = parent, app, px, font
        self.count = tk.StringVar(parent, "0")
        self.quantity = tk.StringVar(parent, "MAX")
        self.skip = tk.BooleanVar(parent, True)

        def row():
            box = tk.Frame(parent, bg=PANEL)
            box.pack(fill="x", pady=px(6))
            return box

        def label(box, text, color=FG, size=13, bold=False, **kw):
            return tk.Label(box, text=text, bg=PANEL, fg=color, bd=0, font=font(size, bold), **kw)

        label(parent, "自动做菜（直做模式）", INK, 17, True).pack(anchor="w", pady=(px(8), px(4)))
        label(
            parent,
            "先在游戏中打开并点选想做的菜，停在右下角出现「开始烹饪」的页面，直接点击「开始做菜」即可。",
            MUTED,
            13,
            justify="left",
            wraplength=px(270),
        ).pack(anchor="w", pady=(0, px(6)))

        controls = row()
        label(controls, "轮数").pack(side="left")
        tk.Entry(
            controls, textvariable=self.count, bg=FIELD, fg=INK, bd=0, font=font(14),
            width=5, justify="center",
        ).pack(side="left", padx=px(5), ipady=px(5))
        label(controls, "0 不限", MUTED, 12).pack(side="left")
        ttk.Combobox(
            controls, values=("MAX", "1", "2", "3", "4", "5"), style="Sea.TCombobox",
            width=5, state="readonly", textvariable=self.quantity, font=font(13),
        ).pack(side="right")
        label(controls, "每轮份数").pack(side="right", padx=px(6))

        choices = row()
        tk.Checkbutton(
            choices, text="自动跳过过场 (Esc)", variable=self.skip, font=font(13), bg=PANEL, fg=FG,
            activebackground=PANEL, activeforeground=INK, selectcolor=SUN,
            highlightthickness=0, bd=0, cursor="hand2",
        ).pack(side="left")

        label(
            parent,
            "已移除图寻找菜与滚轮翻页，不限菜品、直接连做当前选中的菜。",
            MINT, 13, True, justify="left", wraplength=px(270),
        ).pack(anchor="w", pady=(px(6), px(4)))
        label(
            parent,
            "• 普通料理、完美烹饪、奇迹盛宴自动画面直判＋约 0.18s 连点推进（常规流程不等待 OCR）。\n"
            "• 「开始烹饪」灰显（食材不足）或未确认上一轮结算时自动停机。\n"
            "• 静止 10 秒保存 logs/cook_debug 诊断图，45 秒超时停机。\n"
            "• F9 暂停/继续，F10 停止。请保持游戏在前台。",
            MUTED, 12, justify="left", wraplength=px(270),
        ).pack(anchor="w", pady=px(4))

    def config(self) -> CookConfig:
        count = self.count.get().strip()
        if not count.isdecimal() or len(count) > 6:
            raise ValueError("轮数请填写 0 至 999999 的整数，0 表示不限。")
        return CookConfig(int(count), self.quantity.get(), self.skip.get())
