"""Batch review and noise dialogs for the annotation workspace."""
from __future__ import annotations

from collections import Counter
import os
import tkinter as tk
from tkinter import ttk

from .auto_jobs import FACILITIES, NAMES, NOTES, PRIMARY, RANGES, batches, read_batch
from .denoise import Filter
from .ui_theme import (ACCENT as _ACCENT, FONT as _FONT, INK as _INK, LINE as _LINE,
                       MUTED as _MUTED, PAGE as _BG, PAPER as _CARD)


_STATES = ("待核对", "已跳过", "已处理", "未检出", "全部")
_NOISE = ("统计去噪", "半径去噪")


def _label(parent, text="", *, size=9, bold=False, color=_INK, **kw):
    return tk.Label(parent, text=text, bg=parent["bg"], fg=color, bd=0,
                    font=(_FONT, size, "bold" if bold else "normal"), **kw)


def _card(parent, **kw):
    return tk.Frame(parent, bg=_CARD, highlightthickness=1, highlightbackground=_LINE, **kw)


def _choice(parent, text, command):
    return ttk.Button(parent, text=text, command=command, width=-4,
                      style="Flat.TButton", cursor="hand2")


def _highlight(button, active):
    button.configure(style="Soft.TButton" if active else "Flat.TButton")


def _dialog(owner, title, close):
    top = tk.Toplevel(owner, bg=_BG)
    top.title(title)
    top.transient(owner)
    top.protocol("WM_DELETE_WINDOW", close)
    top.bind("<Escape>", lambda _: close())
    return top


def _place(top, owner, *, width, height, minimum):
    # Use the actual font-scaled widget requests on high-DPI Windows systems.
    top.update_idletasks()
    sw, sh = top.winfo_screenwidth(), top.winfo_screenheight()
    w = min(sw-24, max(width, top.winfo_reqwidth()))
    h = min(sh-90, max(height, top.winfo_reqheight()))
    top.minsize(min(w, minimum[0]), min(h, minimum[1]))
    x = max(0, min(sw-w-8, owner.winfo_rootx()+(owner.winfo_width()-w)//2))
    y = max(0, min(sh-h-72, owner.winfo_rooty()+(owner.winfo_height()-h)//2))
    top.geometry(f"{w}x{h}+{x}+{y}")


def _batch_title(data):
    kinds = tuple(data["categories"])
    if data["filter"]:
        desc = _NOISE[int(data["filter"]["method"] == "radius")]
    elif kinds == FACILITIES:
        desc = "七类设施"
    elif kinds == PRIMARY:
        desc = "管线、衬砌、轨道"
    else:
        desc = "、".join(NAMES[k] for k in kinds)
    when = data["started"][:19].replace("T", " ")
    elapsed = f"    ·    {data['seconds']:.2f} 秒" if "seconds" in data else ""
    return (f"{when}    ·    {desc}    ·    {data['area']}    ·    {len(data['rows']):,} 项"
            f"{elapsed}    ·    算法 {data.get('method', 'V3.1')}")


def _group(status):
    return status if status in ("待核对", "已跳过", "未检出") else "已处理"


def _action(row, status, current):
    if status in ("待核对", "已跳过"):
        return "继续当前复核" if current else "载入复核"
    if row["category"]:
        if status != "未检出":
            return "查看任务"
        if row["details"].get("target_points", 0):
            return "定位补标"
    return ""


class AutoDialogs:
    """Dialog methods use AutoPanel's existing selection and persistence guards."""

    def close_panel(self):
        if self.panel:
            self.panel.destroy()
            self.panel = None
            self.preview = None

    def open_queue(self):
        self._free()
        if self.panel:
            self.panel.deiconify()
            self.panel.lift()
            self._list()
            return
        self.paths = batches(self.project, self.v.cloud)
        if not self.paths:
            self.info.set("暂无批次。选择标注范围，点设施名称或预览噪点后即可在这里复核。")
            self.v.state_var.set(self.info.get())
            return
        top = self.panel = _dialog(self.v.root, "复核队列", self.close_panel)
        head = tk.Frame(top, bg=_CARD, padx=16, pady=11)
        head.pack(fill="x")
        _label(head, "复核队列", size=13, bold=True).pack(side="left")
        self.queue_count = tk.StringVar(top)
        _label(head, textvariable=self.queue_count, color=_ACCENT, bold=True).pack(side="right")
        _label(head, self.v.source.name, color=_MUTED, anchor="w", width=1).pack(
            side="left", fill="x", expand=True, padx=12)
        tk.Frame(top, bg=_LINE, height=1).pack(fill="x")
        batch = tk.Frame(top, bg=_BG, padx=16, pady=11)
        batch.pack(fill="x")
        _label(batch, "预标批次", bold=True).pack(side="left", padx=(0, 10))
        titles = []
        for path in self.paths:
            try:
                titles.append(_batch_title(read_batch(path, self.v.cloud)))
            except (OSError, ValueError, KeyError, TypeError):
                titles.append("不可用的历史批次  "+path.name[:8])
        self.choose = ttk.Combobox(batch, values=titles, state="readonly", width=24)
        self.choose.pack(side="left", fill="x", expand=True)
        self.choose.current(self.paths.index(self.folder) if self.folder in self.paths else 0)
        self.choose.bind("<<ComboboxSelected>>", lambda _: self.run(self._change_batch))

        body = _card(top)
        body.pack(fill="both", expand=True, padx=16)
        filters = tk.Frame(body, bg=_CARD, padx=9, pady=8)
        filters.pack(fill="x")
        self.queue_kind = ttk.Combobox(filters, values=("全部类别",), state="readonly", width=11)
        self.queue_kind.pack(side="right")
        self.queue_kind.current(0)
        self.queue_kind.bind("<<ComboboxSelected>>", lambda _: self.run(self._list))
        self.queue_pending = tk.BooleanVar(top, value=True)
        self._queue_state = "待核对"
        self._queue_tabs = {}
        for name in _STATES:
            btn = _choice(filters, name, lambda n=name: self.run(lambda: self._select_state(n)))
            btn.pack(side="left", padx=(0, 3))
            self._queue_tabs[name] = btn

        foot = tk.Frame(top, bg=_BG, padx=13, pady=11)
        foot.pack(side="bottom", fill="x")
        right = tk.Frame(foot, bg=_BG)
        right.pack(side="right")
        self._button(right, "关闭", self.close_panel)
        self._queue_load = self._button(right, "载入复核", self.load_row, "Main.TButton")
        self.bulk = self._button(foot, "应用整批去噪…", lambda: self.apply_noise(True))
        self.bulk.pack_forget()
        self._queue_tip = _label(foot, color=_MUTED, anchor="w", justify="left")
        self._queue_tip.pack(side="left", fill="x", expand=True)

        self.queue_hint = tk.StringVar(top)
        detail = tk.Frame(body, bg="#f4f9f9", padx=12, pady=8)
        detail.pack(side="bottom", fill="x")
        _label(detail, "复核提示", color=_ACCENT, bold=True).pack(side="left", padx=(0, 10))
        message = _label(detail, textvariable=self.queue_hint, justify="left", anchor="w")
        message.pack(side="left", fill="x", expand=True)
        message.bind("<Configure>", lambda e: message.configure(wraplength=max(140, e.width-6)))
        table = tk.Frame(body, bg=_CARD)
        table.pack(fill="both", expand=True)
        cols = ("序号", "类别", "沿程范围", "初选点数", "状态")
        self.tree = tree = ttk.Treeview(table, columns=cols, show="headings", selectmode="browse", height=8)
        scroll = ttk.Scrollbar(table, orient="vertical", command=tree.yview)
        scroll.pack(side="right", fill="y")
        tree.configure(yscrollcommand=scroll.set)
        for name, size in zip(cols, (68, 115, 192, 126, 116)):
            tree.heading(name, text=name, anchor="center")
            tree.column(name, width=size, minwidth=size//2, anchor="center", stretch=name!="序号")
        tree.tag_configure("alternate", background="#f7f9fc")
        tree.tag_configure("未检出", foreground=_MUTED)
        tree.tag_configure("已跳过", foreground="#935512")
        tree.tag_configure("通过", foreground=_ACCENT)
        tree.tag_configure("退回", foreground="#ae4523")
        tree.pack(fill="both", expand=True)
        self._queue_empty = _label(table, color=_MUTED, size=10)
        tree.bind("<Double-Button-1>", self._double_row)
        tree.bind("<Return>", lambda _: self.run(self.load_row))
        tree.bind("<<TreeviewSelect>>", lambda _: self._detail())
        self.preview = None
        self._change_batch()
        _place(top, self.v.root, width=840, height=504, minimum=(710, 400))
        tree.focus_set()

    def _double_row(self, event):
        tree = self.tree
        key = tree.identify_row(event.y)
        if key and tree.identify_region(event.x, event.y) == "cell":
            tree.selection_set(key)
            self.run(self.load_row)
        return "break"

    def _change_batch(self):
        self.preview = None
        self.queue_kind.current(0)
        self._select_state("待核对")

    def _select_state(self, name):
        self._queue_state = name
        self.queue_pending.set(name == "待核对")
        self._list()

    def _filter_kind(self):
        return next((k for k, label in NAMES.items() if label == self.queue_kind.get()), None)

    def _list(self):
        old_key = self.tree.selection() if self.preview else ()
        self.tree.delete(*self.tree.get_children())
        self.queue_hint.set("")
        self._queue_load.state(["disabled"])
        self.bulk.pack_forget()
        self._queue_empty.place_forget()
        path = self.paths[self.choose.current()]
        if self.preview is None or self.preview["id"] != path.name:
            self.preview = None
            try:
                self.preview = read_batch(path, self.v.cloud)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.queue_kind.configure(values=("全部类别",))
                self.queue_kind.current(0)
                for name, button in self._queue_tabs.items():
                    button.configure(text=name)
                    _highlight(button, False)
                self._queue_empty.configure(text="该批次无法读取，请切换批次或重新计算。")
                self._queue_empty.place(relx=.5, rely=.52, anchor="center")
                self.queue_hint.set(str(exc))
                self.queue_count.set("批次不可用")
                self._queue_tip.configure(text="")
                return
            values = ["全部类别"] + [NAMES[k] for k in sorted(self.preview["categories"])]
            self.queue_kind.configure(values=values)
            self.queue_kind.current(0)
            if self.folder == path and getattr(self, "review_kind", None) in self.preview["categories"]:
                self.queue_kind.set(NAMES[self.review_kind])

        # The pending flag is also used by older automation and integrations.
        if self.queue_pending.get():
            self._queue_state = "待核对"
        elif self._queue_state == "待核对":
            self._queue_state = "全部"
        kind = self._filter_kind()
        shown = []
        totals = Counter()
        for row in self.preview["rows"]:
            if kind is not None and row["category"] != kind:
                continue
            status = self._preview_state(row)
            group = _group(status)
            totals[group] += 1
            totals["全部"] += 1
            if self._queue_state in ("全部", group):
                shown.append((row, status))
        for name, button in self._queue_tabs.items():
            button.configure(text=f"{name}  {totals[name]:,}")
            _highlight(button, name == self._queue_state)
        self.queue_count.set(f"显示 {len(shown):,} / {len(self.preview['rows']):,} 项")
        if self.preview["filter"]:
            if totals["待核对"]:
                self.bulk.pack(side="left", before=self._queue_tip, padx=(0, 8))
            self._queue_tip.configure(text="整批去噪处理全部待核对项，保留当前修边。")
        elif kind is not None:
            self._queue_tip.configure(text=f"载入后按沿程继续复核{NAMES[kind]}。")
        else:
            self._queue_tip.configure(text="双击行或按 Enter 打开。按类别筛选可连续复核同类设施。")
        for i, (row, status) in enumerate(shown):
            a, b = row["scope"]["interval"]
            key = str(row["index"])
            self.tree.insert("", "end", iid=key, tags=(status, "alternate" if i%2 else "plain"),
                             values=(row["index"]+1, NAMES[row["category"]], f"{a:.4f} – {b:.4f}",
                                     f"{row['count']:,}", status))
        if not shown:
            self._queue_empty.configure(text="没有符合条件的记录。可切换状态或类别。")
            self._queue_empty.place(relx=.5, rely=.52, anchor="center")
            hint = "已跳过的记录可以重新打开。"
            if not self.preview["filter"]:
                hint += "有原点但未检出的设施可定位补标。"
            self.queue_hint.set(hint)
            return
        active = str(self.active["index"]) if self.active and self.folder == path else ""
        key = next((v for v in (*old_key, active) if v and self.tree.exists(v)), str(shown[0][0]["index"]))
        self.tree.selection_set(key)
        self.tree.focus(key)
        self.tree.see(key)
        self._detail()

    def _preview_state(self, row):
        old = self.data, self.folder
        try:
            self.data, self.folder = self.preview, self.paths[self.choose.current()]
            return self._state(row)
        finally:
            self.data, self.folder = old

    def _same_item(self, row):
        return bool(self.active and self.folder == self.paths[self.choose.current()]
                    and self.active["index"] == row["index"] and self.part is self.e.part)

    def _detail(self):
        if not self.panel or not self.preview or not self.tree.selection():
            return
        row = self.preview["rows"][int(self.tree.selection()[0])]
        status = self._preview_state(row)
        action = _action(row, status, self._same_item(row))
        self._queue_load.configure(text=action or "载入复核")
        self._queue_load.state(["!disabled" if action else "disabled"])
        if status == "未检出" and not row["details"].get("target_points"):
            text = "当前范围没有可见原点。"
        elif _group(status) == "已处理":
            text = "已处理的去噪记录可在去噪设置中还原。" if not row["category"] else "可在任务与复核中查看、退回或处理疑问。"
        else:
            text = row["details"].get(NOTES[row["category"]], "")
            if not text and status == "未检出" and row["category"]:
                text = "当前段未检出该类。可定位后手工框选。"
        self.queue_hint.set(text)

    def load_row(self):
        self._free()
        if not self.preview or not self.tree.selection():
            return
        row = self.preview["rows"][int(self.tree.selection()[0])]
        status = self._preview_state(row)
        same = self._same_item(row)
        if not _action(row, status, same):
            return
        path = self.paths[self.choose.current()]
        latest = read_batch(path, self.v.cloud)
        if latest["rows"][row["index"]] != row:
            raise ValueError("批次内容已变化，请重新打开队列。")
        if _group(status) == "已处理":
            task = self.store.book.get("automatic", {}).get(f"{latest['id']}-{row['index']}")
            self.w.open()
            self.w.focus_id = task
            self.w.refresh()
            self.close_panel()
            return
        kind = self._filter_kind()
        if same:
            self.review_kind = kind
            self.close_panel()
            return
        if status == "未检出":
            self._manual_row(row)
            return
        if row["category"] and latest["hidden_sha256"] != (self.store.book.get("noise") or {}).get("sha256", ""):
            raise ValueError("去噪范围已变化，请重新预标。")
        if not len(self._fresh(path, row)):
            raise ValueError("当前条目没有可新增的点，已有标签和疑问点已保留。")
        if not self._leave():
            return
        self._read(path)
        self.review_kind = kind
        self.close_panel()
        self._go(row)

    def _manual_row(self, row):
        """Navigate to an undetected class without creating a label or a task."""
        scope = row["scope"]
        if not self._leave():
            return
        if not self.v.set_interval(*scope["interval"], example=scope["mode"]=="example", exact=True):
            return
        if scope["mode"] != "example":
            self.v.set_side_mode(scope["mode"], scope["box"])
        self.close_panel()
        if getattr(self.v, "desk", None):
            self.v.desk.set_page("manual")
        self.e.set_mode("box")
        self.e.set_class(row["category"])
        self.e.set_op("replace")
        self.info.set(f"待补标  ·  {NAMES[row['category']]}    在侧视与横断面分别框选，再确认类别。")

    def close_noise(self):
        if self.settings:
            self.settings.destroy()
            self.settings = None

    def open_noise(self):
        self._free()
        if self.settings:
            self.settings.deiconify()
            self.settings.lift()
            return
        top = self.settings = _dialog(self.v.root, "点云去噪", self.close_noise)
        head = tk.Frame(top, bg=_CARD, padx=18, pady=12)
        head.pack(fill="x")
        _label(head, "点云去噪", size=13, bold=True).pack(side="left")
        self.filter_count = tk.StringVar(top)
        _label(head, color=_ACCENT, textvariable=self.filter_count).pack(side="right")
        tk.Frame(top, bg=_LINE, height=1).pack(fill="x")
        foot = tk.Frame(top, bg=_BG, padx=13, pady=12)
        foot.pack(side="bottom", fill="x")
        right = tk.Frame(foot, bg=_BG)
        right.pack(side="right")
        self._button(right, "取消", self.close_noise)
        self._button(right, "预览噪点", self.preview_noise, "Main.TButton")
        self._button(foot, "恢复默认参数", self._reset_noise)

        form = _card(top, padx=15, pady=12)
        form.pack(fill="both", expand=True, padx=16, pady=(13, 0))
        bounds = tk.Frame(form, bg=_CARD)
        bounds.pack(fill="x")
        _label(bounds, "处理范围", bold=True).pack(side="left", padx=(0, 16))
        area = ttk.Combobox(bounds, values=RANGES, textvariable=self.area, state="readonly", width=12)
        area.pack(side="left")
        _label(bounds, "与主窗自动预标范围同步", color=_MUTED).pack(side="left", padx=12)

        methods = tk.Frame(form, bg=_CARD)
        methods.pack(fill="x", pady=(12, 8))
        _label(methods, "去噪方法", bold=True).pack(side="left", padx=(0, 16))
        self._noise_buttons = []
        for name in _NOISE:
            b = _choice(methods, name, lambda n=name: self._noise_mode(n))
            b.pack(side="left", padx=(0, 4))
            self._noise_buttons.append(b)

        self._noise_note = _label(form, color=_MUTED, anchor="w", justify="left")
        self._noise_note.pack(fill="x", pady=(0, 12))
        params = tk.Frame(form, bg=_CARD)
        params.pack(fill="x")
        self._noise_fields = []
        for col in range(2):
            params.columnconfigure(col, weight=1, uniform="fields")
            left, right_pad = (0, 8) if col==0 else (8, 0)
            title = _label(params, bold=True)
            title.grid(row=0, column=col, sticky="w", padx=(left, right_pad))
            entry = ttk.Entry(params, width=12)
            entry.grid(row=1, column=col, sticky="ew", padx=(left, right_pad), pady=(5, 4))
            hint = _label(params, color=_MUTED)
            hint.grid(row=2, column=col, sticky="w", padx=(left, right_pad))
            self._noise_fields.append((title, entry, hint))
        self._noise_mode(self.method.get())

        tk.Frame(form, bg=_LINE, height=1).pack(fill="x", pady=(13, 10))
        _label(form, "预览后，在主窗减去误选的稀疏管线及边缘点。确认应用后才会隐藏。", color=_MUTED,
               anchor="w", justify="left").pack(fill="x")

        actions = _card(top, padx=12, pady=10)
        actions.pack(fill="x", padx=16, pady=(10, 0))
        _label(actions, "已隐藏点", bold=True).pack(side="left", padx=(0, 14))
        restore = self._button(actions, "还原全部…", self.restore)
        export = self._button(actions, "另存清洁 PTS…", self.export)
        self.clean_out = self._button(actions, "打开导出目录", lambda: os.startfile(str(self.finished_export)))
        if not len(self.v.cloud.excluded_ids):
            restore.state(["disabled"])
            export.state(["disabled"])
        self.refresh()
        _place(top, self.v.root, width=546, height=410, minimum=(480, 386))

    def _noise_mode(self, method):
        self.method.set(method)
        radius = method == _NOISE[1]
        for name, button in zip(_NOISE, self._noise_buttons):
            _highlight(button, name == method)
        if radius:
            desc = "筛选指定半径内邻点不足的孤立点。半径使用原始点云坐标单位。"
            fields = (("搜索半径", "减小半径可筛出更多点"), ("最少邻点数", "1–128 个，不含点自身"))
        else:
            desc = "筛选近邻平均距离偏大的点。点云密度变化较大时可先试用此方法。"
            fields = (("近邻数", "1–128 个，不含点自身"), ("标准差倍数", "数值越大，保留的点越多"))
        self._noise_note.configure(text=desc)
        for i, (title, entry, hint) in enumerate(self._noise_fields):
            title.configure(text=fields[i][0])
            hint.configure(text=fields[i][1])
            entry.configure(textvariable=self.params[2*int(radius)+i])
            entry.selection_clear()

    def _reset_noise(self):
        defaults = Filter()
        values = (defaults.k, defaults.sigma) if self.method.get()==_NOISE[0] else (defaults.radius, defaults.minimum)
        offset = 0 if self.method.get()==_NOISE[0] else 2
        for i, value in enumerate(values):
            self.params[offset+i].set(str(value))
