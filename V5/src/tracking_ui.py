"""An isolated proposal window. Only accepted rows reach the project workflow."""
from __future__ import annotations

from dataclasses import dataclass, field
import csv
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

from .projection import fit_bounds, raster_ppm
from .selection import overlay_ppm, rectangle_mask
from .side_detail import wall_mask
from .tracking import Segment, StopTracking, track


@dataclass
class Review:
    segment: Segment
    labels: np.ndarray
    decision: str = "待核对"
    history: list = field(default_factory=list)
    mask: np.ndarray = field(init=False)

    def __post_init__(self):
        self.mask = self.segment.initial

    def counts(self):
        old = self.labels[self.mask]
        return len(old), int((old == 1).sum()), int((old > 1).sum())

    def adjust(self, side, cross, add):
        incoming = rectangle_mask(self.segment.part, side, cross)
        updated = self.mask | incoming if add else self.mask & ~incoming
        if np.array_equal(self.mask, updated):
            return False
        self.history.append(self.mask)
        self.history = self.history[-8:]
        self.mask = updated
        self.decision = "待核对"
        return True

    def undo(self):
        if self.history:
            self.mask = self.history.pop()
            self.decision = "待核对"


def accepted_points(reviews):
    """Return one de-duplicated transaction while preserving segment ownership."""
    intervals, groups = [], []
    for row in reviews:
        if row.decision != "接受":
            continue
        ids = row.segment.part["id"][row.mask]
        if len(ids):
            intervals.append(row.segment.interval)
            groups.append(np.unique(ids))
    if not groups:
        raise ValueError("请先核对并接受至少一个非空区段。")
    ids = np.unique(np.concatenate(groups))
    if len(ids) != sum(map(len, groups)):
        raise ValueError("跨段点号有重复，请重新生成建议。")
    return ids, intervals, groups


def _compute(out, cancel, cloud, part, mask, interval, width, steps, wall_filter, continuation):
    """Worker boundary. Never call Tk from this thread."""
    try:
        for i, segment in enumerate(track(cloud, part, mask, interval, width=width, steps=steps,
                                           wall_filter=wall_filter, cancelled=cancel.is_set)):
            if cancel.is_set():
                return
            if not continuation or i > 0:
                out.put(("row", segment))
            if segment.reason:
                out.put(("end", segment.reason))
                return
        out.put(("end", "已完成短程追踪"))
    except StopTracking as exc:
        out.put(("end", str(exc)))
    except Exception as exc:
        # Data/cache failures must invalidate the batch, even if a prefix was generated.
        out.put(("error", str(exc)))


class TrackingWindow:
    """One non-modal review window per viewer. All suggestions are transient."""
    def __init__(self, viewer):
        self.v = viewer
        self.win = self.timer = self.cancel = None
        self.reviews = []
        self.current = -1
        self.busy = False
        self.images = {}
        self.bounds = {}
        self.boxes = {}
        self.drag = None
        self.token = None

    def _stamp(self):
        v = self.v
        e = v.editor
        if (getattr(v, "_closed", False) or not e._state_ready() or not e.n or e.candidate is None
                or e.rects or e.drag or getattr(v, "_picking_band", False) or e.class_id() != 1):
            return None
        return (id(v.cloud), v.cloud.fingerprint, id(e.store), e.store.revision, e.store.generation,
                tuple(v.current_interval), id(v.current_section), id(e.candidate),
                v._active_side_mode(), tuple(v.side_region) if v.side_region is not None else None)

    def open(self):
        if self.win:
            self.win.deiconify()
            self.win.lift()
            return
        if self._stamp() is None:
            messagebox.showinfo("管线追踪", "请先在全密度区段圈出单根管线，保留黄色候选并选“管线”。"
                                "\n如在框选中，请先完成两幅框。", parent=self.v.root)
            return
        self._build()
        self.start()
        self._poll()

    def _build(self):
        win = self.win = tk.Toplevel(self.v.root)
        win.title("V5 · 管线追踪试验")
        win.geometry("980x685")
        win.minsize(770, 560)
        win.configure(bg="#edf2f5")
        win.protocol("WM_DELETE_WINDOW", self._request_close)
        win.bind("<Escape>", lambda e: self.cancel_box())
        win.bind("<Control-z>", lambda e: self.undo())
        self.width = tk.StringVar(win, value="0.4")
        self.steps = tk.StringVar(win, value="5")
        self.op = tk.StringVar(win, value="减点")
        self.status = tk.StringVar(win)
        self.hint = tk.StringVar(win)
        self.summary = tk.StringVar(win)
        self.labels = {}
        head = tk.Frame(win, bg="#172d40", padx=14, pady=10)
        head.pack(fill="x")
        tk.Label(head, text="管线追踪  /  逐段复核", font=("Microsoft YaHei UI", 13, "bold"),
                 bg="#172d40", fg="white").pack(side="left")
        tk.Label(head, text="仅补未标点    ·    黄色为候选    ·    同侧向前最多 5 段",
                 bg="#172d40", fg="#cee4ef").pack(side="right")

        def bar():
            f = tk.Frame(win, bg="#edf2f5")
            f.pack(fill="x", padx=12, pady=4)
            return f

        def button(f, label, command, primary=False):
            b = ttk.Button(f, text=label, command=command, width=0,
                           style="Main.TButton" if primary else "Browse.TButton")
            b.pack(side="left", padx=(0, 5))
            return b

        run = bar()
        for text, var, choices in (("段宽", self.width, ("0.1", "0.2", "0.4", "0.8")),
                                    ("段数", self.steps, (1, 2, 3, 4, 5))):
            tk.Label(run, text=text, bg="#edf2f5").pack(side="left")
            ttk.Combobox(run, textvariable=var, state="readonly", values=choices,
                         width=5).pack(side="left", padx=(4, 10))
        button(run, "从主窗重算", self.start)
        self.continue_button = button(run, "以本段续追", self.continue_from_row)
        self.stop_button = button(run, "取消追踪", self.stop)
        button(run, "下一处待核", self.next_pending)
        self.initial_button = button(run, "导出初选", self.export_initial)
        tk.Label(win, textvariable=self.status, bg="#edf2f5", fg="#135c63",
                 anchor="w", font=("Microsoft YaHei UI", 9, "bold")).pack(fill="x", padx=14)
        columns = ("序号", "沿程", "建议点数", "已有管线", "异类冲突", "决定", "说明")
        table = self.table = ttk.Treeview(win, columns=columns, show="headings", height=6,
                                          selectmode="browse")
        for c, w in zip(columns, (54, 158, 76, 76, 76, 78, 160)):
            table.heading(c, text=c)
            table.column(c, width=w, minwidth=38, anchor="center", stretch=(c == "说明"))
        table.pack(fill="x", padx=12, pady=5)
        table.bind("<<TreeviewSelect>>", self._selected)
        table.tag_configure("接受", foreground="#006759")
        table.tag_configure("疑问", foreground="#af560d")
        table.tag_configure("拒绝", foreground="#758893")
        actions = bar()
        button(actions, "接受", lambda: self.decide("接受"), True)
        button(actions, "拒绝", lambda: self.decide("拒绝"))
        button(actions, "疑问", lambda: self.decide("疑问"))
        for op in ("减点", "加点"):
            ttk.Radiobutton(actions, text=op, variable=self.op, value=op,
                            command=self.cancel_box).pack(side="left", padx=4)
        button(actions, "撤销修边", self.undo)
        button(actions, "取消框", self.cancel_box)
        button(actions, "适配", self.fit)
        tk.Label(win, textvariable=self.hint, anchor="w", bg="#edf2f5",
                 fg="#314d5c").pack(fill="x", padx=14, pady=(0, 5))
        footer = tk.Frame(win, bg="white", padx=14, pady=8)
        footer.pack(side="bottom", fill="x")
        self.submit_button = ttk.Button(footer, text="提交已接受段", command=self.submit, style="Main.TButton")
        self.submit_button.pack(side="right")
        tk.Label(footer, textvariable=self.summary, anchor="w", bg="white", fg="#0b615e").pack(side="left")
        plots = tk.Frame(win, bg="#edf2f5")
        plots.pack(fill="both", expand=True, padx=10, pady=(0, 9))
        self.views = {}
        for k, title in (("s", "侧视 · 沿程 s"), ("u", "横断面 · 横距 u，正向为左壁")):
            panel = tk.Frame(plots, bg="white")
            panel.pack(side="left", expand=True, fill="both", padx=2)
            self.labels[k] = tk.Label(panel, text=title, bg="white", fg="#294a5f", anchor="w")
            self.labels[k].pack(fill="x", padx=6, pady=3)
            cv = self.views[k] = tk.Canvas(panel, width=50, height=50, bg="#0c161f",
                                            highlightthickness=0, cursor="crosshair")
            cv.pack(fill="both", expand=True)
            cv.bind("<Configure>", lambda e: self.fit())
            cv.bind("<MouseWheel>", lambda e, key=k: self._zoom(e, key))
            cv.bind("<ButtonPress-1>", lambda e, key=k: self._start_box(e, key))
            cv.bind("<B1-Motion>", lambda e, key=k: self._move(e, key))
            cv.bind("<ButtonRelease-1>", lambda e, key=k: self._finish_box(e, key))

    def _current(self):
        return self.reviews[self.current] if 0 <= self.current < len(self.reviews) else None

    def _valid(self):
        return self.win is not None and self.token is not None and self._stamp() == self.token

    def _refresh(self):
        accepted = [r for r in self.reviews if r.decision == "接受"]
        n = sum(int(r.mask.sum()) for r in accepted)
        conflicts = sum(r.counts()[2] for r in accepted)
        self.summary.set(f"已接受 {len(accepted)} 段 · {n:,} 点 · 异类 {conflicts:,} 点将跳过　未接受段不提交")
        ready = not self.busy and self._valid() and not (self.drag or self.boxes)
        self.submit_button.state(["!disabled" if ready and n else "disabled"])
        self.continue_button.state(["!disabled" if ready and 0 <= self.current < 5 else "disabled"])
        self.stop_button.state(["!disabled" if self.busy else "disabled"])
        self.initial_button.state(["!disabled" if ready and self.reviews else "disabled"])

    def export_initial(self):
        """Frozen seed and proposals, including rejected rows, before manual edits."""
        if self.busy or not self.reviews or not self._valid():
            return
        dest=filedialog.asksaveasfilename(parent=self.win,title="试标初选 · 包含种子和所有原建议，含拒绝段",
                initialfile="追踪初选.csv",defaultextension=".csv",filetypes=[("CSV","*.csv")])
        if not dest or not self._valid():
            return
        try:
            ids = np.unique(np.concatenate([r.segment.part["id"][r.segment.initial] for r in self.reviews]))
            with Path(dest).open("x",encoding="utf-8-sig",newline="") as f:
                out=csv.writer(f)
                out.writerow(("point_id","source_sha256","status"))
                out.writerows((int(i),self.v.cloud.fingerprint,"draft") for i in ids)
            self.hint.set(f"已导出本轮修边前候选 {len(ids):,} 点，含种子及拒绝段。")
        except (OSError, ValueError) as exc:
            messagebox.showerror("未导出初选",str(exc),parent=self.win)

    def _update_row(self, i):
        row = self.reviews[i]
        a, b = row.segment.interval
        values = ("种子" if not i else str(i), f"{a:.4f} – {b:.4f}", *row.counts(), row.decision,
                  row.segment.reason or f"局部拟合半径 {row.segment.radius:.4f}")
        if not self.table.exists(str(i)):
            self.table.insert("", "end", iid=str(i))
        self.table.item(str(i), values=values, tags=(row.decision,))
        self._refresh()

    def _show(self, i):
        if i < 0 or i >= len(self.reviews):
            return
        self.current = i
        self.table.selection_set(str(i))
        self.table.see(str(i))
        self.fit()

    def _selected(self, _):
        indices = self.table.selection()
        if indices and int(indices[0]) != self.current:
            self._show(int(indices[0]))

    def _empty(self, keep=0):
        for item in self.table.get_children()[keep:]:
            self.table.delete(item)
        self.reviews = self.reviews[:keep]
        if not keep:
            self.current = -1
            for cv in self.views.values():
                cv.delete("all")
            self.images.clear()
            self.bounds.clear()
        self.cancel_box()

    def _abort(self):
        if self.cancel is not None:
            self.cancel.set()
        self.cancel = None
        self.busy = False
        self.events = None

    def _invalidate(self, reason):
        self._abort()
        self.token = None
        self._empty()
        self.status.set(reason)
        self.hint.set("请在主窗准备单根管线候选，然后点击“从主窗重算”。")

    def stop(self):
        self._invalidate("已取消追踪，未修改主窗或正式标签。")

    def start(self):
        if self.reviews and not messagebox.askyesno("重新追踪？", "本次临时建议和逐段决定将清空，继续？",
                                                   default="no", parent=self.win):
            return
        stamp = self._stamp()
        if not stamp:
            self._invalidate("需要在主窗选择一根管线作为种子。")
            return
        self._abort()
        self._empty()
        self.token = stamp
        self._run(self.v.current_section, self.v.editor.candidate, self.v.current_interval, False)

    def continue_from_row(self):
        row = self._current()
        if self.busy or not self._valid() or not row or self.drag or self.boxes or self.current >= 5:
            return
        if row.decision in ("拒绝", "疑问") or not np.any(row.mask):
            self.hint.set("请先核对并修正种子，不从拒绝、疑问或空段续追。")
            return
        if len(self.reviews) > self.current+1 and not messagebox.askyesno(
                "以本段续追？", "本段及之前的决定将保留，之后的建议和决定将替换。继续？",
                parent=self.win, default="no"):
            return
        if not self._valid():
            return
        self._empty(self.current+1)
        self._run(row.segment.part, row.mask, row.segment.interval, True)

    def _run(self, part, mask, interval, continuation):
        mode, region = self.token[-2:]
        section_width = self.v._wall_width()
        if mode == "example":
            from .viewer import _side_wall_mask
            # A continuation seed has already passed the original wall filter.
            wall = lambda p: _side_wall_mask(p) if "x" in p else None
        else:
            wall = lambda p: wall_mask(p, mode, region, section_width)
        excluded=getattr(self.v.cloud,"excluded_ids",None)
        if excluded is not None and len(excluded):
            from .denoise import subset
            visible=wall
            def wall(p):
                src=visible(p)
                clean=~subset(excluded,p["id"])
                return clean if src is None else clean & src
        steps = min(5-max(0, self.current), int(self.steps.get()))
        self.events = queue.Queue()
        self.cancel = threading.Event()
        self.busy = True
        self.started = time.monotonic()
        self.first = None
        self.status.set("正在拟合并向前追踪，可先核对已显示区段。")
        self._refresh()
        threading.Thread(target=_compute, daemon=True, name="V5-pipe-tracking",
                         args=(self.events, self.cancel, self.v.cloud, part, mask,
                               interval, float(self.width.get()), steps, wall, continuation)).start()

    def _poll(self):
        self.timer = None
        if not self.win:
            return
        if self.token is not None and not self._valid():
            self._invalidate("主窗种子、壁带、区段或标签版本已变化，已丢弃过期建议。")
        while self.busy:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "row":
                i = len(self.reviews)
                labels = self.v.editor.store.get(value.part["id"])
                self.reviews.append(Review(value, labels))
                self._update_row(i)
                if i and self.first is None:
                    self.first = time.monotonic()-self.started
                if i == 0:
                    self._show(0)
                self.status.set(f"追踪中 · 已生成 {i} 段，点击表格可提前复核。")
            elif kind == "end":
                self._abort()
                timing = f" · 首段 {self.first:.2f} 秒" if self.first is not None else ""
                self.status.set(f"{value}{timing} · 本轮共 {time.monotonic()-self.started:.2f} 秒")
                self._refresh()
            else:
                self._invalidate("计算失败，已丢弃建议 · " + value)
        self.timer = self.win.after(60, self._poll)

    def decide(self, decision):
        row = self._current()
        if not row or not self._valid():
            return
        if self.boxes or self.drag:
            self.hint.set("请先完成双图修边，或点“取消框”。")
            return
        if decision == "接受" and not row.mask.any():
            self.hint.set("空选区无法接受，请补点或拒绝本段。")
            return
        row.decision = decision
        self._update_row(self.current)
        self.next_pending()

    def next_pending(self):
        for delta in range(1, len(self.reviews)+1):
            i = (self.current+delta) % len(self.reviews)
            if self.reviews[i].decision == "待核对":
                self._show(i)
                return
        self.hint.set("已核完当前建议，提交仅包含明确接受的区段。")

    def submit(self):
        if self.busy or not self._valid() or self.boxes or self.drag:
            return
        try:
            ids, intervals, groups = accepted_points(self.reviews)
            if not messagebox.askyesno("一次性提交管线？",
                    f"接受 {len(groups)} 段，共 {len(ids):,} 点。仅补未标点，按一笔操作保存。\n"
                    "拒绝、疑问和待核对段不提交。主窗口黄色种子将清空，即使种子段未接受。\n"
                    "确定继续？", default="no", parent=self.win):
                return
            if not self._valid():
                return
            records = [dict(interval=list(r.segment.interval),decision=r.decision,
                            reason=r.segment.reason,selected=r.counts()[0],
                            other_class=r.counts()[2]) for r in self.reviews]
            n = self.v.workflow.commit_track(ids, intervals, groups, decisions=records)
        except (ValueError, OSError, RuntimeError) as exc:
            if self.win:
                messagebox.showerror("未完成提交", str(exc), parent=self.win)
            return
        self.close()
        self.v.state_var.set(f"追踪确认 {len(groups)} 段 · 新增管线 {n:,} 点，请在任务中复核。")

    def cancel_box(self):
        self.boxes.clear()
        self.drag = None
        for cv in self.views.values():
            cv.delete("box")
        self.hint.set("滚轮缩放 · 两图各框一次，取交集修边 · 改动后须重新接受。")
        self._refresh()

    def undo(self):
        row = self._current()
        if self.boxes or self.drag:
            self.cancel_box()
        elif row:
            row.undo()
            self._update_row(self.current)
            self._draw()

    def fit(self):
        self.cancel_box()
        self.bounds.clear()
        self._draw()

    def _draw(self):
        row = self._current()
        if not row:
            return
        part = row.segment.part
        for k, cv in self.views.items():
            w, h = cv.winfo_width(), cv.winfo_height()
            if min(w, h) < 8:
                continue
            if k not in self.bounds:
                self.bounds[k] = fit_bounds(part[k], part["h"], w, h, equal=True)
            b = self.bounds[k]
            ppm = raster_ppm(part[k], part["h"], w, h, b)
            ppm = overlay_ppm(ppm, part[k], part["h"], w, h, b, row.labels, row.mask)
            self.images[k] = tk.PhotoImage(master=cv, data=ppm, format="PPM")
            cv.delete("all")
            cv.create_image(0, 0, anchor="nw", image=self.images[k])
            title = "侧视 · 沿程 s" if k == "s" else "横断面 · 横距 u"
            visible = (part[k]>=b[0]) & (part[k]<=b[1]) & (part["h"]>=b[2]) & (part["h"]<=b[3])
            self.labels[k].configure(text=f"{title}  {b[0]:.3f} 至 {b[1]:.3f}   ·   视野外候选 {int((row.mask & ~visible).sum())}")

    def _zoom(self, e, k):
        if k not in self.bounds or self.drag or self.boxes:
            return
        x, y = self._world(e, k)
        origin = np.array([x, x, y, y])
        scale = .8 if e.delta > 0 else 1.25
        b = origin + (np.asarray(self.bounds[k])-origin)*scale
        if 1e-6 < min(b[1]-b[0], b[3]-b[2]) and max(b[1]-b[0], b[3]-b[2]) < 100:
            self.bounds[k] = b
            self._draw()

    def _world(self, e, k):
        a, b, c, d = self.bounds[k]
        cv = self.views[k]
        fx = np.clip(e.x / max(1, cv.winfo_width()-1), 0, 1)
        fy = np.clip(e.y / max(1, cv.winfo_height()-1), 0, 1)
        return a+fx*(b-a), d-fy*(d-c)

    def _start_box(self, e, k):
        if not self._valid() or k not in self.bounds:
            return
        self.drag = (k, e.x, e.y, self._world(e, k))
        self._refresh()

    def _move(self, e, k):
        if self.drag and self.drag[0] == k:
            cv = self.views[k]
            cv.delete("box")
            cv.create_rectangle(*self.drag[1:3], e.x, e.y, outline="#f8e54f", width=2, tags="box")

    def _finish_box(self, e, k):
        if not self.drag or self.drag[0] != k:
            return
        self._move(e, k)
        _, x, y, (a, c) = self.drag
        self.drag = None
        if abs(x-e.x) < 2 or abs(y-e.y) < 2:
            self.cancel_box()
            return
        b, d = self._world(e, k)
        self.boxes[k] = (a, b, c, d)
        if len(self.boxes) < 2:
            self.hint.set("还差横断面框" if k == "s" else "还差侧视框")
            return
        row = self._current()
        changed = row.adjust(self.boxes["s"], self.boxes["u"], self.op.get() == "加点")
        self.cancel_box()
        self._update_row(self.current)
        self._draw()
        if not changed:
            self.hint.set("交集未改变候选，请检查选区或加减模式。")

    def _request_close(self):
        if self.reviews and not messagebox.askyesno("退出追踪？",
                "临时追踪建议和逐段决定不会保存。主窗种子与正式标签保持不变。继续关闭？",
                parent=self.win, default="no"):
            return
        self.close()

    def close(self):
        self._abort()
        if self.win:
            if self.timer is not None:
                self.win.after_cancel(self.timer)
            self.win.destroy()
        self.win = self.timer = self.token = None
        self.reviews.clear()
        self.images.clear()
        self.current = -1

    def reset(self):
        self.close()
