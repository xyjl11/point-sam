"""Compare two masks tied to the same full-density section and locked wall band."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np

from .projection import BACKGROUND, fit_bounds


COMMON, A_ONLY, B_ONLY = 1, 2, 3
GROUPS = ((COMMON, "共同", "#73dcbe"), (A_ONLY, "仅 A", "#ffc56c"), (B_ONLY, "仅 B", "#8fbeff"))
_RGB = np.array([BACKGROUND, *(tuple(bytes.fromhex(c[1:])) for _, _, c in GROUPS)], np.uint8)
_PAGE, _INK, _MUTED, _TEAL = "#f2f5f9", "#182b40", "#586c81", "#087f74"
_FONT = "Microsoft YaHei UI"


class Comparison:
    """Sparse union and exact point counts, with five non-overlapping longitudinal bins."""

    def __init__(self, part, interval, a, b):
        s = np.asarray(part["s"])
        if (s.ndim != 1 or s.shape != part["id"].shape or any(
                m.dtype != np.bool_ or m.shape != s.shape for m in (a, b))):
            raise ValueError("必须使用同一区段和点序的两个选区。")
        lo, hi = map(float, interval)
        if not np.isfinite([lo, hi]).all() or hi <= lo:
            raise ValueError("比较区段无效。")
        self.part = part
        self.edges = np.linspace(lo, hi, 6)
        self.rows = np.flatnonzero(a | b)
        local = s[self.rows]
        if not np.all((local >= lo) & (local <= hi)):
            raise ValueError("候选包含比较区段以外的点。")
        aa, bb = a[self.rows], b[self.rows]
        self.codes = np.where(aa == bb, COMMON, np.where(aa, A_ONLY, B_ONLY)).astype("u1")
        # Interior edges belong to the next bin; the last bin includes the end.
        self.bins = np.searchsorted(self.edges[1:-1], local, side="right").astype("u1")
        self.counts = np.bincount(self.bins * 4 + self.codes, minlength=20).reshape(5, 4)
        self.total = self.counts.sum(axis=0)
        different = self.counts[:, A_ONLY] + self.counts[:, B_ONLY]
        self.priority = [int(i) for i in np.argsort(-different, kind="stable") if different[i]]

    def subset(self, index=None, codes=None):
        """Return section row numbers, not screen pixels or local point IDs."""
        take = np.ones(len(self.rows), bool)
        if index is not None:
            take &= self.bins == index
        if codes is not None:
            take &= np.isin(self.codes, list(codes))
        return self.rows[take]

    def adjustment(self, candidate, index, codes, op):
        """Produce a new full-section mask. Edits outside a selected bin survive."""
        keep = np.zeros(len(self.part["id"]), bool) if candidate is None else candidate.copy()
        if op == "replace":
            if index is None:
                keep[:] = False
            else:
                s = self.part["s"]
                lo, hi = self.edges[index:index+2]
                keep[(s >= lo) & ((s <= hi) if index == 4 else (s < hi))] = False
        elif op not in ("add", "subtract"):
            raise ValueError("未知对照操作。")
        keep[self.subset(index, codes)] = op != "subtract"
        return keep

    def image(self, axis, index, width, height):
        """Rasterize actual comparison points. Difference colors win at coincident pixels."""
        take = slice(None) if index is None else self.bins == index
        rows = self.rows[take]
        x, y = self.part[axis][rows], self.part["h"][rows]
        x0, x1, y0, y1 = fit_bounds(x, y, width, height, equal=True)
        image = np.zeros((height, width), "u1")
        ix = np.rint((x - x0) * ((width - 1) / (x1 - x0))).astype(np.intp)
        iy = np.rint((y1 - y) * ((height - 1) / (y1 - y0))).astype(np.intp)
        np.maximum.at(image, (iy, ix), self.codes[take])
        return f"P6\n{width} {height}\n255\n".encode("ascii") + _RGB[image].tobytes()


class CompareDialog:
    """Inspect frozen A/B without changing labels. Only explicit edits touch the candidate."""

    def __init__(self, editor, diff, caption):
        self.editor, self.diff = editor, diff
        win = self.win = tk.Toplevel(editor.v.root)
        win.title("候选对比")
        win.protocol("WM_DELETE_WINDOW", self.close)
        win.geometry(f"{max(700,min(890,win.winfo_screenwidth()-48))}x{max(435,min(585,win.winfo_screenheight()-95))}")
        win.minsize(700, 435)
        win.configure(bg=_PAGE)
        header = tk.Frame(win, bg="white", padx=14, pady=10)
        header.pack(fill="x")
        total = diff.total
        tk.Label(header, text="候选对比",bg="white",fg=_INK,font=(_FONT,13,"bold")).pack(side="left")
        tk.Label(header, text=f"分歧 {int(total[2]+total[3]):,} 点", bg="#fff3dc" if diff.priority else "#e3f6f2",
                 fg="#90560b" if diff.priority else _TEAL,padx=10,pady=4,font=(_FONT,9,"bold")).pack(side="right")
        tk.Label(header, text=f"A  原选区 {int(total[1]+total[2]):,}     B  {caption} {int(total[1]+total[3]):,}",
                 bg="white",fg=_MUTED,font=(_FONT,10),anchor="w",width=1).pack(side="left",fill="x",expand=True,padx=16)
        row = tk.Frame(win, bg=_PAGE)
        row.pack(fill="x", padx=14, pady=9)
        names = [f"全段    s {diff.edges[0]:.4f} – {diff.edges[-1]:.4f}"]
        for i, (_, _, left, right) in enumerate(diff.counts):
            names.append(f"{i+1}/5    s {diff.edges[i]:.4f} – {diff.edges[i+1]:.4f}    分歧 {left+right:,}")
        self.slice = ttk.Combobox(row, values=names, state="readonly", width=22)
        self.slice.current(0)
        self.slice.pack(side="left",fill="x",expand=True)
        self.slice.bind("<<ComboboxSelected>>", self.draw)
        next_btn = ttk.Button(row, text="下一处分歧", width=-4,command=self.next)
        next_btn.pack(side="left", padx=(6,0))
        if not diff.priority:
            next_btn.state(["disabled"])
        self._locate = ttk.Button(row, text="在主窗定位", width=-4,command=self.locate)
        self._locate.pack(side="left", padx=(6,0))
        if not getattr(getattr(editor.v,"auto",None),"active",None):
            ttk.Button(row, text="重设 A", width=-4, command=self.pin).pack(side="right", padx=(6,0))
        footer = tk.Frame(win, bg=_PAGE, padx=14, pady=10)
        footer.pack(side="bottom", fill="x")
        self.status = tk.StringVar(win)
        tk.Label(footer, textvariable=self.status, bg=_PAGE,fg=_MUTED,width=1,
                 anchor="w",font=(_FONT,9)).pack(side="bottom",fill="x",pady=(7,0))
        self._adjust=[]
        for text, op in (("加入候选", "add"), ("从候选减去", "subtract"), ("此范围仅留勾选点", "replace")):
            b=ttk.Button(footer,text=text,width=-5,command=lambda mode=op:self.apply(mode))
            b.pack(side="left",padx=(0,6))
            self._adjust.append(b)
        ttk.Button(footer,text="返回主窗",command=self.close,style="Main.TButton",width=-5).pack(side="right")
        legend = tk.Frame(win, bg="#142330", padx=12, pady=7)
        legend.pack(fill="x", padx=14)
        tk.Label(legend,text="操作分组",font=(_FONT,9),bg="#142330",fg="#b9d2dc").pack(side="left",padx=(0,12))
        self.checks = {}
        for code, label, color in GROUPS:
            enabled = tk.BooleanVar(win, value=code!=COMMON)
            name = tk.StringVar(win)
            self.checks[code] = enabled, name
            tk.Checkbutton(legend, textvariable=name, variable=enabled, fg=color, bg="#142330",
                           activebackground="#142330", activeforeground=color, selectcolor="#142330",
                           command=self.describe, font=(_FONT,10,"bold")).pack(side="left",padx=(0,12))
        for label,codes in (("全选",(COMMON,A_ONLY,B_ONLY)),("仅选分歧",(A_ONLY,B_ONLY))):
            tk.Button(legend,text=label,command=lambda group=codes:self._choose(group),font=(_FONT,9),
                      fg="#deefef",bg="#264257",bd=0,padx=8,pady=3,relief="flat",
                      activebackground="#35647a",activeforeground="white").pack(side="right",padx=(6,0))
        self.canvas = tk.Canvas(win, bg="#142330", highlightthickness=0)
        self.canvas.pack(fill="both",expand=True,padx=14)
        self._images = []
        self._timer = None
        self.canvas.bind("<Configure>", self._resize)
        win.bind("<Destroy>", self._destroyed, add="+")
        self.draw()

    @property
    def index(self):
        return self.slice.current() - 1 if self.slice.current() > 0 else None

    @property
    def enabled(self):
        return [k for k, (v, _) in self.checks.items() if v.get()]

    def _choose(self,codes):
        for code,(enabled,_) in self.checks.items():
            enabled.set(code in codes)
        self.describe()

    def next(self):
        queue = self.diff.priority
        i = self.index
        if queue:
            self.slice.current(1 + queue[(queue.index(i)+1) % len(queue)] if i in queue else 1 + queue[0])
            self.draw()

    def _resize(self, event):
        if not self._images:
            self.draw()
            return
        if self._timer is not None:
            self.win.after_cancel(self._timer)
        self._timer = self.win.after(60, self.draw)

    def draw(self, event=None):
        if self._timer is not None:
            self.win.after_cancel(self._timer)
            self._timer = None
        self.describe()
        cv = self.canvas
        w, h = cv.winfo_width()//2 - 12, cv.winfo_height() - 53
        if w < 32 or h < 32:
            return
        cv.delete("all")
        self._images.clear()
        rows = self.diff.subset(self.index)
        def limits(key):
            values = self.diff.part[key][rows]
            return f"{key}  {values.min():.4f} 至 {values.max():.4f}"
        for i,(axis, title) in enumerate((("s","侧视 · 沿程与高度"), ("u","横断面 · 横距与高度"))):
            x = 8 + i * (w+12)
            cv.create_text(x, 12, text=title, anchor="w", fill="#d3e5ed")
            pix = tk.PhotoImage(master=cv, data=self.diff.image(axis, self.index, w,h), format="PPM")
            self._images.append(pix)
            cv.create_image(x, 26, image=pix, anchor="nw")
            if rows.size:
                cv.create_text(x+w//2,h+39,text=f"{limits(axis)}    {limits('h')}",
                               fill="#b9d2dc",font=("Microsoft YaHei UI",8))
            else:
                cv.create_text(x+w//2,h//2+26, text="本片没有候选点", fill="#b9d2dc")

    def describe(self):
        i = self.index
        counts = self.diff.total if i is None else self.diff.counts[i]
        for code, label, _ in GROUPS:
            self.checks[code][1].set(f"{label}  {counts[code]:,}")
        selected = int(sum(counts[k] for k in self.enabled))
        for button in [self._locate,*self._adjust]:
            button.state(["!disabled" if selected else "disabled"])
        if selected:
            scope="全段" if i is None else f"第 {i+1} 片"
            self.status.set(f"{scope}已勾选 {selected:,} 点  ·  双图保留原始对照。只修改黄色候选，可在主窗撤销。")
        else:
            self.status.set("当前分组没有选中点，请更换分组或区段。")

    def current(self):
        ed = self.editor
        if ed._dialog is not self or ed.part is not self.diff.part or not ed._state_ready():
            self.close()
            return False
        if ed._drawing():
            self.status.set("主窗口还有未完成的手势，请先完成或撤销。")
            return False
        return True

    def apply(self, op):
        if not self.current():
            return
        if not self.diff.subset(self.index, self.enabled).size:
            self.status.set("当前勾选没有点，请选择其他分组。")
            return
        ed = self.editor
        mask = self.diff.adjustment(ed.candidate, self.index, self.enabled, op)
        ed.set_mode("box")
        ed.set_op("replace")
        ed.accept_mask(mask)
        ed.set_op("add")
        self.status.set(f"主窗口当前有 {ed.n:,} 个候选。可回主窗修边，尚未赋类。")

    def locate(self):
        if not self.current():
            return
        d, ed = self.diff, self.editor
        rows = d.subset(self.index, self.enabled)
        if not len(rows):
            self.status.set("勾选分组里没有点，请重选。")
            return
        ed.set_mode("box")
        v = ed.v
        for pane, axis in (("side","s"), ("cross","u")):
            w, h = ed.pixels(pane)
            bounds = fit_bounds(d.part[axis][rows], d.part["h"][rows], w, h, equal=True)
            if pane == "side":
                v._remember_side_camera(bounds, w, h)
            v._bound[pane] = bounds
            ed.paint_bounds.pop(pane,None)
            v._schedule(pane, 0)
        self.status.set(f"主窗口已定位到勾选的 {len(rows):,} 点。黄色候选未变。")
        v.root.lift()

    def pin(self):
        if not self.current():
            return
        ed = self.editor
        if not ed.n:
            self.status.set("主窗口需要有待选点。")
            return
        ed._comparison = None
        ed._baseline = ed.candidate
        ed.hint.set("已用当前黄色选区重设 A。修边或智能回传后可重新比较。")
        self.close()

    def _destroyed(self, event):
        # Closing the application destroys child windows without invoking
        # their window-manager close handlers. Do not leave a Tcl timer behind.
        if event.widget is not self.win:
            return
        if self.editor._dialog is self:
            self.editor._dialog = None
        if self._timer is not None:
            self.win.after_cancel(self._timer)
            self._timer = None

    def close(self):
        self.win.destroy()
