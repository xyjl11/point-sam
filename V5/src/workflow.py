"""Tk controller for review tasks, scoped drafts, tracking commits and publication."""
from __future__ import annotations

import csv
import getpass
import os
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np

from .annotations import LABEL_NAMES
from .projection import fit_bounds
from .review import STATES, make_scope, scoped_ids, core_mask, relocate, import_legacy
from .side_controls import TITLES
from .publish import publish


_ALL_STATES = "全部状态"
_ALL_CLASSES = "全部类别"
_DOUBT = "有疑问"
_PAGE, _INK, _MUTED, _TEAL = "#f2f5f9", "#182b40", "#586c81", "#087f74"
_FONT = "Microsoft YaHei UI"


def _task_matches(task, status, category, phrase):
    """List filtering never changes the stored tasks or the publication scope."""
    if status == _DOUBT:
        if not task.get("doubt"):
            return False
    elif status != _ALL_STATES and task["status"] != status:
        return False
    if category != _ALL_CLASSES and LABEL_NAMES[task["category"]] != category:
        return False
    return not phrase or any(phrase in (task.get(k) or "").casefold()
                             for k in ("name","operator","reviewer"))


def _next_pending(tasks, current):
    """Steps through visible tasks without submitting or approving anything."""
    pos = next((i for i,t in enumerate(tasks) if t["id"] == current), -1)
    for offset in range(1, len(tasks)+1):
        item = tasks[(pos+offset) % len(tasks)]
        if item["status"] == "待复核" and not item.get("doubt"):
            return item["id"]
    return None


def _actions(tasks):
    """Enable only meaningful operations. The ledger still enforces all checks."""
    enabled = set()
    if (tasks and len({t["category"] for t in tasks}) == 1 and
            all(t["status"] in ("通过","待复核") and t.get("points") for t in tasks)):
        enabled.add("试标")
    if len(tasks) != 1:
        return enabled
    task, = tasks
    enabled.add("定位")
    if task["status"] in ("通过","待复核"):
        enabled.add("退回")
    if task["status"] != "通过":
        enabled.update(("重划","疑问"))
        if task.get("doubt"):
            enabled.update(("查找","处理"))
        else:
            enabled.add("送审")
            if task["status"] == "待复核":
                enabled.add("通过")
    return enabled


def _publisher(events, stop, args):
    try:
        path = publish(*args, progress=lambda f,s:events.put(("progress", f"{f:.0%}  {s}")),
                       cancelled=stop.is_set)
        events.put(("done", path))
    except Exception as exc:
        events.put(("error", str(exc) or type(exc).__name__))


class Workflow:
    def __init__(self, viewer):
        self.v, self.ed = viewer, viewer.editor
        self.window = self.tree = self.pending = self.final = self.worker = None
        self.stop = threading.Event()
        self.events = queue.Queue()
        self.operator = tk.StringVar(viewer.root, value=getpass.getuser())
        self.operator.trace_add("write",self._operator_changed)
        self.reviewer = tk.StringVar(viewer.root)
        self.summary = tk.StringVar(viewer.root, value="等待加载")
        self.status = tk.StringVar(viewer.root)
        self.stats = tk.StringVar(viewer.root)
        self.detail = tk.StringVar(viewer.root)
        self.focus_id = None
        self._bounds_key = None

    @property
    def store(self):
        if self.ed.store is None or self.v.cloud is None or self.v.cloud.is_preview:
            raise ValueError("请等待原始点与工程校验完成。")
        return self.ed.store

    def run(self, fn):
        try:
            return fn()
        except (ValueError, RuntimeError, OSError, MemoryError) as exc:
            self.refresh()
            msg = str(exc) or "内存不足，请缩小范围。"
            self.ed.hint.set(msg)
            self.status.set(msg)
            messagebox.showwarning("V5 · 操作未完成", msg, parent=self.window or self.v.root)

    def reset(self):
        self.stop.set()
        # A previous publication cleans up in its worker. Never show its result in a new source.
        self.worker = None
        self.events = queue.Queue()
        self.pending = self._bounds_key = self.final = self.focus_id = None
        self.close_panel()
        self.stats.set("")
        self.reviewer.set("")

    def attached(self):
        s = self.store
        self._operator_changed()
        interval = s.interval if getattr(s, "cloud", None) is self.v.cloud else s.bind(self.v.cloud)
        if s.alignment_changed:
            self.ed.hint.set("坐标模型已改变，已按原中心锚点定位。原任务已退回，请检查并重划。")
        self.refresh()
        return interval

    def _operator_changed(self, *_):
        if self.ed.store is not None:
            self.ed.store.actor=self.operator.get().strip()

    def locked(self, ids):
        return self.store.locked(ids)

    def saved(self):
        self.refresh()

    def changed(self):
        self.refresh()

    def _ready(self, allow_candidate=False):
        if getattr(self.v,'_moving',None) or not self.ed._state_ready() or self.ed.drag is not None or self.ed.rects or self.v._picking_band:
            raise ValueError("请等待全密度区段就绪并完成当前框选。")
        if self.ed.n and not allow_candidate:
            raise ValueError("请先确认、存草稿或清空黄色候选。")
        self.store.assert_current_generation()

    def scope(self, interval=None):
        return make_scope(self.v.cloud, interval if interval is not None else self.v.current_interval,
                          self.v._active_side_mode(), self.v.side_region)

    def _at_scope(self, scope):
        here = self.scope()
        return (all(here[k] == scope[k] for k in ("mode","box","alignment")) and
                np.allclose(here["interval"], scope["interval"], rtol=0, atol=1.e-9))

    def _location(self, scope):
        a,b = scope["interval"]
        return f"{a:.3f} – {b:.3f}   {TITLES[scope['mode']]}"

    def _write(self, text):
        self.store.save(self.v.current_interval)
        self.ed._read_labels()
        self.ed._redraw()
        self.refresh()
        self.status.set(text)
        self.ed.hint.set(text)

    def update_view(self):
        """Count projected points, independent of pixels or 3D decimation."""
        e = self.ed
        key = (id(e.candidate), id(e.part), self.v._bound["side"], self.v._bound["cross"], e.n)
        if self._bounds_key == key:
            return
        self._bounds_key = key
        if not e.n or not e._state_ready():
            self.stats.set(self.summary.get())
            return
        if None in key[2:4]:
            return
        part,mask=e.part,e.candidate
        def compute():
            counts=[0,0]
            for start in range(0,len(mask),262144):
                sl=slice(start,start+262144)
                keep=mask[sl]
                if not keep.any():
                    continue
                h=part["h"][sl][keep]
                for i,axis in enumerate(("s","u")):
                    a,b,c,d=key[2+i]
                    x=part[axis][sl][keep]
                    counts[i]+=int(np.count_nonzero((x<a)|(x>b)|(h<c)|(h>d)))
            return key,counts
        if len(mask)>250000 and "viewstats" in getattr(self.v,"_workers",{}):
            self.v._seq["viewstats"]+=1
            self.stats.set("正在核对视野范围…")
            self.v._workers["viewstats"].put(("viewstats",self.v._seq["viewstats"]),compute)
        else:
            self.receive_stats(*compute())

    def receive_stats(self,key,counts):
        if self._bounds_key==key:
            self.stats.set(f"候选在视野外   侧视 {counts[0]:,}  ·  断面 {counts[1]:,}")

    def fit(self):
        self._ready(True)
        if not self.ed.n:
            raise ValueError("请先选择一组黄色候选。")
        self._fit_ids(self.ed.candidate)
        if getattr(getattr(self.v,"auto",None),"active",None):
            self.v._fit_on_resize={"side","cross"}

    def _fit_ids(self, mask):
        from .viewer import _pixels
        v = self.v
        if not mask.any():
            return
        if v._active_side_mode() == "overview":
            self.ed.set_mode("box")
        for k, axis in (("side","s"),("cross","u")):
            w,h = _pixels(v._canvas[k])
            bounds = fit_bounds(self.ed.part[axis][mask], self.ed.part["h"][mask], w,h, equal=True)
            if k == "side":
                v._remember_side_camera(bounds,w,h)
            else:
                v._bound[k] = bounds
            v._schedule(k,0)

    def save_draft(self):
        self._ready(True)
        if getattr(getattr(self.v,"auto",None),"noise_preview",False):
            raise ValueError("噪点不能存为设施草稿，请应用去噪或跳过。")
        s,e = self.store,self.ed
        if not e.n:
            raise ValueError("请先建立黄色候选。")
        if s.dirty:
            if not messagebox.askyesno("保存已确认标签", "暂存前需先保存已确认的修改。继续？",
                                      parent=self.v.root, default="no"):
                return
            if not e.save():
                return
        self._ready(True)
        s.store_draft(self.scope(), e.class_id(), e.part["id"][e.candidate])
        self._write("草稿已保存。")
        e.clear()
        e.hint.set("已暂存候选，可切段或退出。通过“恢复草稿”继续。")

    def show_drafts(self):
        self.open()
        self.tabs.select(self.draft_tab)

    def _selected(self, draft=False):
        table = self.draft_tree if draft else self.tree
        row = table.selection()
        if len(row)>1:
            raise ValueError("此操作仅限单条记录。多选只用于汇总试标点号。")
        for item in (self.store.drafts if draft else self.store.tasks):
            if row and item["id"] == row[0]:
                return item
        raise ValueError("请先选择一条记录。")

    def load_item(self, draft=False, question=False):
        s = self.store
        t = self._selected(draft)
        scope = t["scope"]
        fresh = scope["alignment"] == self.v.cloud.alignment_hash
        ids = None
        if draft:
            ids = s.read_draft(t)
        elif question:
            if not t.get("doubt") or not fresh:
                raise ValueError("此任务没有可在当前坐标模型恢复的疑问点。")
            ids = s.ids(t["doubt"])
        if self.ed.n or self.ed.rects or self.ed.drag:
            raise ValueError("请先保存或清空当前候选再定位。")
        v = self.v
        interval = scope["interval"] if fresh else relocate(v.cloud, scope["anchor"], scope["interval"])
        mode = scope["mode"] if fresh else "section"
        if not v.set_interval(*interval, example=mode=="example",exact=fresh):
            return
        if mode != "example":
            v.set_side_mode(mode, scope["box"] if fresh else None)
        self.ed.set_class(t["category"])
        self.pending = (v._seq["section"], s, s.revision, s.generation, t, ids, fresh, draft)
        self.status.set("正在定位…" if fresh else "坐标模型已变化，正在投影原锚点。")

    def section_ready(self):
        if self.pending is None:
            return
        seq, s, rev, gen, t, ids, fresh, draft = self.pending
        self.pending = None
        e = self.ed
        if (seq != self.v._seq["section"] or e.store is not s or rev != s.revision
                or gen != s.generation or e.n or e.rects or e.drag):
            self.status.set("加载期间位置或工程有变，本次恢复已取消。")
            return
        if not fresh:
            self.status.set("已定位到原附近。请核查范围，选择“重划范围”。")
            return
        if not self._at_scope(t["scope"]):
            raise ValueError("当前壁带与保存范围不符，请重新定位。")
        if ids is not None:
            if draft:
                s.read_draft(t)
            mask = np.isin(e.part["id"],ids)
            band = e._visible_mask()
            if mask.sum()!=len(ids) or (band is not None and np.any(mask & ~band)):
                raise ValueError("原点号或壁带不一致，恢复已取消。")
            e.clear()
            e.set_mode("box")
            e.set_op("replace")
            e.accept_mask(mask)
            e.set_op("add")
            self._fit_ids(mask)
            self.status.set(f"已恢复 {len(ids):,} 个候选，尚未写入正式标签。")
            if draft:
                self.close_panel()
        else:
            self.status.set("任务已定位，可对照两图和三维检查。")
            if t["kind"] in ("追踪目标","自动预标") and t["points"]:
                self._fit_ids(np.isin(e.part["id"],s.ids(t["points"])))

    def drop_draft(self):
        t = self._selected(True)
        if messagebox.askyesno("移除草稿", "从草稿列表移除此条记录？不影响已确认标签。",
                               default="no", parent=self.window):
            self.store.drafts.remove(t)
            self.store.touch("移除草稿", t["id"])
            self._write("已移除草稿。")

    def new_task(self):
        self._ready()
        t = self.store.create(self.scope(), self.ed.class_id(), self.name.get(), self.operator.get())
        self.focus_id = t["id"]
        self.name.set("")
        self._write("已按当前壁带和类别创建任务，完成标注后点击“送审”。")

    def _require_location(self, task):
        if not self._at_scope(task["scope"]):
            raise ValueError("请先双击任务定位，核对区段和壁带后继续。")

    def _task_ids(self, t):
        self._require_location(t)
        if t["kind"] in ("追踪目标","自动预标"):
            ids = self.store.ids(t["points"])
            allowed = self.ed.part["id"][core_mask(t["scope"], self.ed.part, self.v.cloud)]
            if not np.isin(ids,allowed).all():
                raise ValueError("目标超出任务范围。")
            return ids
        return scoped_ids(t["scope"], self.ed.part, self.v.cloud, self.store, t["category"])

    def act(self, action):
        t, s = self._selected(), self.store
        self._ready(action=="疑问")
        if action == "重划":
            if t["status"]=="通过":
                raise ValueError("请先退回任务。")
            if not messagebox.askyesno("重划为区段任务", "用当前区段与壁带替换范围，重新审查本类全部点？原疑问记录会重置。",
                                       parent=self.window,default="no"):
                return
            t.update(scope=self.scope(),kind="区段",points=None,status="标注中",doubt=None,reason="")
            s.touch("重划范围",t["id"])
        elif action == "退回":
            why = simpledialog.askstring("退回任务","填写退回原因",parent=self.window)
            if why is None:
                return
            s.return_task(t, why)
        elif action == "处理":
            self._require_location(t)
            if not t.get("doubt"):
                raise ValueError("没有待处理的疑问点。")
            if not messagebox.askyesno("解除疑问","确认已检查并处理全部疑问点？",parent=self.window,default="no"):
                return
            s.question(t, [], "")
        elif action == "疑问":
            self._require_location(t)
            e = self.ed
            if not e.n or np.any(e.candidate & ~core_mask(t["scope"], e.part,self.v.cloud)):
                raise ValueError("请先选出任务核心范围内的疑问点。")
            why = simpledialog.askstring("疑问点","填写原因，例如接缝遮挡",parent=self.window)
            if not why:
                return
            ids = e.part["id"][e.candidate]
            if t["doubt"]:
                ids = np.union1d(ids,s.ids(t["doubt"]))
                why = t["reason"]+" / "+why
            s.question(t,ids,why)
        else:
            ids = self._task_ids(t)
            if action == "送审":
                if not len(ids) and not messagebox.askyesno("已查无目标",
                        f"确认此范围已检查，未发现{LABEL_NAMES[t['category']]}？",parent=self.window,default="no"):
                    return
                s.submit(t, ids, allow_empty=True)
            elif action == "通过":
                if not self.reviewer.get().strip():
                    reviewer=simpledialog.askstring("填写复核员","输入本次复核人的姓名。",parent=self.window)
                    if not reviewer or not reviewer.strip():
                        return
                    self.reviewer.set(reviewer.strip())
                if not messagebox.askyesno("确认审核", f"确认已核对「{t['name']}」的 {len(ids):,} 个点？\n"
                                          f"{LABEL_NAMES[t['category']]}   ·   {self._location(t['scope'])}\n"
                                          f"复核员 {self.reviewer.get().strip()}。通过后点号锁定，退回才可改类。",
                                          parent=self.window,default="no"):
                    return
                self._ready()
                if self.store is not s or self._selected() is not t:
                    raise ValueError("当前任务已更换，请重新复核。")
                s.approve(t,self._task_ids(t),self.reviewer.get())
        self._write(f"任务已保存 · {t['name']} · {t['status']}")
        if action == "疑问":
            self.ed.clear()

    def track(self):
        self._ready(True)
        if getattr(getattr(self.v,"auto",None),"noise_preview",False):
            raise ValueError("噪点不能作为管线种子，先处理噪点。")
        self.v.tracking.open()

    def commit_track(self, ids, intervals, per_segment_ids=None, *, decisions=None):
        self._ready(True)
        s = self.store
        if not intervals or len(intervals)>6 or not per_segment_ids or len(per_segment_ids)!=len(intervals):
            raise ValueError("需要每个已接受区段的原始点号。")
        groups = [np.unique(g) for g in per_segment_ids]
        combined = np.concatenate(groups)
        if not len(combined) or not np.array_equal(np.sort(combined), np.unique(ids)):
            raise ValueError("追踪结果有重复或缺失点。")
        if not self.operator.get().strip():
            raise ValueError("请在任务面板填写标注员。")
        allowed = (s.get(combined)==0) & ~s.locked(combined)
        fresh = combined[allowed]
        if not len(fresh):
            raise ValueError("没有可补的未标点。")
        with s.addition_batch(fresh):
            additions = [(bounds, np.intersect1d(group,fresh,assume_unique=True))
                         for group,bounds in zip(groups,intervals)]
            spans = [bounds for bounds, new in additions if len(new)]
            span = (min(a for a,_ in spans), max(b for _,b in spans))
            n = s.assign(fresh,1,interval=span,segments=spans)
            if decisions:
                s.touch("追踪批次", decisions=decisions, operator=self.operator.get(),
                        added=n, skipped_existing=len(combined)-n, seed=self.scope())
            for idx,(bounds,new) in enumerate(additions,1):
                if len(new):
                    t = s.create(self.scope(bounds), 1, f"追踪 {bounds[0]:.3f} · {idx}",
                                 self.operator.get(), exact_ids=new)
                    focus_id = t["id"]
            s.save(self.v.current_interval)
        self.focus_id = focus_id
        self.ed._read_labels()
        self.ed.clear()
        self.refresh()
        self.ed.hint.set(f"已补 {n:,} 点并保存，追踪任务待复核。整批可撤销。")
        return n

    def open(self):
        self.store.assert_current_generation()
        if self.window is not None:
            self.window.deiconify()
            self.window.lift()
            self.tabs.select(self.task_tab)
            return
        w = self.window = tk.Toplevel(self.v.root)
        w.title("任务与复核  ·  "+self.v.source.name)
        w.minsize(820, 525)
        w.geometry(f"{max(820,min(990,w.winfo_screenwidth()-50))}x{max(525,min(635,w.winfo_screenheight()-85))}")
        w.protocol("WM_DELETE_WINDOW", self.close_panel)
        w.configure(bg=_PAGE)
        w.bind("<Control-f>", self._find)
        style = ttk.Style(w)
        style.configure("Review.TFrame",background="white")
        style.configure("Review.Treeview",font=(_FONT,9),background="white",
                        fieldbackground="white",foreground=_INK,rowheight=max(26,round(w.winfo_fpixels("21p"))))
        style.configure("Review.Treeview.Heading",font=(_FONT,9,"bold"))
        style.map("Review.Treeview",background=[("selected","#d3f1eb")],
                  foreground=[("selected","#075a53")])
        bar = tk.Frame(w,bg="white",padx=15,pady=10)
        bar.pack(fill="x")
        tk.Label(bar,text="任务与复核",font=(_FONT,13,"bold"),bg="white",fg=_INK).pack(side="left")
        tk.Label(bar,textvariable=self.summary,bg="#e3f6f2",fg=_TEAL,font=(_FONT,9,"bold"),
                 padx=10,pady=4).pack(side="right")
        tk.Label(bar,text=self.v.source.name,bg="white",fg=_MUTED,font=(_FONT,9),
                 anchor="w",width=1).pack(side="left",fill="x",expand=True,padx=16)
        self.name = tk.StringVar(w)
        self._state_filter = tk.StringVar(w, _ALL_STATES)
        self._class_filter = tk.StringVar(w, _ALL_CLASSES)
        self._search = tk.StringVar(w)
        self._filter_summary = tk.StringVar(w)
        self._draft_hint = tk.StringVar(w)
        self._tip = tk.StringVar(w)
        self._delivery = tk.StringVar(w)
        self._visible = {}
        self._draft_states = {}
        self._commands = {}
        self._menus = {}

        def button(parent, caption, fn, *, primary=False, right=False):
            b = ttk.Button(parent, text=caption, width=-3, command=lambda:self.run(fn),
                           style="Main.TButton" if primary else "TButton")
            b.pack(side="right" if right else "left",padx=(5,0) if right else (0,5))
            return b

        def menu(parent, caption, entries):
            b = ttk.Menubutton(parent,text=caption)
            m = tk.Menu(b,tearoff=0,font=(_FONT,9))
            b.configure(menu=m)
            for key,text,fn in entries:
                m.add_command(label=text,command=lambda f=fn:self.run(f))
                self._menus[key] = m,m.index("end")
            b.pack(side="left",padx=(0,5))
            return b

        # Keep the project-wide publication area separate from the selected rows.
        release = tk.Frame(w,bg="white",padx=14,pady=9)
        release.pack(side="bottom",fill="x")
        self.publish_button = button(release,"发布已审任务",self.release,right=True)
        self.cancel_button = button(release,"取消发布",self.stop_release,right=True)
        self.open_button = button(release,"打开发布目录",self.show_final,right=True)
        tk.Label(release,textvariable=self._delivery,bg="white",fg=_INK,font=(_FONT,9,"bold"),
                 anchor="w",width=1).pack(side="left",fill="x",expand=True)
        tk.Label(w,textvariable=self.status,bg=_PAGE,fg=_MUTED,font=(_FONT,9),
                 anchor="w",width=1).pack(side="bottom",fill="x",padx=15,pady=(6,8))

        info = tk.Frame(w,bg=_PAGE)
        info.pack(fill="x",padx=15,pady=(10,9))
        button(info,"按当前段建任务",self.new_task,right=True)
        for label,var in (("标注员",self.operator),("复核员",self.reviewer),("新任务名",self.name)):
            tk.Label(info,text=label,bg=_PAGE,fg=_MUTED,font=(_FONT,9)).pack(side="left")
            entry=ttk.Entry(info,textvariable=var,width=12)
            entry.pack(side="left",fill="x",expand=True,padx=(5,12))
        self.tabs = ttk.Notebook(w)
        self.tabs.pack(fill="both",expand=True,padx=14)
        self.task_tab = ttk.Frame(self.tabs,style="Review.TFrame",padding=(10,8))
        self.draft_tab = ttk.Frame(self.tabs,style="Review.TFrame",padding=(10,8))
        self.tabs.add(self.task_tab,text="  任务清单  ")
        self.tabs.add(self.draft_tab,text="  暂存的候选  ")

        filters = tk.Frame(self.task_tab,bg="white")
        filters.pack(fill="x",pady=(0,8))
        for var,options in ((self._state_filter,(_ALL_STATES,*STATES,_DOUBT)),
                            (self._class_filter,(_ALL_CLASSES,*LABEL_NAMES[1:]))):
            cb = ttk.Combobox(filters,textvariable=var,values=options,width=9,state="readonly")
            cb.pack(side="left",padx=(0,6))
            cb.bind("<<ComboboxSelected>>",lambda _:self._filter_tasks())
        tk.Label(filters,text="任务名或人员",bg="white",fg=_MUTED,font=(_FONT,9)).pack(side="left",padx=(5,3))
        self._query = ttk.Entry(filters,textvariable=self._search,width=15)
        self._query.pack(side="left",padx=(0,5))
        self._query.bind("<Escape>",lambda _:self._reset_filters())
        self._query.bind("<Return>",lambda _:self._focus_results())
        self._search.trace_add("write",lambda *_:self._filter_tasks())
        button(filters,"重置",self._reset_filters)
        self._next_button = button(filters,"下一条待审",self._next_review,right=True)
        tk.Label(filters,textvariable=self._filter_summary,bg="white",fg=_MUTED,
                 font=(_FONT,9),anchor="e",width=1).pack(side="right",fill="x",expand=True,padx=(3,6))
        tk.Label(self.draft_tab,text="双击或按 Enter 恢复草稿。已隔离的草稿仍可导出试标点号。",
                 bg="white",fg=_MUTED,font=(_FONT,9)).pack(anchor="w",pady=(2,9))
        for tab,draft in ((self.task_tab,False),(self.draft_tab,True)):
            row=tk.Frame(tab,bg="white")
            row.pack(side="bottom",fill="x",pady=(6,0))
            tk.Label(tab,textvariable=self._draft_hint if draft else self.detail,bg="white",fg=_MUTED,
                     anchor="w",font=(_FONT,9),width=1).pack(side="bottom",fill="x",pady=(3,0))
            if not draft:
                tk.Label(tab,textvariable=self._tip,bg="white",fg=_TEAL,font=(_FONT,9,"bold"),
                         anchor="w",width=1).pack(side="bottom",fill="x",pady=(8,0))
            table=tk.Frame(tab,bg="white")
            table.pack(fill="both",expand=True)
            cols=("保存时间" if draft else "任务名","类别","沿程与壁带","点数","状态","基准版本" if draft else "类型")
            tree=ttk.Treeview(table,columns=cols,show="headings",height=4,style="Review.Treeview",
                              selectmode="browse" if draft else "extended")
            scroll=ttk.Scrollbar(table,orient="vertical",command=tree.yview)
            tree.configure(yscrollcommand=scroll.set)
            scroll.pack(side="right",fill="y")
            tree.pack(fill="both",expand=True)
            for col,size in zip(cols,[160,62,215,85,85,92]):
                tree.heading(col,text=col,anchor="w")
                tree.column(col,width=size,minwidth=44,anchor="w")
            tree.tag_configure("通过",foreground="#087568")
            tree.tag_configure("待复核",foreground="#1755a0")
            tree.tag_configure("退回",foreground="#ad461d")
            tree.tag_configure("已隔离",foreground="#798797")
            tree.tag_configure("stripe",background="#f6f9fb")
            tree.bind("<Double-Button-1>",lambda ev,d=draft:self._activate(d,ev))
            tree.bind("<Return>",lambda _,d=draft:self._activate(d))
            if draft:
                self.draft_tree=tree
                tree.bind("<<TreeviewSelect>>",self._describe_draft)
                self._restore_button = button(row,"恢复所选草稿",lambda:self.load_item(True),primary=True)
                self._trial_button = button(row,"导出试标点号",lambda:self.trial_ids(True))
                self._drop_button = button(row,"移除草稿…",self.drop_draft,right=True)
            else:
                self.tree=tree
                tree.bind("<<TreeviewSelect>>",self._describe)
                self._commands["定位"] = button(row,"定位任务",self.load_item)
                self._commands["送审"] = button(row,"送审",lambda:self.act("送审"))
                self._commands["通过"] = button(row,"通过并锁定",lambda:self.act("通过"),primary=True)
                self._commands["退回"] = button(row,"退回…",lambda:self.act("退回"))
                self._commands["疑问"] = menu(row,"疑问处理",(
                    ("疑问","登记疑问…",lambda:self.act("疑问")),
                    ("查找","找疑问点",lambda:self.load_item(question=True)),
                    ("处理","解除疑问…",lambda:self.act("处理"))))
                menu(row,"更多操作",(
                    ("重划","重划范围…",lambda:self.act("重划")),
                    ("试标","导出试标点号…",lambda:self.trial_ids(False)),
                    ("导入","从 V2 导入…",self.import_old)))
        if self.worker is None:
            self.status.set(str(self.final) if self.final else "任务操作会一并保存已确认标签。按 Ctrl+F 查找任务，按住 Ctrl 可多选导出试标点号。")
        self.refresh()

    def close_panel(self):
        if self.window is not None:
            self.window.destroy()
            self.window=self.tree=None

    def _find(self,_=None):
        self.tabs.select(self.task_tab)
        self._query.focus_set()
        self._query.select_range(0,"end")
        return "break"

    def _focus_results(self):
        if self._visible:
            if not self.tree.selection():
                first=next(iter(self._visible))
                self.tree.selection_set(first)
                self.tree.focus(first)
                self.tree.see(first)
            self.tree.focus_set()
        return "break"

    def _reset_filters(self):
        self._class_filter.set(_ALL_CLASSES)
        self._state_filter.set(_ALL_STATES)
        self._search.set("")

    def _activate(self, draft, event=None):
        if event is not None:
            tree=self.draft_tree if draft else self.tree
            if not tree.identify_row(event.y) or tree.identify_region(event.x,event.y)!="cell":
                return "break"
        self.run(lambda:self.load_item(draft))
        return "break"

    def _next_review(self):
        selected=self.tree.selection()
        current=selected[0] if len(selected)==1 else None
        next_id=_next_pending(list(self._visible.values()),current)
        if next_id is None:
            self.status.set("当前筛选内没有待复核任务。")
            return
        if self.ed.n or self.ed.rects or self.ed.drag:
            raise ValueError("请先处理当前的黄色候选或未完成的框选。")
        self.tree.selection_set(next_id)
        self.tree.focus(next_id)
        self.tree.see(next_id)
        self.load_item()

    def _describe_draft(self,_=None):
        if self.window is None or self.ed.store is None:
            return
        sel=self.draft_tree.selection()
        state=self._draft_states.get(sel[0]) if sel else None
        self._restore_button.state(["!disabled" if state=="草稿" else "disabled"])
        for button in (self._trial_button,self._drop_button):
            button.state(["!disabled" if state else "disabled"])
        self._draft_hint.set("坐标或已存标签已变，此条已隔离。可保留作记录。" if state=="已隔离" else
                             "恢复后会回到主窗，可继续修边。恢复不会直接写入标签。" if state else
                             "当前没有草稿。在主窗口选点后按 Ctrl+Shift+S 暂存。")

    def _describe(self,_=None):
        if self.window is None or self.ed.store is None:
            return
        selected=[self._visible[k] for k in self.tree.selection() if k in self._visible]
        enabled=_actions(selected)
        for action,button in self._commands.items():
            button.state(["!disabled" if action in enabled else "disabled"])
        for action,(menu,i) in self._menus.items():
            if action!="导入":
                menu.entryconfigure(i,state="normal" if action in enabled else "disabled")
        if len(selected)>1:
            self._tip.set("已选 %d 条任务。可在“更多操作”中导出同一类别、同一实物的试标点号。" % len(selected))
            self.detail.set("多选不支持批量审核。请选择一条任务进行复核。")
            return
        if not selected:
            self._tip.set("选择任务查看范围与复核进度。" if self._visible else
                          "没有符合条件的任务，请重置筛选。" if self.ed.store.tasks else
                          "在主窗选择区段和类别，点击“按当前段建任务”。")
            self.detail.set("双击或按 Enter 定位后，在主窗核对点云。")
            return
        t=selected[0]
        doubt=(t["doubt"] or {}).get("count",0)
        if t["scope"]["alignment"]!=self.ed.store.book["alignment"]:
            tip="坐标已变化。定位核对后，在“更多操作”中重划范围。"
        elif doubt:
            tip="此任务还有疑问。在“疑问处理”中找到疑问点，检查后再解除。"
        elif t["status"]=="通过":
            tip="已审点已锁定。如需修改请先退回。"
        elif t["status"]=="待复核":
            tip="双击或按 Enter 定位，核对后点“通过并锁定”。"
        else:
            tip="双击或按 Enter 定位，完成标注后点“送审”。"
        self._tip.set(tip)
        self.detail.set(f"标注 {t['operator']}  ·  复核 {t['reviewer'] or '待定'}  ·  疑问 {doubt:,} 点"
                        + ("  ·  已查无目标" if t.get("empty") else "")
                        + ("  ·  "+t["reason"] if t.get("reason") else ""))

    def _filter_tasks(self):
        if self.window is None or self.ed.store is None:
            return
        status=self._state_filter.get()
        category=self._class_filter.get()
        phrase=self._search.get().strip().casefold()
        sel=self.tree.selection()
        self._visible={t["id"]:t for t in self.ed.store.tasks if _task_matches(t,status,category,phrase)}
        self.tree.delete(*self.tree.get_children())
        for i,(key,t) in enumerate(self._visible.items()):
            state=t["status"]
            self.tree.insert("", "end", iid=key, tags=(state,"stripe") if i%2 else (state,), values=(
                t["name"],LABEL_NAMES[t["category"]],self._location(t["scope"]),
                f"{t['points']['count']:,}" if t["points"] else "—",state,t["kind"]))
        keep=[k for k in sel if k in self._visible]
        if self.focus_id in self._visible:
            keep=[self.focus_id]
        if not keep and self._visible and not sel:
            keep=[next(reversed(self._visible))]
        if keep:
            self.tree.selection_set(*keep)
            self.tree.focus(keep[0])
            self.tree.see(keep[0])
        pending=sum(t["status"]=="待复核" for t in self._visible.values())
        self._filter_summary.set(f"{len(self._visible)} 条  ·  待审 {pending}")
        self._next_button.state(["!disabled" if pending else "disabled"])
        self._describe()

    def refresh(self):
        s=self.ed.store
        if s is None:
            return
        n=sum(t["status"]=="通过" for t in s.tasks)
        self.summary.set(f"已审 {n}/{len(s.tasks)}   ·   草稿 {len(s.drafts)}")
        if not self.ed.n:
            self._bounds_key=None
        self.update_view()
        if self.window is None:
            return
        focused=next((t for t in s.tasks if t["id"]==self.focus_id),None) if self.focus_id else None
        if focused and not _task_matches(focused,self._state_filter.get(),self._class_filter.get(),
                                         self._search.get().strip().casefold()):
            self._reset_filters()
        else:
            self._filter_tasks()
        self.focus_id=None
        keep=self.draft_tree.selection()
        self.draft_tree.delete(*self.draft_tree.get_children())
        self._draft_states={}
        for i,t in enumerate(s.drafts):
            stale=(t["scope"]["alignment"]!=s.book["alignment"] or
                   t["payload"]!=(s._loaded_meta or {}).get("payload_sha256"))
            state="已隔离" if stale else "草稿"
            self._draft_states[t["id"]]=state
            self.draft_tree.insert("","end",iid=t["id"],tags=(state,"stripe") if i%2 else (state,),values=(
                t["created"][:19].replace("T"," "), LABEL_NAMES[t["category"]],self._location(t["scope"]),
                f"{t['points']['count']:,}",state,(t.get("base") or "初始")[:8]))
        if s.drafts:
            selected=keep[0] if keep and self.draft_tree.exists(keep[0]) else s.drafts[-1]["id"]
            self.draft_tree.selection_set(selected)
            self.draft_tree.focus(selected)
            self.draft_tree.see(selected)
        self._describe_draft()
        self._delivery.set(f"正式发布    全工程已通过 {n} 条任务，筛选不影响发布范围。")
        self.publish_button.state(["!disabled" if n and not self.worker else "disabled"])
        self.cancel_button.state(["!disabled" if self.worker else "disabled"])
        self.open_button.state(["!disabled" if self.final else "disabled"])

    def import_old(self):
        self._ready()
        if not messagebox.askyesno("导入同源标签","从 V2 的默认工程只读导入此 PTS 的已保存标签？仅可用于全新的 V5 工程。",
                                   parent=self.window,default="no"):
            return
        self._ready()
        n=import_legacy(Path(__file__).resolve().parents[2]/"V2"/"projects", self.store)
        self.ed._read_labels()
        self.ed._redraw()
        self.refresh()
        if self.store.interval:
            self.v.set_interval(*self.store.interval)
        self.status.set(f"已核对导入 {n:,} 个分类点，尚未审核。")

    def trial_ids(self, draft):
        """Export one frozen set, never mixed with the reviewed delivery package."""
        s = self.store
        s.check_current()
        keys = set(self.tree.selection()) if not draft and getattr(self,"tree",None) else set()
        tasks = [t for t in s.tasks if t["id"] in keys] if keys else [self._selected(draft)]
        if not tasks or any(not t.get("points") or (not draft and t["status"] not in ("通过","待复核")) for t in tasks):
            raise ValueError("请选择一份草稿，或先完成所选任务的送审。")
        if len({t["category"] for t in tasks})>1:
            raise ValueError("只允许合并同一类别的试标点号。")
        if len(tasks)>1 and not messagebox.askyesno("合并试标点号",
                f"确认所选 {len(tasks)} 条记录属于同一试标目标？将按原点号去重。",default="no",parent=self.window):
            return
        ids = np.unique(np.concatenate([s.ids(t["points"]) for t in tasks]))
        kind = "draft" if draft else ("approved" if all(t["status"]=="通过" for t in tasks) else "pending")
        dest = filedialog.asksaveasfilename(parent=self.window, title="仅导出试标点号，请选用新文件名",
            initialfile=f"试标_{kind}_{tasks[0]['id'][:8]}.csv",defaultextension=".csv",
            filetypes=[("CSV","*.csv")])
        if not dest:
            return
        s.assert_current_generation()
        with Path(dest).open("x",encoding="utf-8-sig",newline="") as f:
            out=csv.writer(f)
            out.writerow(("point_id","source_sha256","status"))
            out.writerows((int(i),s.fingerprint,kind) for i in ids)
        self.status.set(f"已导出 {len(ids):,} 个试标点号。{dest}")

    def release(self):
        if self.worker:
            return
        self._ready()
        s=self.store
        if s.dirty or not s.generation:
            raise ValueError("请先保存，正式发布只读取已保存版本。")
        n=sum(t["status"]=="通过" for t in s.tasks)
        if not n:
            raise ValueError("尚无已通过任务。")
        gen=s.generation
        if not messagebox.askyesno("范围确认",f"仅发布已通过的 {n}/{len(s.tasks)} 个任务？\n待审、退回、草稿和未纳入任务的点不会单独发布。",
                                   parent=self.window, default="no"):
            return
        self._ready()
        if self.store is not s or s.generation!=gen or s.dirty:
            raise ValueError("确认期间版本已改变。")
        args=(self.v.source,self.v.annotation_root,self.v.cloud,gen,self.v.export_root/"已复核")
        self.stop = threading.Event()
        self.events = queue.Queue()
        self.worker=threading.Thread(target=_publisher,args=(self.events,self.stop,args),daemon=False)
        self.worker.start()
        self.refresh()

    def stop_release(self):
        self.stop.set()

    def show_final(self):
        if self.final:
            os.startfile(str(self.final))

    def poll(self):
        while self.worker:
            try:
                kind, data = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                self.status.set(data)
            else:
                self.worker=None
                if kind=="done":
                    self.final=data
                    self.status.set("已生成已审交付包  "+str(data))
                else:
                    self.status.set("未发布  "+data)
                self.ed.hint.set(self.status.get())
                self.refresh()
