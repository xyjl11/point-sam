"""Full-resolution selection and label editing in the two existing Tk canvases."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk, messagebox
from weakref import ref

import numpy as np

from .annotations import FACILITY_IDS, LABEL_NAMES
from .selection import (CLASS_COLORS, SELECTION_COLOR, CONFLICT_COLOR, circle_mask, rectangle_mask,
                        combine_masks, selected_ids, overlay_ppm)


TOOLS = {"browse":"浏览定位", "pipe":"沿段圈管线", "box":"双图框选"}
OPS = {"replace":"替换", "add":"加点", "subtract":"减点"}
CLASSES = {0:"未标（清除）", **{i:LABEL_NAMES[i] for i in FACILITY_IDS}}


class _PackedMask:
    """Pack transient history, retaining object identity for pinned comparisons."""
    def __init__(self, mask):
        self.original = ref(mask)
        self.size = mask.size
        self.bits = np.packbits(mask)
        self.nbytes = self.bits.nbytes

    def restore(self):
        mask = self.original()
        return mask if mask is not None else np.unpackbits(self.bits, count=self.size).view(bool)


def _pack(mask):
    return _PackedMask(mask) if mask is not None and mask.size >= 1 << 20 else mask


def _restore(mask):
    return mask.restore() if isinstance(mask, _PackedMask) else mask


class Editor:
    def __init__(self, viewer, parent, project_root):
        self.v, self.root = viewer, project_root
        self.store = self.part = self.labels = self.candidate = None
        self.drag = None
        self.rects = {}
        self.history = []
        self._future = []
        self._comparison = None
        self._baseline = None
        self._dialog = None
        self.n = 0
        self.mode = "browse"
        self.store_error = ""
        self.mode_var = tk.StringVar(parent, value=TOOLS["browse"])
        self.op_var = tk.StringVar(parent, value=OPS["replace"])
        self.category_var = tk.StringVar(parent, value=CLASSES[1])
        self.hint = tk.StringVar(parent, value="等待打开全密度点云")
        self.stats = tk.StringVar(parent, value="待选 0 点")
        self.paint_bounds = {}
        self.summary = tk.StringVar(parent)
        viewer.desk.mount_editor(self)
        self.refresh()

    def tool(self): return next(k for k,v in TOOLS.items() if v==self.mode_var.get())
    def operation(self): return next(k for k,v in OPS.items() if v==self.op_var.get())
    def class_id(self): return next(k for k,v in CLASSES.items() if v==self.category_var.get())
    def set_class(self,k):
        self.category_var.set(CLASSES[k])
        if self.n:
            self._redraw()
        else:
            self.refresh()

    def set_mode(self, mode):
        if mode not in TOOLS: raise ValueError(mode)
        previous=self.mode
        self.mode=mode
        self.mode_var.set(TOOLS[mode])
        self._forget_gesture()
        if mode=="pipe" and previous!="pipe": self.set_class(1)
        if (previous=="browse")!=(mode=="browse"):
            # A wall detail shows the same physical area in browse and edit.
            # Keep its framing so a user can inspect, zoom and then label it.
            if getattr(self.v,"side_mode","overview")=="overview" and not getattr(self.v,"_example",False):
                self.v._side_camera=None
                self.v._bound["side"]=self.v._base["side"]=None
            self.paint_bounds.pop("side",None)
            if self.v.cloud is not None:
                self.v._schedule("side",0)
        self.sync_hints()
        self.instructions()

    def sync_hints(self):
        if not hasattr(self.v,"cross_hint"): return
        if self.mode=="browse":
            from .viewer import SIDE_HINT
            self.v.side_hint.set("局部侧视 · 仅显示示例所在的窄侧壁带" if self.v._example else SIDE_HINT)
            self.v.cross_hint.set("横纵等比；滚轮放大局部，拖动平移")
        else:
            self.v.side_hint.set(("示例侧壁" if self.v._example else "当前区段")
                                 +" · 在此与横断面分别框选；“全段”返回浏览")
            self.v.cross_hint.set("拖动选点；滚轮缩放，按住鼠标右键可平移。")
        if hasattr(self.v,"cross_canvas"):
            self.v.cross_canvas.configure(cursor="fleur" if self.mode=="browse" else "crosshair")
        if hasattr(self.v,"sync_side_hints"):
            self.v.sync_side_hints()

    def set_op(self, operation):
        self.op_var.set(OPS[operation])
        self._forget_gesture()
        self.instructions()

    def instructions(self):
        if self.store_error: msg=self.store_error
        elif not self.store: msg="全密度点云就绪后可开始标注"
        elif self.mode=="pipe": msg="在横断面从管心拖到外缘，黄色为候选。"
        elif self.mode=="box": msg="侧视和断面各画一框，取两个框的交集。"
        else: msg="选择“圈管线”或“双图框选”开始，浏览模式可移动区段。"
        if (not self.store_error and self.store is not None and self.mode in ("pipe","box")
                and (getattr(self.v,"_example",False) or getattr(self.v,"side_mode",None) in ("left","right","custom"))):
            msg+=" 选点仅限当前侧壁范围。"
        self.hint.set(msg)
        self.refresh()

    def _selection_counts(self):
        """Cache display statistics only. Commit and history recheck the live locks."""
        rows = self.part["id"]
        revision = (id(self.store), self.store.revision, self.store.generation, self.n,
                    getattr(self.store, "lock_token", None), getattr(getattr(self.v, "workflow", None), "locked", None))
        cache = getattr(self, "_selection_cache", None)
        if cache and cache[0]() is self.candidate and cache[1]() is rows and cache[2] == revision:
            return cache[3]
        ids = rows[self.candidate]
        if getattr(self,"_labels_key",None)==(id(self.store),id(self.part),self.store.revision):
            labels=self.labels[self.candidate] if self.labels is not None else None
        else:
            labels=self.store.get(ids)
        locked = self._locked(ids)
        protected = int(np.count_nonzero(locked))
        if labels is None:
            counts=(len(ids)-protected,)+(0,)*(len(LABEL_NAMES)-1)
        else:
            if protected:
                labels = labels[~locked]
            counts = tuple(int(np.count_nonzero(labels == k)) for k in range(len(LABEL_NAMES)))
        result = counts, protected
        self._selection_cache = ref(self.candidate), ref(rows), revision, result
        return result

    def refresh(self):
        dirty=self.store is not None and self.store.dirty
        self.stats.set(f"{'● 未保存  ·  ' if dirty else ''}待选 {self.n:,} 点")
        gesture=self._drawing()
        ready=self._state_ready() and self.n and not gesture
        future=getattr(self, "_future", [])
        in_selection=self.candidate is not None or self.history or future
        can_undo=bool(gesture or self.history or not in_selection and self.store is not None and self.store.can_undo)
        for btn,ok in ((self.commit_button,ready),
                       (self.clear_button,gesture or in_selection),
                       (self.undo_button,can_undo), (self.save_button,self.store is not None)):
            btn.state(["!disabled" if ok else "disabled"])
        if hasattr(self, "summary"):
            active=getattr(getattr(self.v,"auto",None),"active",None)
            noise=active is not None and active["category"]==0
            self.commit_button.configure(text="噪点预览" if noise else "确认清除" if self.class_id()==0 else "只补未标")
            if active is not None and (noise or self.class_id()!=active["category"]):
                self.commit_button.state(["disabled"])
            self.replace_button.state(["!disabled" if ready and self.class_id()!=0 and active is None else "disabled"])
            redo=not gesture and (future or not in_selection and self.store is not None and self.store.can_redo)
            self.redo_button.state(["!disabled" if redo else "disabled"])
            summary=""
            if self.n and self._state_ready():
                try:
                    counts, protected = self._selection_counts()
                    blank = counts[0]
                    same = counts[self.class_id()] if self.class_id() else 0
                    other = self.n - blank - same - protected
                    summary=(f"疑似噪点 {blank:,}  保护 {self.n-blank:,}" if noise else
                             f"未标 {blank:,}  同类 {same:,}  {'待清' if not self.class_id() else '异类'} {other:,}  锁定 {protected:,}")
                except (ValueError,RuntimeError,OSError) as exc:
                    summary=f"复核锁不可用 · {exc}"
                    self.commit_button.state(["disabled"])
                    self.replace_button.state(["disabled"])
            self.summary.set(summary)
        if hasattr(self,"exporter"):
            self.exporter.refresh()
        sync=getattr(self.v,"_sync_scene3d",None)
        if sync is not None:
            sync()

    def _forget_gesture(self):
        self.drag=None
        self.rects={}
        for cv in getattr(self.v,"_canvas",{}).values():
            cv.delete("selection-shape")

    def reset_section(self):
        if hasattr(self.v,"auto"):
            self.v.auto.detach()
        self._forget_gesture()
        self._reset_comparison()
        self.part=self.labels=self.candidate=None
        self.n=0; self.history=[]; self._future=[]; self.paint_bounds={}
        self.instructions()

    def reset_source(self):
        self.store=None; self.store_error=""
        self.mode="browse"; self.mode_var.set(TOOLS["browse"]); self.op_var.set(OPS["replace"])
        self.reset_section()
        self.sync_hints()

    def attach(self,cloud,store=None):
        """Accept a store verified by the open worker, retaining the sync path."""
        from .review import ReviewStore
        try:
            if isinstance(store, Exception):
                raise ValueError(str(store) or type(store).__name__) from store
            if store is None:
                store=ReviewStore(self.root,cloud.fingerprint,cloud.count)
            if store.fingerprint != cloud.fingerprint or store.count != cloud.count:
                raise ValueError("标注工程与当前点云不匹配。")
            self.store=store
            self.store_error=""
        except (OSError,ValueError,RuntimeError,MemoryError) as exc:
            self.store_error=f"无法载入标注，本次仅可浏览：{str(exc) or type(exc).__name__}"
            self.store=None
        self.instructions()
        return self.store.interval if self.store is not None else None

    def full_section(self,part,snapshot=None):
        self.part=part
        if (snapshot is not None and snapshot[0] is self.store and
                self.store.revision==snapshot[1]):
            self.labels=snapshot[2]
            self._labels_key=(id(self.store),id(part),snapshot[1])
        else:
            self._read_labels()
        self.refresh()

    def _read_labels(self):
        labels=self.store.get(self.part["id"]) if self.store is not None and self.part is not None else None
        self.labels=labels if labels is not None and np.any(labels) else None
        self._labels_key=(id(self.store),id(self.part),self.store.revision) if self.store is not None else None

    def _state_ready(self):
        return (self.store is not None and self.v.cloud is not None and not self.v.cloud.is_preview
                and self.part is not None and self.part is self.v.current_section
                and self.v.cross_detail=="full" and bool(len(self.part["id"])))

    def _drawing(self):
        return self.drag is not None or bool(self.rects) or getattr(self.v, "_picking_band", False)

    def allow_leave(self):
        if (self.n or self.rects) and not messagebox.askyesno(
                "放弃当前候选？","当前区段尚有未确认的选区。放弃它并切换区段？\n要保留候选，请先选“否”并点“存草稿”。",parent=self.v.root, default="no"):
            return False
        return True

    def before_side_change(self):
        """Guard a visibility change without touching committed labels or their undo."""
        if (self.n or self.rects) and not messagebox.askyesno(
                "切换侧视范围？","放弃选区并切换侧视范围？已确认的标签会保留。\n要保留候选，请先选“否”并点“存草稿”。",
                parent=self.v.root, default="no"):
            return False
        if hasattr(self.v,"auto"):
            self.v.auto.detach()
        self._forget_gesture()
        self._reset_comparison()
        self.candidate=None; self.n=0; self.history=[]; self._future=[]
        self.paint_bounds.clear()
        self._redraw()
        return True

    def allow_close(self):
        if self.store is not None and self.store.dirty:
            text="有未保存的分类修改。是否保存后继续？"
            if self.n or self.rects: text+="\n尚未确认的选区将被放弃。要保留候选，请先取消并点“存草稿”。"
            answer=messagebox.askyesnocancel("保存标注？",text,parent=self.v.root)
            return answer is not None and (not answer or self.save())
        if self.n or self.rects:
            return messagebox.askyesno("放弃当前候选？","当前选区尚未确认。放弃选区并继续？\n要保留候选，请先选“否”并点“存草稿”。",parent=self.v.root,default="no")
        return True

    def _redraw(self):
        if self.v.cloud is not None:
            self.v._schedule("side",0); self.v._schedule("cross",0)
        self.refresh()

    def clear(self):
        if hasattr(self.v,"auto"):
            self.v.auto.detach()
        self._forget_gesture()
        self._reset_comparison()
        self.candidate=None; self.n=0; self.history=[]; self._future=[]
        self._redraw()
        self.instructions()

    def _visible_mask(self):
        """Use exactly the wall band drawn by the active side view, never pixel IDs."""
        if hasattr(self.v,"view_side_mask"):
            mask=self.v.view_side_mask(self.part)
        elif getattr(self.v,"_example",False):
            # Support the original, survey-defined neighbour-pipe example.
            from .viewer import _side_wall_mask
            mask=_side_wall_mask(self.part)
        else:
            return None
        if mask is None: return None
        a=np.asarray(mask)
        if a.dtype!=np.bool_ or a.shape!=self.part["id"].shape:
            raise ValueError("侧视范围与当前区段不一致，请重新定位。")
        return a

    def accept_mask(self, incoming):
        visible=self._visible_mask()
        if visible is not None:
            incoming=incoming & visible
        previous=self.candidate
        new=combine_masks(previous,incoming,self.operation())
        if previous is not None and np.array_equal(previous,new):
            self.hint.set("选区没有变化，可调整范围或更换加减方式。"); return
        if previous is None and not np.any(new):
            self.hint.set("未选中点，请调整范围后重试。"); return
        self._remember_selection(previous)
        self.candidate=new
        self.n=int(np.count_nonzero(new))
        self.hint.set("黄色为候选。默认只补未标。要覆盖其他类别，请点“改类…”。")
        self._redraw()

    def _remember_selection(self, previous):
        self._future=[]
        self.history.append(_pack(previous))
        # Keep transient undo bounded on very large dense sections.
        while len(self.history)>1 and (len(self.history)>8 or sum(a.nbytes for a in self.history if a is not None)>32_000_000):
            self.history.pop(0)

    def _reset_comparison(self):
        self._baseline = self._comparison = None
        self._close_comparison()

    def _close_comparison(self):
        dialog = getattr(self, "_dialog", None)
        if dialog is not None:
            self._dialog = None
            dialog.close()

    def compare(self):
        """Pin A before manual changes or inspect A/B saved on SAM handoff."""
        from .compare import Comparison, CompareDialog
        if not self._state_ready() or self._drawing():
            self.hint.set("请等区段就绪并完成两幅图的框选后再比较。")
            return False
        pair = getattr(self, "_comparison", None)
        auto=getattr(self.v,"auto",None)
        if getattr(auto,"initial_mask",None) is not None and auto.active and self.n:
            pair=(auto.initial_mask,self.candidate,"当前修边")
        if pair is None:
            if not self.n:
                self.hint.set("请先圈选或框选目标，保留黄色选区，再传回同一范围的智能候选。")
                return False
            base = getattr(self, "_baseline", None)
            if base is None:
                self._baseline = self.candidate
                self.hint.set("已记下候选 A。请在本段修边或传回智能候选，然后再次比较。")
                return True
            pair = self._comparison = (base, self.candidate, "当前选区")
        self._close_comparison()
        a, b, caption = pair
        diff = Comparison(self.part, self.v.current_interval, a, b)
        self._dialog = CompareDialog(self, diff, caption)
        return True

    def receive_sam_mask(self, part, mask, still_current):
        """Install validated full-section rows into the normal candidate undo stack."""
        if getattr(getattr(self.v,"auto",None),"noise_preview",False):
            raise ValueError("正在复核噪点。请先应用、跳过或取消选区，再传回设施候选。")
        if not self._state_ready() or self.part is not part or not still_current():
            raise ValueError("原区段已变化。请切回后重新传回。")
        if self.drag is not None:
            raise ValueError("主程序正在拖动选区，请完成手势后重新传回。")
        if mask.dtype!=np.bool_ or mask.shape!=part["id"].shape or not np.any(mask):
            raise ValueError("未收到有效的非空候选。")
        same=self.candidate is not None and np.array_equal(mask,self.candidate)
        if self.rects or (self.n and not same):
            keep=self.candidate
            if not messagebox.askyesno("替换待确认选区？",
                    f"当前有 {self.n:,} 个待选点或未完成的框。是否用本次智能候选替换？\n"
                    "原候选会留作差异对照。取消将保留现有选区。已确认的标签不受影响。",
                    parent=self.v.root,default="no"):
                return False
            if not still_current() or self.part is not part or self.candidate is not keep:
                raise ValueError("等待确认期间选区发生变化，请重新传回。")
        base = getattr(self, "_baseline", None)
        if base is None and self.n:
            base = self.candidate
        self._close_comparison()
        if base is not None:
            self._baseline = base
            self._comparison = (base, mask, "智能回传")
        else:
            self._comparison = None
        if not same:
            self._remember_selection(self.candidate)
            self.candidate=mask
            self.n=int(np.count_nonzero(mask))
        self.set_mode("box")
        self.set_op("add")
        if self.class_id()==0:
            self.set_class(1)
        self._redraw()
        self.hint.set(f"已接收 {self.n:,} 个智能待选点。" +
                      ("已留存前后两组选区，可比较差异。" if base is not None else "请修边并核对类别。"))
        return True

    def _locked(self, ids):
        workflow = getattr(self.v, "workflow", None)
        if workflow is None:
            return np.zeros(ids.shape, bool)
        locked = np.asarray(workflow.locked(ids))
        if locked.dtype != np.bool_ or locked.shape != ids.shape:
            raise ValueError("复核锁与选区点号不匹配。")
        return locked

    def _notify_change(self):
        workflow = getattr(self.v, "workflow", None)
        if workflow is not None:
            workflow.changed()

    def commit(self, overwrite=False):
        if getattr(self.v,'_moving',None):
            self.hint.set('正在精绘，请稍后再提交选区。')
            return False
        auto=getattr(self.v,"auto",None)
        if auto is not None and auto.active is not None:
            if auto.active["category"]==0:
                self.hint.set("当前正在核对噪点。请点“应用去噪”或先取消选区。")
                return False
            if not overwrite and self.class_id()==auto.active["category"]:
                return bool(auto.run(lambda:auto.accept(approve=False)))
            self.hint.set("预标只允许按原类别补点。需要改类时请先取消选区，再手工操作。")
            return False
        if self._drawing():
            self.hint.set("当前框选尚未完成。请完成框选，或先撤销当前手势。")
            return False
        if not self._state_ready() or not self.n:
            self.hint.set("请先在全密度区段建立选区。")
            return False
        visible=self._visible_mask()
        if visible is not None and np.any(self.candidate & ~visible):
            self.hint.set("候选包含当前侧视范围外的点。请取消选区并重新选择。")
            return False
        part, candidate, store = self.part, self.candidate, self.store
        ids=selected_ids(part,candidate); label=self.class_id()
        try:
            version = store.revision, store.generation
            old = store.get(ids)
            locked = self._locked(ids)
            different = (old != 0) & (old != label) & ~locked
            fill = (old == 0) & ~locked & (label != 0)
            # Normal confirm is always additive. "改类" only rewrites existing labels.
            apply = different if overwrite or label == 0 else fill
            if not apply.any():
                if locked.all():
                    msg = "全部候选已锁定，请先将相关审核任务退回。"
                elif different.any():
                    msg = f"无可补未标点。{int(different.sum()):,} 个异类点已保护。需要更改时请点“改类…”。"
                elif overwrite and fill.any():
                    msg = "没有可改类的异类点。新标请点“只补未标”。"
                else:
                    msg = "没有可修改的点。已有标签保持不变。"
                self.hint.set(msg)
                return False
            if overwrite or label == 0:
                counts = np.bincount(old[apply], minlength=len(CLASSES))
                detail = "、".join(f"{CLASSES[i]} {n:,} 点" for i,n in enumerate(counts) if n)
                if not messagebox.askyesno(
                    "确认改类" if label else "确认清除已有类别",
                    f"将{detail}改为“{CLASSES[label]}”？\n仅修改上述原有类别，未标与锁定点均保留。",
                    parent=self.v.root, default="no"):
                    return False
                if getattr(self.v, "_closed", False):
                    return False
                if (not self._state_ready() or self.store is not store or self.part is not part
                        or self.candidate is not candidate or self.class_id() != label
                        or self._drawing() or (store.revision, store.generation) != version
                        or not np.array_equal(locked, self._locked(ids))):
                    raise ValueError("等待期间选区、锁定状态或标签版本已变化，请重新核对。")
                visible = self._visible_mask()
                if visible is not None and np.any(candidate & ~visible):
                    raise ValueError("当前壁带范围已变化，请重新选择。")
            store.assert_current_generation()
            n = store.assign(ids[apply], label, interval=self.v.current_interval)
        except (OSError,ValueError,RuntimeError) as exc:
            self.hint.set(f"赋类失败：{exc}"); return False
        self._notify_change()
        self._read_labels()
        self.clear()
        skipped = len(ids) - n
        self.hint.set(f"已将 {n:,} 点改为“{CLASSES[label]}”，保留其余 {skipped:,} 点。请保存。")
        return True

    def undo(self):
        if getattr(self.v, "_picking_band", False):
            self.v._cancel_pick()
            self.hint.set("已取消框取壁带，候选和已确认标签不变。")
            self.refresh()
            return True
        if self.drag is not None or self.rects:
            self._forget_gesture()
            self.hint.set("已取消未完成的手势，候选和已确认标签不变。")
            self.refresh()
            return True
        if self.history:
            self._future.append(_pack(self.candidate))
            self.candidate=_restore(self.history.pop())
            self.n=0 if self.candidate is None else int(np.count_nonzero(self.candidate))
            self.hint.set("已撤销上一次选区调整。")
            self._redraw()
            return True
        if self.candidate is not None or getattr(self, "_future", []):
            self.hint.set("候选历史已到头。要撤销已确认标签，请先点“取消选区”。")
            return False
        return self._history_action(False)

    def redo(self):
        if self._drawing():
            self.hint.set("请先完成或取消当前手势。")
            return False
        if getattr(self, "_future", []):
            self.history.append(_pack(self.candidate))
            self.candidate=_restore(self._future.pop())
            self.n=0 if self.candidate is None else int(np.count_nonzero(self.candidate))
            self.hint.set("已重做选区调整。")
            self._redraw()
            return True
        if self.candidate is not None or self.history:
            self.hint.set("没有可重做的候选调整。")
            return False
        return self._history_action(True)

    def _history_action(self, redo):
        store = self.store
        op = store.history_info(redo) if store is not None else None
        if op is None:
            return False
        action = "重做" if redo else "撤销"
        interval = op["interval"]
        location = "" if interval is None else f"s {interval[0]:.3f}–{interval[1]:.3f} "
        spans = op.get("segments", ())
        batch = len(spans)>1
        if batch:
            location = f"整批 {len(spans)} 段 · " + location
        text = f"{action}{location}“{CLASSES[op['class_id']]}”操作（{len(op['ids']):,} 点）"
        destination = spans[0] if batch else interval
        navigate = destination is not None and (self.v.current_interval is None or not np.allclose(
            destination, self.v.current_interval, rtol=0., atol=1e-8))
        if navigate or batch:
            detail = "，并定位到首个修改段" if batch and navigate else "，并定位到该范围" if navigate else ""
            if not messagebox.askyesno("该操作涉及其他区段", f"{text}{detail}？",
                                       parent=self.v.root, default="no"):
                return False
            if getattr(self.v, "_closed", False):
                return False
            latest = store.history_info(redo)
            if (self.store is not store or latest is None or latest["token"] != op["token"]
                    or self._drawing() or self.candidate is not None or self.history or getattr(self,"_future",[])):
                self.hint.set("等待期间历史或选区已变化，请重新核对。")
                return False
        try:
            if self._locked(op["ids"]).any():
                self.hint.set("操作涉及已锁定的点。请先将相关任务退回再试。")
                return False
            store.assert_current_generation()
            if redo:
                store.redo()
            else:
                store.undo()
        except (OSError,ValueError,RuntimeError) as exc:
            self.hint.set(f"{action}失败 · {exc}")
            return False
        self._notify_change()
        self._read_labels()
        self._redraw()
        if navigate:
            self.v.set_interval(*destination)
        self.hint.set("已" + text)
        return True

    def save(self):
        if self.store is None: return False
        try:
            self.store.save(self.v.current_interval)
            workflow = getattr(self.v, "workflow", None)
            if workflow is not None:
                workflow.saved()
        except (OSError,ValueError,RuntimeError) as exc:
            messagebox.showerror("保存失败",f"内存中的改动仍保留。\n{exc}",parent=self.v.root)
            return False
        self.refresh()
        self.hint.set("标签和区段已保存。" + (" 尚未确认的选区没有写入。" if self.n else ""))
        return True

    def _axis_world(self,k,x,y):
        return self.v._world(k,x,y)

    def start(self,k,event):
        if self.mode=="browse": return False
        if getattr(self.v,'_moving',None) or not self._state_ready() or self.paint_bounds.get(k)!=self.v._bound[k] or self.v._bound[k] is None:
            self.hint.set("请等待当前区段的全密度视图显示后再选择。")
            return True
        if self.mode=="pipe" and k=="side":
            self.hint.set("请在右侧横断面从管心向外拖圆。")
            return True
        w,h=self.pixels(k)
        if not(58<=event.x<58+w and 18<=event.y<18+h): return True
        self.drag=(k,event.x,event.y,self._axis_world(k,event.x,event.y),self.v._bound[k],self.part)
        self.commit_button.state(["disabled"])
        if hasattr(self.v,"desk"):
            self.v.desk.request_refresh()
        if hasattr(self, "replace_button"):
            self.replace_button.state(["disabled"])
        return True

    def pixels(self,k):
        cv=self.v._canvas[k]
        return max(16,cv.winfo_width()-78),max(16,cv.winfo_height()-62)

    def move(self,k,event):
        if self.mode=="browse": return False
        if self.drag is None or self.drag[0]!=k: return True
        _,x,y,_,bounds,part=self.drag
        if part is not self.part or self.v._bound[k]!=bounds:
            self.drag=None; self.refresh(); return True
        cv=self.v._canvas[k]; cv.delete("moving-shape")
        w,h=self.pixels(k); ex=min(max(58,event.x),58+w-1); ey=min(max(18,event.y),18+h-1)
        opts=dict(outline=SELECTION_COLOR,width=2,dash=(4,2),tags=("selection-shape","moving-shape"))
        if self.mode=="pipe":
            r=math.hypot(ex-x,ey-y)
            cv.create_oval(x-r,y-r,x+r,y+r,**opts)
        else:
            cv.create_rectangle(x,y,ex,ey,**opts)
        return True

    def finish(self,k,event):
        if self.mode=="browse": return False
        if self.drag is None or self.drag[0]!=k: return True
        _,px,py,(a,b),bounds,part=self.drag; self.drag=None
        cv=self.v._canvas[k]; cv.delete("moving-shape")
        # A tiny/cancelled drag may not modify the selection or call _redraw.
        self.refresh()
        if not self._state_ready() or self.v._bound[k]!=bounds or self.part is not part: return True
        c,d=self._axis_world(k,event.x,event.y)
        if abs(event.x-px)+abs(event.y-py)<3: return True
        if self.mode=="pipe":
            radius=math.hypot(c-a,d-b)
            if radius>0:
                self.accept_mask(circle_mask(part,(a,b),radius,self.v.current_interval))
        elif self.mode=="box":
            if a==c or b==d: return True
            self.rects[k]=(min(a,c),max(a,c),min(b,d),max(b,d))
            if len(self.rects)==2:
                incoming=rectangle_mask(part,self.rects["side"],self.rects["cross"],self.v.current_interval)
                self._forget_gesture()
                self.accept_mask(incoming)
            else:
                self.show_shapes(k)
                self.hint.set(f"请在{'横断面' if k=='side' else '侧视图'}补完第二框。Ctrl+Z 可取消第一框。")
                self.refresh()
        return True

    def show_shapes(self,k):
        cv=self.v._canvas[k]; cv.delete("locked-box")
        b=self.v._bound[k]
        if k not in self.rects or not b: return
        x1,x2,y1,y2=self.rects[k]; w,h=self.pixels(k)
        xp=lambda x:58+(x-b[0])/(b[1]-b[0])*(w-1)
        yp=lambda y:18+(b[3]-y)/(b[3]-b[2])*(h-1)
        cv.create_rectangle(xp(x1),yp(y2),xp(x2),yp(y1),outline=SELECTION_COLOR,width=2,
                            dash=(4,2),tags=("locked-box","selection-shape"))

    def overlay_snapshot(self):
        if self.part is None or (self.labels is None and not self.n): return None
        return self.part,self.labels,self.candidate if self.n else None,self.class_id()

    @staticmethod
    def draw_overlay(ppm,snapshot,k,w,h,bounds,side_mask=None):
        if snapshot is None: return ppm
        p,labels,selected,target=snapshot; x=p["s" if k=="side" else "u"]; y=p["h"]
        if side_mask is not None:
            x,y=x[side_mask],y[side_mask]
            if labels is not None: labels=labels[side_mask]
            if selected is not None: selected=selected[side_mask]
        return overlay_ppm(ppm,x,y,w,h,bounds,labels,selected,target_label=target)
