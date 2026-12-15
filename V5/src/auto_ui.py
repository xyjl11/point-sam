"""Background proposals, reversible noise filtering and manual review."""
from __future__ import annotations
import queue
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog

import numpy as np

from .auto_dialogs import AutoDialogs
from .auto_jobs import NAMES, RANGES, NOTES, run_batch, read_batch, read_ids
from .denoise import Filter, subset
from .clean_export import export_clean
from .review import core_mask, now


def _background(events, stop, what, function, args, kw):
    def report(f, text):
        events.put(("progress",f"{f:.0%}  {text}"))
    try:
        folder=function(*args,**kw,progress=report,cancelled=stop.is_set)
        events.put((what,folder))
    except Exception as exc:
        events.put(("error",str(exc) or type(exc).__name__))


class AutoPanel(AutoDialogs):
    def __init__(self, v):
        self.v,self.e,self.w=v,v.editor,v.workflow
        self.active=self.pending=self.data=self.folder=None
        self.review_kind=self.initial_mask=None
        self.worker=self.panel=self.settings=None
        self.events=queue.SimpleQueue()
        self.stop=threading.Event()
        self.area=tk.StringVar(v.root,value=RANGES[0])
        self.info=tk.StringVar(v.root)
        self.method=tk.StringVar(v.root,value="统计去噪")
        self.params=[tk.StringVar(v.root,value=x) for x in ("12","2.5","0.03","3")]
        self.paths=[]
        self.drawn={}
        self.visible=False
        self.finished_export=None
        self._build()

    @property
    def store(self):
        return self.w.store

    @property
    def project(self):
        return self.v.annotation_root

    def run(self,fn):
        try:
            return fn()
        except (OSError,ValueError,RuntimeError,KeyError,MemoryError) as exc:
            msg=str(exc) or "内存不足，请缩短处理范围。"
            self.info.set(msg)
            messagebox.showwarning("自动预标与去噪",msg,parent=self.settings or self.panel or self.v.root)
            return False

    def _button(self,parent,title,fn,style="TButton"):
        b=ttk.Button(parent,text=title,width=-3 if style=="Facility.TButton" else -5,
                     style=style,command=lambda:self.run(fn))
        b.pack(side="left",padx=(0,4))
        return b

    def _build(self):
        self.v.desk.mount_auto(self)
        self.info.set("等待全密度点云…")
        self.refresh()

    def reset(self):
        self.stop.set()
        self.worker=self.pending=self.active=self.folder=self.data=self.finished_export=None
        self.review_kind=self.initial_mask=None
        self.part=None
        self.drawn.clear()
        self.visible=False
        self.paths=[]
        self.events=queue.SimpleQueue()
        self.close_panel()
        self.close_noise()
        self.area.set(RANGES[0])
        self.info.set("等待全密度点云…")
        self.refresh()

    def attached(self):
        self._filter_preview()
        self._hint()
        self.refresh()

    def _filter_preview(self):
        self.filter_sample(self.v.cloud)

    @staticmethod
    def filter_sample(cloud):
        # Index geometry and the raw cache stay intact. Reproduce the original
        # sampling order solely to suppress the same IDs in the drawing sample.
        if not hasattr(cloud,"_raw") or getattr(cloud,"_sample_exclusion",None) is cloud.excluded_ids:
            return
        if not len(cloud.excluded_ids):
            if hasattr(cloud,"_unfiltered_sample"):
                cloud._preview_coords=cloud._unfiltered_sample
            else:
                return
        else:
            if not hasattr(cloud,"_unfiltered_sample"):
                from .point_cache import _sample_raw
                sample=_sample_raw(cloud._raw)
                cloud._sample_ids=sample["id"].copy()
                cloud._unfiltered_sample=cloud.project_xyz(sample["x"],sample["y"],sample["z"])
            keep=~subset(cloud.excluded_ids,cloud._sample_ids)
            cloud._preview_coords=tuple(x[keep] for x in cloud._unfiltered_sample)
        cloud.overview=cloud._preview_coords[0],cloud._preview_coords[2]
        cloud._sample_exclusion=cloud.excluded_ids

    def _hint(self):
        n=len(getattr(self.v.cloud,"excluded_ids",()))
        self.info.set((f"已隐藏 {n:,} 个噪点。\n" if n else "")+"单击设施生成候选，双图加减点修边。\n通过后自动保存并锁定。")

    def refresh(self):
        if hasattr(self.v,"desk"):
            self.v.desk.request_refresh()
        busy=bool(self.worker or self.pending)
        loaded=self.e.store is not None and self.v.cloud is not None
        for b in self.starts:
            b.state(["!disabled" if loaded and not busy else "disabled"])
        self.stop_button.state(["!disabled" if self.worker else "disabled"])
        for b in (self.accept_button,self.skip_button):
            b.state(["!disabled" if self.active is not None and self.visible and not busy else "disabled"])
        noisy=self.active is not None and self.active["category"]==0
        self.accept_button.configure(text="应用去噪" if noisy else "通过并下一项")
        if self.settings:
            self.clean_out.state(["!disabled" if self.finished_export else "disabled"])
            self.filter_count.set(f"本工程已隐藏 {len(getattr(self.v.cloud,'excluded_ids',())):,} 个原点。原始 PTS 始终保留。")

    def detach(self):
        if self.active is not None:
            self.active=None
            self.initial_mask=None
            if hasattr(self.e,"op_var"):
                from .editor_ui import OPS
                self.e.op_var.set(OPS["replace"])
            if hasattr(self.v,"_fit_on_resize"):
                self.v._fit_on_resize.clear()
            self.part=None
            self.drawn.clear()
            self.visible=False
            if not self.worker:
                self._hint()
            self.v._sync_sam()
            self.refresh()

    @property
    def noise_preview(self):
        return self.active is not None and self.active["category"]==0

    def painted(self,k):
        if self.active is not None:
            self.drawn[k]=self.v._seq[k]

    def _drawn(self):
        return (time.monotonic()>=self.earliest and all(
            self.drawn.get(k)==self.v._seq[k] for k in ("side","cross")))

    def _stamp(self):
        return (id(self.store), self.store.revision, self.store.generation, self.v._seq["section"],
                id(self.active),id(self.e.part),id(self.e.candidate),self.e.class_id())

    def _free(self):
        if self.worker or self.pending:
            raise ValueError("请先等待本次处理结束或点停止。")
        if self.w.worker or self.w.pending:
            raise ValueError("正在定位任务或发布，请稍后再操作。")
        self.store.assert_current_generation()
        if self.e._drawing():
            raise ValueError("请先完成两幅框或取消当前手势。")

    def _leave(self):
        if self.e.n:
            if not messagebox.askyesno("放弃当前候选？",
                    "继续会清空当前黄色候选及未保存的修边。原始预标仍可从队列重看。继续？\n"
                    "要保留修边，请选否并先存草稿。",default="no",parent=self.panel or self.settings or self.v.root):
                return False
        self.e.clear()
        return True

    def _spawn(self,what,fn,args,kw):
        self.events=queue.SimpleQueue()
        self.stop=threading.Event()
        self.started=(self.v._seq["section"],self.v._active_side_mode(),self.v.side_region)
        self.worker=threading.Thread(target=_background,daemon=False,
            args=(self.events,self.stop,what,fn,args,kw),name="V31-"+what)
        try:
            self.worker.start()
        except Exception:
            self.worker=None
            self.refresh()
            raise
        self.info.set("正在后台计算，可继续浏览。更换区段后请从队列查看结果。")
        self.refresh()

    def start(self,kinds,config=None):
        self._free()
        self.w._ready(True)
        area=self.area.get()
        cloud=self.v.cloud
        if area==RANGES[-1] and not messagebox.askyesno("处理完整点云",
             f"按约 0.4 源单位分段处理 {cloud.count:,} 点？预标存入本地队列，完成前可以停止。\n"
             "不改变原始点云，不自动确认类别。",default="no",parent=self.settings or self.v.root):
            return
        if not self._leave():
            return
        self.close_noise()
        self.close_panel()
        scope=self.w.scope()
        self._spawn("result",run_batch,(cloud,self.project,tuple(self.v.current_interval),area,kinds),
                    dict(config=config,mode=scope["mode"],region=scope["box"],excluded=cloud.excluded_ids))

    def stop_job(self):
        if self.worker:
            self.stop.set()
            self.info.set("正在停止，等待当前读取或计算完成…")

    def poll(self):
        if self.active is not None:
            visible=self._drawn()
            if visible!=self.visible:
                self.visible=visible
                self.refresh()
        while self.worker:
            try:
                kind,value=self.events.get_nowait()
            except queue.Empty:
                break
            if kind=="progress":
                if not self.stop.is_set():
                    self.info.set(value)
                continue
            self.worker=None
            self.refresh()
            if kind=="error":
                self.info.set("处理未完成 · "+value)
                if not self.stop.is_set():
                    self.run(lambda: self._error(value))
            elif kind=="clean":
                self.finished_export=value
                self.info.set(f"已另存清洁点云 · {value}")
                self.refresh()
            else:
                self.run(lambda:self._finished(value))
        if self.pending:
            seq,i=self.pending
            failed=any((getattr(self.v,k,None) or ())[:2]==(self.v._seq["open"],seq)
                       for k in ("_failed_section","_failed_full_cross"))
            if seq!=self.v._seq["section"] or failed or self.e.n or self.e._drawing():
                self.pending=None
                self.info.set("当前视图有变化，请从复核队列重新打开。")
                self.refresh()
            elif self.e._state_ready():
                self.pending=None
                self.refresh()
                self.run(lambda:self._present(i))
            elif self.v.current_section is not None and not len(self.v.current_section["id"]):
                self.pending=None
                self.refresh()
                self.info.set("当前段没有可复核点，请从队列选择其他段。")

    @staticmethod
    def _error(text):
        raise ValueError(text)

    def _finished(self,folder):
        self.close_panel()
        self._read(folder)
        ready=(self.v._seq["section"],self.v._active_side_mode(),self.v.side_region)
        if (self.started!=ready or self.e.n or self.e._drawing() or self.w.pending or self.stop.is_set()
                or not self.e._state_ready()):
            self.info.set("本批已完成，请点“复核队列”查看。")
            return
        self.next_row(-1)

    def _read(self,folder):
        data=read_batch(folder,self.v.cloud)
        self.folder,self.data=folder,data
        self.review_kind=None

    def key(self,row):
        return self.data["id"]+"-"+str(row["index"])

    def _state(self,row):
        if not row["count"]:
            return "未检出"
        key=self.key(row)
        task_id=self.store.book.get("automatic",{}).get(key)
        if task_id:
            return next((t["status"] for t in self.store.tasks if t["id"]==task_id),"已处理")
        if key in self.store.book.get("filtered",{}):
            return "已处理"
        if (self.folder/f"{row['index']}.skip").exists():
            return "已跳过"
        return "待核对"

    def next_row(self,start):
        kind=getattr(self,"review_kind",None)
        for row in self.data["rows"][start+1:]:
            if kind is not None and row["category"]!=kind:
                continue
            if self._state(row)=="待核对":
                if not len(self._fresh(self.folder,row)):
                    continue
                self._go(row)
                return
        if kind is not None:
            self.info.set(f"已到本批“{NAMES[kind]}”末尾 · 其他类别可从复核队列打开。")
        elif not any(r["count"] for r in self.data["rows"]):
            r=self.data["rows"][0]
            self.info.set("未检出候选 · "+r["details"][NOTES[r["category"]]]+"  可换段或手工标注。")
        else:
            self.info.set("已到本批末尾 · 点“复核队列”可查看其他记录，已确认点可在“任务与复核”中查阅。")
        self.refresh()

    def _go(self,row):
        v=self.v
        scope=row["scope"]
        if self.w._at_scope(scope) and self.e._state_ready():
            self._present(row["index"])
            return
        if not v.set_interval(*scope["interval"],example=scope["mode"]=="example",exact=True):
            return
        if scope["mode"]!="example":
            v.set_side_mode(scope["mode"],scope["box"])
        self.pending=(v._seq["section"],row["index"])
        self.info.set(f"定位 {NAMES[row['category']]} 预标段…")
        self.refresh()

    def _fresh(self,folder,row):
        ids=read_ids(folder,row,self.store.count)
        return self.store.available_ids(ids)

    def _present(self,index):
        self._free()
        self.w._ready()
        e,s=self.e,self.store
        row=self.data["rows"][index]
        kind=row["category"]
        scope=row["scope"]
        if not self.w._at_scope(scope):
            raise ValueError("当前区段或壁带有变，请重新定位。")
        if kind and self.data["hidden_sha256"]!=(s.book.get("noise") or {}).get("sha256",""):
            raise ValueError("去噪范围已变化。请在当前点云上重新预标设施。")
        ids=self._fresh(self.folder,row)
        if not len(ids):
            self.info.set("本条已无可新增点，已标点与已隐藏点均保留。可打开队列选择其他项。")
            return
        mask=np.isin(e.part["id"],ids)
        if mask.sum()!=len(ids) or np.any(mask&~core_mask(scope,e.part,self.v.cloud)):
            raise ValueError("原点号或预标范围与当前视图不匹配。")
        e.set_mode("box")
        if kind:
            e.set_class(kind)
        e.set_op("replace")
        e.accept_mask(mask)
        e.set_op("subtract")
        self.active=row
        self.initial_mask=e.candidate
        self.part=e.part
        self.drawn.clear()
        self.visible=False
        self.earliest=time.monotonic()+.45
        self.v._sync_sam()
        e.refresh()
        self.refresh()
        if kind:
            self.w.fit()
            e.hint.set("复核黄色候选，可双图修边。“通过并下一项”直接锁定，“存为待审”保留给稍后复核。")
        else:
            e.hint.set("黄色是疑似噪点，可用双图减去需保留的点。点击“应用去噪”才会隐藏。")
        stats=row["details"]
        note=stats[NOTES[kind]]
        conflict=stats.get("ambiguous",0)
        self.info.set(f"{index+1}/{len(self.data['rows'])}  ·  {NAMES[kind]}  {e.n:,} 点  ·  {note}"
                      + (f"  本段 {conflict:,} 个跨类分歧点已留空。" if conflict else ""))

    def _verify(self,allow_empty=False):
        self._free()
        self.w._ready(True)
        row=self.active
        if not row or self.e.part is not self.part or not self.w._at_scope(row["scope"]):
            raise ValueError("请从复核队列重新载入原选区。")
        if not self._drawn():
            raise ValueError("请等待两幅图更新后再复核当前项。")
        if not allow_empty and not self.e.n:
            raise ValueError("当前已无候选。可跳过此项。")
        if self._state(row) not in ("待核对","已跳过"):
            raise ValueError("该条已处理，请在任务面板复核。")
        return row

    def accept(self,approve=True):
        row=self._verify()
        if not row["category"]:
            return self.apply_noise(False)
        w,e,s=self.w,self.e,self.store
        stamp=self._stamp()
        if e.class_id()!=row["category"]:
            raise ValueError("请恢复原预标类别。需要手工改类时请取消选区后重新选择。")
        if approve and not w.reviewer.get().strip():
            reviewer=simpledialog.askstring("复核通过","填写本次复核人。确认后本条将保存并锁定。",parent=self.v.root)
            if not reviewer or not reviewer.strip():
                return False
            w.reviewer.set(reviewer.strip())
        if row is not self._verify() or stamp!=self._stamp() or e.class_id()!=row["category"]:
            raise ValueError("候选已变，请重新复核。")
        if np.any(e.candidate&~core_mask(row["scope"],e.part,self.v.cloud)):
            raise ValueError("修边越过当前可写范围。")
        ids=e.part["id"][e.candidate]
        fresh=s.available_ids(ids)
        if not len(fresh):
            raise ValueError("所选点均已有标签，已全部保留。")
        evidence=dict(key=self.key(row),initial=row["count"],initial_sha256=row["sha256"],
                      details=row["details"],edited=e.n,skipped_existing=e.n-len(fresh),
                      method=self.data.get("method","V3.1"))
        task=s.accept_auto(fresh,row["scope"],row["category"],w.operator.get(),evidence,
                           w.reviewer.get() if approve else None)
        e._read_labels()
        e.clear()
        w.focus_id=task["id"]
        w.refresh()
        self.v.state_var.set(f"{task['name']} · 已保存 {len(fresh):,} 点 · {task['status']}")
        self.next_row(row["index"])
        return True

    def skip(self):
        row=self._verify(True)
        if getattr(self,"initial_mask",None) is not None and self.e.candidate is not self.initial_mask:
            if not messagebox.askyesno("跳过已修改的候选","跳过后将放弃本次修边，原始候选仍在复核队列中。继续？",
                                       default="no",parent=self.v.root):
                return
            if row is not self._verify(True):
                return
        (self.folder/f"{row['index']}.skip").write_text(now(),encoding="utf8")
        self.e.clear()
        self.next_row(row["index"])

    def preview_noise(self):
        a,b,c,d=[x.get().strip() for x in self.params]
        try:
            config=Filter("statistical",k=int(a),sigma=float(b)) if self.method.get()=="统计去噪" else Filter("radius",radius=float(c),minimum=int(d))
        except (ValueError,OverflowError) as exc:
            raise ValueError("请检查去噪参数。近邻数填 1–128 的整数，半径和标准差倍数为正数。") from exc
        self.start((0,),config)

    def _reload(self):
        self.close_panel()
        self.close_noise()
        v=self.v
        self.e.clear()
        self.w.refresh()
        self._filter_preview()
        v.set_interval(*v.current_interval,example=v._example,exact=True)
        v._schedule("side",0)
        self.refresh()
        self._hint()

    def apply_noise(self,bulk=False):
        self._free()
        s=self.store
        stamp=self._stamp()
        if bulk:
            path=self.paths[self.choose.current()]
            data=read_batch(path,self.v.cloud)
            if not data["filter"]:
                raise ValueError("只允许对去噪批次执行此操作。")
            if self.active is not None and (self.active["category"]!=0 or self.folder!=path):
                raise ValueError("当前主窗另有候选，请先完成复核或取消选区。")
            if self.active is None and self.e.n:
                raise ValueError("请先处理当前手工候选。")
            rows=[r for r in data["rows"] if self._preview_state(r)=="待核对"]
            if not rows:
                raise ValueError("没有待应用的去噪记录。")
            if self.active is not None:
                self._verify()
                if not any(r["index"]==self.active["index"] for r in rows):
                    raise ValueError("请先单独处理当前选区。")
            ids=np.concatenate([self.e.part["id"][self.e.candidate] if self.active is not None
                           and self.active["index"]==r["index"] else read_ids(path,r,s.count) for r in rows])
        else:
            row=self._verify()
            path,data=self.folder,self.data
            if row["category"]!=0:
                raise ValueError("当前为设施候选。")
            rows=[row]
            ids=self.e.part["id"][self.e.candidate]
        ids=s.available_ids(ids)
        if not len(ids):
            raise ValueError("没有新的可隐藏噪点。")
        desc="将保留当前修边，并按原始建议处理其余待核对段。\n" if bulk else ""
        if not messagebox.askyesno("确认应用去噪",desc+f"隐藏 {len(ids):,} 个未标点并保存？原始文件不变，可还原全部。",
                                  parent=self.panel if bulk else self.v.root,default="no"):
            return
        record=dict(batch=data["id"],indices=[r["index"] for r in rows],options=data["filter"],area=data["area"])
        if stamp!=self._stamp() or self.e._drawing():
            raise ValueError("候选或工程已改变，请重新核对。")
        n=s.apply_exclusion(ids,self.v.current_interval,evidence=record)
        self._reload()
        self.info.set(f"本次已隐藏 {n:,} 点 · 已保存。可继续自动预标，或在“去噪…”中还原、另存清洁 PTS。")
        return True

    def restore(self):
        self._free()
        if not len(self.v.cloud.excluded_ids):
            raise ValueError("当前没有被隐藏的噪点。")
        if self.e.n:
            raise ValueError("请先处理或取消当前候选。")
        if messagebox.askyesno("还原去噪","还原此点云内所有已隐藏噪点并保存？已标类别保持不变。",
                               default="no",parent=self.settings):
            self.store.apply_exclusion([],self.v.current_interval,restore=True)
            self._reload()

    def export(self):
        self._free()
        cloud=self.v.cloud
        if not len(cloud.excluded_ids):
            raise ValueError("请先预览并应用去噪。")
        if not messagebox.askyesno("另存完整清洁点云",
                f"从整份原始 PTS 剔除 {len(cloud.excluded_ids):,} 个隐藏点，其他区段保持原样。\n"
                f"新文件会重新编号，并保存被剔除的原点号。继续写入 {self.v.export_root}？",
                parent=self.settings,default="no"):
            return
        self.close_noise()
        self._spawn("clean",export_clean,(self.v.source,cloud.fingerprint,cloud.count,
                    cloud.excluded_ids,self.v.export_root/"去噪点云"),{})
