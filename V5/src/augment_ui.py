"""Training sample workbench. Tk owns the UI, workers only see saved input."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .augmentation import (Source, Options, Settings, RANGES, POLICIES, CURRENT,
                           REVIEWED, SAVED, GEOMETRY, WHOLE, MANIFEST,
                           preview, export_dataset)
from .augment_canvas import Comparison
from .ui_theme import FONT, PAPER, ACCENT, INK, NAVY, LINE, LIGHT, MUTED, MINT, PAGE, PANEL

# Magnitudes are displayed in degrees, percentages and source coordinate units.
PRESETS={
    "隧道常规":(5,2,.02,.003,8,False),
    "精细设施":(2,1,.01,.001,3,False),
    "稀疏扫描":(5,2,.02,.005,30,False),
    "左右镜像":(3,1,.01,.002,5,True),
}
FIELDS=(("yaw","旋转 ±°"),("scale","缩放 ±%"),("shift","平移 ±"),
        ("jitter","抖动 σ"),("dropout","删点 %"))
ERROR="#a94822"


def _label(p,text="",color=INK,size=13,bold=False,**kw):
    return tk.Label(p,text=text,bg=p["bg"],fg=color,font=(FONT,-size,"bold" if bold else "normal"),
                    bd=0,padx=0,pady=0,anchor="w",justify="left",**kw)


def _run(events,stop,source,options,destination):
    t=0.
    def notify(f,text):
        nonlocal t
        now=time.monotonic()
        if now-t>=.08 or f>=1.:
            events.put(("progress",(f,text)))
            t=now
    try:
        if destination is None:
            result=preview(source,options,cancelled=stop.is_set,progress=notify)
        else:
            result=export_dataset(source,options,destination,cancelled=stop.is_set,progress=notify)
    except InterruptedError:
        events.put(("cancel",None))
    except Exception as exc:
        events.put(("error",str(exc) or type(exc).__name__))
    else:
        events.put(("done",result))


class Augmentation:
    def __init__(self,v):
        self.v=v
        self.ui=v.desk.ui
        self.window=None
        self.stop=self.timer=self.debounce=None
        self.busy=None
        self.last_result=None

    def open(self):
        if self.window is not None:
            self.window.lift()
            return
        v=self.v
        e=v.editor
        if not e._state_ready() or e._drawing() or v._moving:
            v.state_var.set("请等待全密度区段就绪并完成当前手势，再打开数据增强。")
            return
        if e.store.dirty:
            choice=messagebox.askyesnocancel("保存标注","增强使用已保存的工程。是否先保存已确认的修改？\n"
                       "选「否」将使用上次保存的版本。黄色候选始终排除在标签之外。",parent=v.root)
            if choice is None or (choice and not e.save()):
                return
        self.source=Source(v.cloud,v.source,v.annotation_root,tuple(v.current_interval),e.store.generation)
        self.cached=self.valid=self.last_result=None
        self.pending=False
        self.number=1
        self.muted=True
        self.controls=[]
        self.fields={}
        self.traces=[]
        self.inputs={}
        win=self.window=tk.Toplevel(v.root,bg=PAGE)
        win.title("数据增强  ·  V5.0")
        win.transient(v.root)
        w=min(1200,max(930,v.root.winfo_screenwidth()-60),max(940,v.root.winfo_width()-12))
        h=min(800,max(610,v.root.winfo_screenheight()-86),max(640,v.root.winfo_height()-22))
        x=max(0,min(v.root.winfo_screenwidth()-w,(v.root.winfo_width()-w)//2+v.root.winfo_rootx()))
        y=max(0,min(v.root.winfo_screenheight()-h-70,(v.root.winfo_height()-h)//2+v.root.winfo_rooty()))
        win.geometry(f"{w}x{h}+{x}+{y}")
        win.minsize(920,610)
        win.protocol("WM_DELETE_WINDOW",self.close)
        win.bind("<Escape>",lambda _:self.close())
        self.scope=tk.StringVar(win,CURRENT)
        mode=REVIEWED if e.store.lock_token else SAVED if e.labels is not None else GEOMETRY
        self.policy=tk.StringVar(win,mode)
        self.preset=tk.StringVar(win,next(iter(PRESETS)))
        self.context=tk.BooleanVar(win,True)
        self.original=tk.BooleanVar(win,True)
        self.text_files=tk.BooleanVar(win,False)
        self.mirror=tk.BooleanVar(win,False)
        self.dest=tk.StringVar(win,str(v.export_root/"训练样本"))
        self._build()
        self.apply_preset()
        for key,var in self.fields.items():
            self._trace(var,key not in ("copies","seed"))
        for var in (self.scope,self.policy,self.context,self.original,self.text_files):
            self._trace(var)
        self._trace(self.mirror,True)
        self.ui.tip(self.scope_menu,"按全宽取段。范围超过 0.8 时自动切分，每段约 0.4 个源单位。")
        self.ui.tip(self.policy_menu,"仅已通过只使用任务审核通过的点号。全部已保存包含待审标签。纯点云忽略全部标签。")
        for key,tip in (("copies","每段 1 至 20 份。另存原样本时会多 1 份。"),
                        ("seed","0 到 4294967295 的整数。固定种子和同一区段可复现变换。"),
                        ("yaw","绕竖直 Z 轴旋转，最大 180 度。"),("scale","统一缩放偏差，输入 2 表示 ±2%，最高 30%。"),
                        ("dropout","单位为百分比，最高 90%。每种已标类别至少保留 1 点。"),
                        ("jitter","每轴高斯抖动，限制在 ±3σ 内。"),("shift","X、Y、Z 分别在正负上限内随机平移。")):
            self.ui.tip(self.inputs[key],tip)
        self.muted=False
        self._change()
        win.grab_set()
        win.focus_set()

    def _trace(self,var,custom=False):
        self.traces.append((var,var.trace_add("write",lambda *_:self._change(custom))))

    def _button(self,p,name,action,style="Quiet",icon=None,record=True,**kw):
        b=self.ui.button(p,name,action,icon=icon,style=style,**kw)
        if record:
            self.controls.append(b)
        return b

    def _build(self):
        top=tk.Frame(self.window,bg=NAVY,padx=16,pady=11)
        top.pack(fill="x")
        _label(top,"  数据增强",LIGHT,18,True,image=self.ui.icon("layers",MINT,23),compound="left").pack(side="left")
        _label(top,"   /   "+self.source.path.name,"#bbd1e3",13,width=1).pack(side="left",fill="x",expand=True)
        _label(top,"仅用于训练   ·   保留原始点号",MINT,12,True).pack(side="right")
        bottom=tk.Frame(self.window,bg=PAPER,padx=14,pady=9)
        bottom.pack(side="bottom",fill="x")
        self.start_button=self._button(bottom,"导出样本",self.start,"Main","export")
        self.start_button.pack(side="right",padx=(9,0))
        self.cancel_button=self._button(bottom,"关闭",self.close,record=False)
        self.cancel_button.pack(side="right")
        self.open_button=self._button(bottom,"打开结果",self.open_result,"Soft",record=False)
        self.progress=ttk.Progressbar(bottom,maximum=100,length=72,style="Load.Horizontal.TProgressbar")
        self.progress.pack(side="left",padx=(0,10))
        self.status=_label(bottom,"",MUTED,13,width=1)
        self.status.pack(side="left",fill="x",expand=True,padx=(0,8))
        self.ui.tip(self.status,lambda:self.status["text"])

        body=tk.Frame(self.window,bg=PAGE,padx=12,pady=10)
        body.pack(fill="both",expand=True)
        panel=tk.Frame(body,bg=PAPER,width=319,highlightthickness=1,highlightbackground=LINE)
        panel.pack(side="right",fill="y",padx=(10,0))
        panel.pack_propagate(False)
        self._form(panel)
        left=tk.Frame(body,bg=PAPER)
        left.pack(fill="both",expand=True)
        info=tk.Frame(left,bg=PAPER,padx=13,pady=10)
        info.pack(side="bottom",fill="x")
        self.details=_label(info,"",INK,14,True,width=1)
        self.details.pack(fill="x")
        self.notice=_label(info,"",MUTED,12,width=1)
        self.notice.pack(fill="x",pady=(4,0))
        self.ui.tip(self.notice,lambda:self.notice["text"])
        tk.Frame(info,bg=LINE,height=1).pack(fill="x",pady=9)
        row=tk.Frame(info,bg=PAPER)
        row.pack(fill="x")
        _label(row,"输出到  ",MUTED,12).pack(side="left")
        self.choose=self._button(row,"更改目录",self.choose_folder)
        self.choose.pack(side="right",padx=(8,0))
        path=ttk.Entry(row,state="readonly",textvariable=self.dest,width=1,font=(FONT,-12))
        path.pack(side="left",fill="x",expand=True)
        self.ui.tip(path,self.dest.get)
        pager=tk.Frame(left,bg=PANEL,padx=10,pady=6)
        pager.pack(side="bottom",fill="x")
        self.forward=self._button(pager,"",lambda:self.move(1),"Plot","right")
        self.forward.pack(side="right")
        self.position=_label(pager,"副本 1 / 2",MINT,13,True)
        self.position.pack(side="right",padx=6)
        self.back=self._button(pager,"",lambda:self.move(-1),"Plot","left")
        self.back.pack(side="right")
        self.actual=_label(pager,"",LIGHT,12,width=1)
        self.actual.pack(side="left",fill="x",expand=True)
        self.ui.tip(self.actual,lambda:self.actual["text"])
        canvas=tk.Frame(left,bg=PANEL)
        canvas.pack(fill="both",expand=True)
        self.comparison=Comparison(canvas)

    def _form(self,parent):
        f=tk.Frame(parent,bg=PAPER,padx=14,pady=10)
        f.pack(fill="both",expand=True)
        rows,rules=[],[]
        def line():
            z=tk.Frame(f,bg=PAPER)
            z.pack(fill="x",pady=2)
            rows.append(z)
            return z
        def title(name):
            _label(f,name,INK,14,True).pack(anchor="w",pady=(0,3))
        def rule():
            r=tk.Frame(f,height=1,bg=LINE)
            r.pack(fill="x",pady=8)
            rules.append(r)
        def combo(text,var,values):
            r=line()
            _label(r,text,MUTED,width=9).pack(side="left")
            c=ttk.Combobox(r,textvariable=var,values=values,state="readonly",width=16,font=(FONT,-13))
            c.pack(side="right",fill="x",expand=True)
            self.controls.append(c)
            return c
        def check(r,name,var):
            b=tk.Checkbutton(r,text=name,variable=var,bg=PAPER,fg=INK,activebackground=PAPER,
                             font=(FONT,-13),bd=0,padx=2,pady=0,selectcolor=PAPER,anchor="w",cursor="hand2")
            b.pack(side="left")
            self.controls.append(b)
            return b
        def entry(r,key,text,default=""):
            _label(r,text,MUTED,12,width=8).pack(side="left",padx=(0,3))
            var=self.fields[key]=tk.StringVar(self.window,default)
            box=self.inputs[key]=ttk.Entry(r,textvariable=var,width=7,font=("Consolas",-14))
            box.pack(side="left",expand=True,fill="x")
            self.controls.append(box)
        title("样本来源")
        self.scope_menu=combo("处理范围",self.scope,RANGES)
        self.policy_menu=combo("标签来源",self.policy,POLICIES)
        self.context_box=check(line(),"保留无标签点作为上下文",self.context)
        rule()
        title("增强参数")
        self.preset_menu=combo("参数预设",self.preset,tuple(PRESETS))
        self.preset_menu.bind("<<ComboboxSelected>>",lambda _:self.apply_preset())
        for pair in (FIELDS[:2],FIELDS[2:4],(FIELDS[4],("seed","随机种子"))):
            r=line()
            entry(r,*pair[0])
            tk.Frame(r,bg=PAPER,width=10).pack(side="left")
            key,name=pair[1]
            entry(r,key,name,"42" if key=="seed" else "")
        c=check(line(),"沿隧道中心左右镜像",self.mirror)
        self.ui.tip(c,"沿本段中点的水平切线左右翻转。存在侧别要求时请关闭。")
        _label(f,"平移和抖动使用源坐标单位，填 0 关闭。",MUTED,12).pack(anchor="w",pady=(2,0))
        rule()
        title("导出设置")
        r=line()
        entry(r,"copies","每段份数","2")
        _label(r,"  份增强副本",MUTED,12).pack(side="left")
        check(line(),"同时导出原样本",self.original)
        check(line(),"除 NPZ 外另存 PTS 和标签 CSV",self.text_files)
        self.info=_label(f,"",ACCENT,12,wraplength=285)
        self.info.pack(fill="x",pady=(6,0))
        self.ui.tip(self.info,"容量估算只含当前预览区段的 NPZ 数组，额外的 PTS 与 CSV 另计。")
        def space(event):
            # Keep the last option and sample count visible on short displays.
            slack=event.height-490
            gap=max(0,min(5,slack//30))
            f.configure(pady=4 if slack<45 else 12)
            for r in rows:
                r.pack_configure(pady=gap)
            for r in rules:
                r.pack_configure(pady=4+gap*2)
        parent.bind("<Configure>",space)

    def apply_preset(self):
        self.muted=True
        preset=PRESETS[self.preset.get()]
        for (key,_),value in zip(FIELDS,preset):
            self.fields[key].set(str(value))
        self.mirror.set(preset[-1])
        self.muted=False
        self._change()

    def options(self):
        try:
            values={k:float(self.fields[k].get()) for k,_ in FIELDS}
            copies=int(self.fields["copies"].get())
            seed=int(self.fields["seed"].get())
        except (ValueError,OverflowError):
            raise ValueError("请填写有效数值，份数和种子需为整数。") from None
        values["scale"]/=100
        values["dropout"]/=100
        settings=Settings(**values,seed=seed,mirror=self.mirror.get())
        return Options(settings,self.scope.get(),self.policy.get(),
                       self.context.get() or self.policy.get()==GEOMETRY,
                       copies,self.original.get(),self.text_files.get())

    def _change(self,custom=False):
        if self.muted or not self.window or self.busy=="export":
            return
        if custom:
            self.preset.set("自定义")
        self.context_box.configure(state="disabled" if self.policy.get()==GEOMETRY else "normal")
        if self.policy.get()==GEOMETRY and not self.context.get():
            self.context.set(True)
            return
        self.valid=None
        self.start_button.state(["disabled"])
        self.number=1
        self.open_button.pack_forget()
        self.info.configure(text="")
        self.status.configure(text="正在更新预览…",fg=MUTED)
        if self.debounce is not None:
            self.window.after_cancel(self.debounce)
        self.debounce=self.window.after(160,self.refresh)

    def refresh(self):
        self.debounce=None
        if self.busy:
            self.pending=True
            self.stop.set()
            return
        try:
            op=self.options()
            if self.cached is None or self.cached.selection!=op.selection:
                self.comparison.clear("正在读取全密度区段…")
                self.details.configure(text="核对已保存标签、审核范围和去噪记录")
                self.notice.configure(text="增强处理本段全宽，不受壁带、缩放和黄色选区限制。")
                self.actual.configure(text="")
                self._launch(op)
                return
            self._show(op)
        except (ValueError,RuntimeError,OSError,MemoryError) as exc:
            self._error(str(exc) or "无法生成预览，请缩短段宽。")

    def _show(self,op):
        data=self.cached
        self.number=min(self.number,op.copies)
        after,p=data.view(op,self.number)
        self.comparison.set_data(data.before,after,data.info.axes)
        counts=data.info.counts
        n=sum(counts)
        a,b=data.info.interval
        self.details.configure(text=f"区段 {data.position} / {data.span_count}    ·    s  {a:.3f} 至 {b:.3f}"
                               f"    ·    原样本 {n:,} 点    ·    有标签 {n-counts[0]:,} 点")
        self.notice.configure(text="预览只显示抽样点。导出使用全密度区段，未标点在训练时忽略。"
                              if n>len(data.before["point_id"]) else
                              "保留去噪后的原点。类别 0 仅作上下文，训练时忽略。预览与导出共用相同种子。")
        self.actual.configure(text=f"旋转 {p['yaw_deg']:+.1f}°     缩放 {p['scale']:.3f}×     "
                               f"平移 ({', '.join(f'{x:+.3f}' for x in p['shift'])})"
                               +("     已镜像" if p["mirror"] else ""))
        self.position.configure(text=f"副本 {self.number} / {op.copies}")
        self.back.state(["!disabled" if self.number>1 else "disabled"])
        self.forward.state(["!disabled" if self.number<op.copies else "disabled"])
        files=(op.copies+int(op.original))*data.span_count
        prefix="最多 " if data.span_count>1 else ""
        mb=n*33*(op.copies*(1-op.settings.dropout)+int(op.original))/2**20
        amount=f"当前段约 {mb:.1f} MiB" if mb>=.1 else f"当前段约 {max(1,round(mb*1024))} KiB"
        self.info.configure(text=f"{prefix}{files:,} 个 NPZ  ·  {amount}")
        text={GEOMETRY:"纯点云模式，所有类别均为 0。",SAVED:"包含未审核的已保存标签。疑问点按未标处理。",
              REVIEWED:"仅使用已通过的标签，疑问点按未标处理。"}[op.policy]
        self.status.configure(text=text+"  仅预览首个有效区段。" if data.span_count>1 else text+"  处理本段全宽。",fg=MUTED)
        self.progress["value"]=0
        self.valid=op
        self.start_button.state(["!disabled"])

    def _error(self,text):
        self.valid=None
        self.status.configure(text=text,fg=ERROR)
        self.start_button.state(["disabled"])
        self.comparison.clear(text)
        self.actual.configure(text="")
        self.details.configure(text="暂时无法生成样本")
        self.notice.configure(text="请调整样本来源或增强参数。")
        self.progress["value"]=0

    def move(self,direction):
        if self.valid and not self.busy:
            self.number=max(1,min(self.number+direction,self.valid.copies))
            self._show(self.valid)

    def choose_folder(self):
        p=Path(self.dest.get())
        folder=filedialog.askdirectory(parent=self.window,title="选择训练样本输出目录",
            initialdir=next((d for d in (p,*p.parents) if d.is_dir()),self.v.export_root))
        if folder:
            self.dest.set(folder)

    def start(self):
        if self.busy or self.valid is None:
            return
        op=self.valid
        root=Path(self.dest.get()).resolve()
        base=Path(__file__).resolve().parents[2]
        roots=[self.source.project,self.v.cache_root,base/"projects"]
        roots.extend(base/f"V{i}"/"projects" for i in range(1,6))
        for p in roots:
            project=Path(p).resolve()
            if root==project or project in root.parents:
                self.status.configure(text="请将训练样本放在工程和缓存目录之外。",fg=ERROR)
                return
        if op.scope!=CURRENT or op.pts or op.copies>=5:
            n=self.source.cloud.count
            count=self.cached.span_count
            note=""
            if op.scope==WHOLE:
                size=n*33*(op.copies+int(op.original))/2**30
                note=f"\n整份点云共 {n:,} 点。保留全部点时 NPZ 数据约 {size:.2f} GiB。"
            if op.pts:
                note+="\nPTS 和 CSV 将额外占用磁盘空间。"
            if not messagebox.askokcancel("导出训练样本",
                f"{op.scope}，共检查 {count} 段。每段增强 {op.copies} 份"
                +("，另存原样本。" if op.original else "。")
                +f"\n标签来源为「{op.policy}」。无符合条件的区段将跳过。"
                +note+f"\n\n仅用于训练，请勿混入验证集或测试集。\n{root}",parent=self.window):
                return
        self.open_button.pack_forget()
        self._launch(op,root)

    def _launch(self,op,destination=None):
        self.busy="export" if destination is not None else "preview"
        if self.busy=="export":
            for c in self.controls:
                if isinstance(c,ttk.Widget):
                    c.state(["disabled"])
                else:
                    c.configure(state="disabled")
            self.cancel_button.configure(text="停止导出")
        self.progress["value"]=0
        self.status.configure(text="正在准备训练样本…" if destination else "正在准备预览…",fg=MUTED)
        self.events=queue.SimpleQueue()
        self.stop=threading.Event()
        worker=threading.Thread(target=_run,args=(self.events,self.stop,self.source,op,destination),
                                name="V5-augment",daemon=False)
        try:
            worker.start()
        except RuntimeError as exc:
            self.events.put(("error",str(exc)))
        self.timer=self.window.after(30,self._poll)

    def _poll(self):
        self.timer=None
        while True:
            try:
                event,value=self.events.get_nowait()
            except queue.Empty:
                self.timer=self.window.after(40,self._poll)
                return
            if event=="progress":
                if not self.stop.is_set():
                    self.progress["value"]=100*value[0]
                    self.status.configure(text=value[1])
                continue
            exporting=self.busy=="export"
            self.busy=self.stop=None
            if exporting:
                for c in self.controls:
                    if isinstance(c,ttk.Widget):
                        c.state(["!disabled"])
                    else:
                        c.configure(state="normal")
                self.cancel_button.configure(text="关闭")
                self.cancel_button.state(["!disabled"])
                if self.policy.get()==GEOMETRY:
                    self.context_box.configure(state="disabled")
                self.back.state(["!disabled" if self.number>1 else "disabled"])
                self.forward.state(["!disabled" if self.number<self.valid.copies else "disabled"])
                self.progress["value"]=0
                if event=="done":
                    self.last_result=value
                    self.progress["value"]=100
                    try:
                        m=json.loads((value/MANIFEST).read_text("utf8"))
                        msg=f"已导出 {m['sample_count']} 个样本，合计 {m['point_count']:,} 点。跳过 {len(m['skipped'])} 段。"
                    except (OSError,ValueError,KeyError):
                        msg="样本导出完成，请打开目录检查清单。"
                    self.status.configure(text=msg,fg=ACCENT)
                    self.open_button.pack(side="right",before=self.cancel_button,padx=(8,0))
                    self.v.state_var.set(msg)
                elif event=="cancel":
                    self.status.configure(text="已停止导出，本批临时文件已清理。",fg=MUTED)
                else:
                    self.status.configure(text=f"导出失败。{value}",fg=ERROR)
                return
            if self.pending:
                self.pending=False
                if self.debounce is None:
                    self.refresh()
            elif self.debounce is None:
                if event=="done":
                    self.cached=value
                    self.refresh()
                elif event=="error":
                    self._error(value)
            return

    def open_result(self):
        if self.last_result:
            try:
                os.startfile(str(self.last_result))
            except (OSError,AttributeError):
                messagebox.showinfo("结果目录",str(self.last_result),parent=self.window)

    def close(self):
        if self.busy=="export":
            self.stop.set()
            self.cancel_button.state(["disabled"])
            self.status.configure(text="正在停止并清理本批样本…")
            return
        self.shutdown()

    def shutdown(self):
        if self.stop:
            self.stop.set()
        if self.window:
            for timer in (self.timer,self.debounce):
                if timer is not None:
                    self.window.after_cancel(timer)
            for var,token in self.traces:
                var.trace_remove("write",token)
            self.window.destroy()
        self.window=self.timer=self.debounce=self.busy=self.stop=None
        self.source=self.cached=self.valid=None
