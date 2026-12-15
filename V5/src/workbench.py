"""Primary workstation. All point operations go through the existing controllers."""
from __future__ import annotations

import math
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np

from .export_ui import ExportPanel
from .streaming import MODES, MIB
from .inspector import Inspector
from .selection import SELECTION_COLOR, CONFLICT_COLOR
from .ui_theme import (Theme, FONT, PAGE, PAPER, INK, MUTED, ACCENT, MINT, NAVY, TOOL,
                       PANEL, EDGE, FOG, LIGHT, LINE)


def label(parent,text="",*,fg=MUTED,size=13,bold=False,**kw):
    return tk.Label(parent,text=text,bg=parent["bg"],fg=fg,bd=0,padx=0,pady=0,
                    font=(FONT,-size,"bold" if bold else "normal"),**kw)


def enabled(button,ok):
    button.state(["!disabled" if ok else "disabled"])


def interval_at(value,domain,span,center=False):
    """Clamp as a unit so positioning near either end preserves the segment width."""
    x=float(value)
    lo,hi=map(float,domain)
    if not math.isfinite(x) or hi<=lo or not 0<span<=5.000000001:
        raise ValueError("请输入有效的沿程数值")
    span=min(hi-lo,span)
    start=min(max(x-span/2 if center else x,lo),hi-span)
    return max(lo,start),min(hi,start+span)


class Workbench:
    def __init__(self,v):
        self.v,self.r=v,v.root
        self.ui=Theme(v.root)
        self.timer=self.help_window=None
        self.ready=self.focus=False
        self.last_interval=self.density_key=None
        self.jump_var=tk.StringVar(v.root)
        self.r.configure(bg=PAGE)
        self._header()
        self._navigation()
        self._status()
        self.body=tk.Frame(self.r,bg=PAGE)
        self.body.pack(fill="both",expand=True,padx=10,pady=(10,0))
        self.dock=tk.Frame(self.body,bg=PAPER,width=306,highlightthickness=1,highlightbackground=LINE)
        self.dock.pack_propagate(False)
        self.dock.pack(side="right",fill="y",padx=(10,0))
        self.left=tk.Frame(self.body,bg=TOOL)
        self.left.pack(side="left",fill="both",expand=True)
        self.tools=tk.Frame(self.left,bg=TOOL,padx=8,pady=5)
        self.tools.pack(fill="x")
        self.hints=tk.Frame(self.left,bg=PANEL,padx=11,pady=6)
        self.hints.pack(side="bottom",fill="x")
        self._locator()
        self._plots()

    def _header(self):
        v=self.v
        h=self.header=tk.Frame(self.r,bg=NAVY,padx=14,pady=10)
        h.pack(fill="x")
        label(h,image=self.ui.icon("brand",size=32)).pack(side="left",padx=(0,8))
        label(h,"隧道点云标注",fg=PAPER,size=17,bold=True).pack(side="left")
        label(h,"V5.0",fg=MINT,size=12,bold=True).pack(side="left",padx=(7,14))
        if v.demo:
            label(h," 练习工程 ",fg="#ffda92",size=12).pack(side="left",padx=(0,8))
        tk.Frame(h,bg="#375167",width=1,height=20).pack(side="left",padx=(0,14))
        self.file=label(h,fg="#c7d8e6",anchor="w",width=1)
        self.file.pack(side="left",fill="x",expand=True)
        self.ui.tip(self.file,lambda:f"{v.source}\n{v.src_var.get()}\n{v.frame_var.get()}"
                    if v.cloud is not None else v.src_var.get())
        self.actions=tk.Frame(h,bg=NAVY)
        self.actions.pack(side="right")
        v.open_button=self.ui.button(self.actions,"打开",v.choose_source,icon="open",style="Header",tip="打开 PTS 文件   Ctrl+O")
        v.open_button.pack(side="left",padx=(7,0))

    def _navigation(self):
        v=self.v
        nav=tk.Frame(self.r,bg=PAPER,padx=12,pady=7)
        nav.pack(fill="x")
        for name,title,action,icon,tip in (
                ("prev_button","上一段",lambda:v.step(-1),"left","向前移动一个段宽    ←"),
                ("next_button","下一段",lambda:v.step(1),"right","向后移动一个段宽    →")):
            b=self.ui.button(nav,title,action,icon=icon,tip=tip)
            b.pack(side="left",padx=(0,5))
            setattr(v,name,b)
        label(nav,"段宽").pack(side="left",padx=(8,6))
        cb=ttk.Combobox(nav,textvariable=v.width_var,values=("0.2","0.4","1","2","5"),
                        state="readonly",width=6,font=(FONT,-13))
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>",lambda ev:(v._width_changed(ev),self.r.focus_set()))
        label(nav,"起点 s").pack(side="left",padx=(14,6))
        self.entry=ttk.Entry(nav,textvariable=self.jump_var,width=8,font=("Consolas",-14))
        self.entry.pack(side="left")
        self.entry.bind("<Return>",self.jump)
        self.entry.bind("<Escape>",self.reset_entry)
        self.entry.bind("<FocusIn>",lambda _:self.entry.selection_range(0,"end"))
        self.go=self.ui.button(nav,"定位",self.jump,icon="locate",style="Soft",tone=ACCENT,
                               tip="输入沿程起点后按 Enter，超出范围时停在端点")
        self.go.pack(side="left",padx=(4,11))
        self.range=label(nav,textvariable=v.range_var,fg=ACCENT,bold=True,anchor="w",width=1)
        self.range.pack(side="left",expand=True,fill="x")
        self.ui.tip(self.range,lambda:v.range_var.get()+"   "+v.count_var.get())
        v.scene3d_button=self.ui.button(nav,"三维视图",v.show_scene3d,style="Main",icon="cube",tip="联动查看本段，可按设施单独显示")
        v.scene3d_button.pack(side="right")
        self.noise=self.ui.button(nav,"去噪",lambda:v.auto.run(v.auto.open_noise),icon="filter",tip="预览、还原或导出去噪结果")
        self.noise.pack(side="right",padx=6)
        v.direction_button=self.ui.button(nav,"方向",v.show_direction,icon="cross",style="Flat",tip=lambda:v.frame_var.get())
        v.direction_button.pack(side="right")
        enabled(v.direction_button,False)
        self.count=label(nav,textvariable=v.count_var,fg=INK)
        tk.Frame(self.r,bg=LINE,height=1).pack(fill="x")

    def _status(self):
        v=self.v
        status=tk.Frame(self.r,bg=PAGE,padx=13,height=31)
        status.pack(side="bottom",fill="x")
        status.pack_propagate(False)
        self.ui.style.configure("Load.Horizontal.TProgressbar",thickness=4,background=ACCENT,
                                troughcolor=LINE,borderwidth=0,lightcolor=ACCENT,darkcolor=ACCENT)
        scale=tk.Frame(status,width=52,height=6,bg=LINE)
        scale.pack(side="left",padx=(0,9))
        v.progress=ttk.Progressbar(scale,maximum=100,length=52,style="Load.Horizontal.TProgressbar")
        v.progress.place(relwidth=1,relheight=1)
        state=label(status,textvariable=v.state_var,anchor="w",width=1,size=12)
        state.pack(side="left",fill="x",expand=True)
        self.ui.tip(state,v.state_var.get)
        self.mode_var=tk.StringVar(self.r,value=v.performance)
        self.speed=ttk.Combobox(status,textvariable=self.mode_var,values=MODES,state="readonly",
                                width=8,font=(FONT,-12),cursor="hand2")
        self.speed.pack(side="right",padx=(5,0))
        def performance(_):
            v.change_performance(self.mode_var.get())
            self.r.focus_set()
        self.speed.bind("<<ComboboxSelected>>",performance)
        info=label(status,"性能",size=12,fg=INK)
        info.pack(side="right",padx=(13,0))
        def mode_hint():
            pool=getattr(v.cloud,"_viewer_sections",None)
            memory=pool.used/MIB if pool else 0
            mode="低内存" if v.low_memory else "均衡"
            return (f"当前{mode}模式  ·  最近区段占用 {memory:.1f} MiB\n"
                    "自适应按可用内存选择。均衡会在空闲时预读相邻段。\n"
                    "低内存关闭预读并限制三维点数。标注仍使用全密度原点。")
        self.ui.tip(self.speed,mode_hint)
        self.ui.tip(info,mode_hint)
        self.stats=label(status,size=12,fg=ACCENT)
        self.stats.pack(side="right",padx=(10,0))
        self.document=label(status,size=12)
        self.document.pack(side="right")
        self.csv=tk.Frame(self.r,bg=PAGE,height=1)
        self.csv.pack(side="bottom",fill="x")

    def _locator(self):
        self.strip=cv=tk.Canvas(self.left,bg=TOOL,bd=0,highlightthickness=0,height=48,cursor="hand2")
        cv.pack(side="bottom",fill="x")
        cv.bind("<Configure>",self.draw_strip)
        cv.bind("<Button-1>",self.preview_position)
        cv.bind("<B1-Motion>",self.preview_position)
        cv.bind("<ButtonRelease-1>",self.locate)
        self.ui.tip(cv,"沿程点密度概览  ·  单击定位，拖动后松开切换区段\n绿色框为当前区段，柱高依据概览样本。")

    def draw_strip(self,event=None):
        cv,v=self.strip,self.v
        cv.delete("all")
        if not v.cloud or not v.current_interval:
            return
        lo,hi=v.cloud.s_range
        if hi<=lo:
            return
        data=v.cloud.overview[0]
        key=(id(data),len(data),lo,hi)
        if key!=self.density_key:
            bins=np.histogram(data,bins=200,range=(lo,hi))[0]
            self.density=np.sqrt(bins/max(1,bins.max()))
            self.density_key=key
        w=cv.winfo_width()
        for i,(x,t) in enumerate(((12,f"{lo:.2f}"),(w-12,f"{hi:.2f}"))):
            cv.create_text(x,24,text=t,fill=FOG,anchor="e" if i else "w",font=("Consolas",-12))
        a,b=v.current_interval
        scale=max(1,w-132)
        p,q=[66+scale*(x-lo)/(hi-lo) for x in (a,b)]
        cv.create_line(66,37,w-66,37,fill="#587188")
        for i,h in enumerate(self.density):
            x=66+scale*(i+.5)/len(self.density)
            cv.create_line(x,36,x,35-23*h,fill=MINT if p<=x<=q else "#668198",
                           width=max(1,scale/len(self.density)-1))
        cv.create_rectangle(p,8,max(p+3,q),39,outline=MINT,width=2)
        cv.create_line(p,8,max(p+3,q),8,width=4,fill=MINT)

    def _at(self,event):
        lo,hi=self.v.cloud.s_range
        return lo+(hi-lo)*min(1,max(0,(event.x-66)/max(1,self.strip.winfo_width()-132)))

    def preview_position(self,event):
        if self.v.current_interval:
            cv=self.strip
            cv.delete("marker")
            x=min(max(event.x,66),cv.winfo_width()-66)
            cv.create_line(x,7,x,40,fill=PAPER,tags="marker")
            cv.create_rectangle(x-28,0,x+28,17,outline="",fill=ACCENT,tags="marker")
            cv.create_text(x,8,text=f"{self._at(event):.2f}",font=("Consolas",-12),fill=PAPER,tags="marker")

    def locate(self,event):
        self.strip.delete("marker")
        if self.v.current_interval:
            self._position(self._at(event),True)

    def _position(self,value,center=False):
        v=self.v
        if v.cloud and v.current_interval:
            a,b=v.current_interval
            interval=interval_at(value,v.cloud.s_range,b-a,center)
            if not all(abs(x-y)<1e-9 for x,y in zip(interval,(a,b))):
                v.set_interval(*interval,exact=True)
        self.reset_entry()

    def jump(self,event=None):
        try:
            self._position(self.jump_var.get().strip())
        except ValueError:
            self.v.state_var.set("起点 s 需要有效数字，例如 14.65。按 Esc 恢复当前位置。")
            self.entry.focus_set()
            self.entry.selection_range(0,"end")
        return "break"

    def reset_entry(self,event=None):
        self.jump_var.set(f"{self.v.current_interval[0]:.4f}".rstrip("0").rstrip(".") if self.v.current_interval else "")
        self.r.focus_set()
        return "break"

    def _plots(self):
        v=self.v
        panes=tk.Frame(self.left,bg=EDGE)
        panes.pack(fill="both",expand=True)
        panes.rowconfigure(0,weight=1)
        v._canvas={}
        for i,key in enumerate(("side","cross")):
            panes.columnconfigure(i,weight=1,uniform="plot")
            panel=tk.Frame(panes,bg=PANEL)
            panel.grid(row=0,column=i,sticky="nsew",padx=(i,0))
            head=tk.Frame(panel,bg=PANEL,padx=9,pady=5)
            head.pack(fill="x")
            icon=label(head,image=self.ui.icon(key,size=18))
            icon.pack(side="left",padx=(1,7))
            title=label(head,"横断面",fg=LIGHT,bold=True,size=14)
            title.pack(side="left")
            strip=tk.Frame(panel,bg=PANEL,padx=7,pady=3,height=34)
            strip.pack(fill="x")
            strip.pack_propagate(False)
            if i==0:
                v.side_title=tk.StringVar(self.r,value="侧视 · 全段概览")
                title.configure(textvariable=v.side_title)
                for t,fn,g,tip in (("适配",v.fit_side,"fit","适配侧视图"),
                        ("",lambda:v.side_zoom(.75),"plus","放大侧视图"),
                        ("",lambda:v.side_zoom(1/.75),"minus","缩小侧视图")):
                    self.ui.button(head,t,fn,icon=g,style="Plot",tip=tip).pack(side="right")
                v.side_buttons={}
                for mode,t in (("overview","全段"),("section","本段"),("left","左壁"),("right","右壁"),("custom","框取壁带")):
                    fn=v.reset_side if mode=="overview" else v.pick_side_band if mode=="custom" else lambda m=mode:v.set_side_mode(m)
                    btn=self.ui.button(strip,t,fn,style="Plot",tip="回到概览并浏览" if mode=="overview" else "在横断面拖框选取壁带" if mode=="custom" else "")
                    btn.pack(side="left",padx=1)
                    v.side_buttons[mode]=btn
            else:
                self.ui.button(head,"适配",v.reset_cross,icon="fit",style="Plot",tip="显示整个断面").pack(side="right")
                for side,t in (("left","←  右壁  −u"),("right","+u  左壁  →")):
                    label(strip,t,fg=MINT,size=12).pack(side=side,padx=6)
                label(strip,"面向增程",fg=FOG,size=12).pack(expand=True)
            coord=label(head,fg=FOG,size=12)
            coord.pack(side="left",padx=8)
            cv=tk.Canvas(panel,bg="#0c161f",highlightthickness=0,bd=0,cursor="crosshair" if not i else "fleur")
            cv.pack(fill="both",expand=True)
            v._canvas[key]=cv
            cv.bind("<Configure>",lambda e,k=key:v._view_resized(k))
            cv.bind("<MouseWheel>",lambda e,k=key:v._zoom(k,e))
            cv.bind("<Double-Button-1>",lambda e,k=key:v._double_click(k,e))
            cv.bind("<Motion>",lambda e,k=key,l=coord:self.coordinates(e,k,l))
            cv.bind("<Leave>",lambda e,l=coord:l.configure(text=""))
            self.ui.tip(title,(v.side_hint if not i else v.cross_hint).get)
        v.side_canvas,v.cross_canvas=v._canvas.values()

    def coordinates(self,event,k,l):
        v=self.v
        text=""
        if v._bound[k] and event.widget.winfo_width()>435 and k in v._image:
            if 58<=event.x<58+v._image[k].width() and 18<=event.y<18+v._image[k].height():
                x,y=v._world(k,event.x,event.y)
                text=f"{'s' if k=='side' else 'u'} {x:.3f}   h {y:.3f}"
        l.configure(text=text)

    def mount_editor(self,e):
        self.e=e
        ui,v=self.ui,self.v
        e.save_button=ui.button(self.actions,"保存",e.save,icon="save",style="Header",tip="保存已确认标签和位置   Ctrl+S\n黄色选区请用「存草稿」保留。")
        e.save_button.pack(side="left",padx=(6,0))
        from .augment_ui import Augmentation
        v.augmentation=Augmentation(v)
        self.augment=self.ui.button(self.actions,"数据增强",v.augmentation.open,icon="layers",style="Header",
                                    tip="预览变换，批量生成训练样本   Ctrl+G")
        self.augment.pack(side="left",padx=(6,0))
        e.exporter=ExportPanel(e,self.csv,self.actions)
        self.tasks=ui.button(self.actions,"任务与复核",lambda:self.workflow("open"),icon="tasks",style="Main",
                             tip="管理任务、审核标注与正式发布")
        self.tasks.pack(side="left",padx=(7,0))
        ui.button(self.actions,"",self.help,style="Header",icon="keyboard",size=18,tip="操作说明与快捷键   F1").pack(side="left",padx=(7,0))
        self.modes={}
        self.ops={}
        self.compactable=[]
        def tool(name,icon,cmd,tip,compact=False):
            b=ui.button(self.tools,name,cmd,icon=icon,style="Tool",tip=tip,size=17)
            b.pack(side="left",padx=1)
            if compact:
                self.compactable.append((b,b["text"]))
            return b
        def rule():
            tk.Frame(self.tools,bg="#395169",width=1,height=19).pack(side="left",padx=6)
        for mode,title,icon,tip in (("browse","浏览","pointer","浏览定位   V"),("box","双图框选","box","侧视和断面各画一框，取交集   B"),
                                    ("pipe","圈管线","pipe","从断面管心向外拖动   C")):
            self.modes[mode]=tool(title,icon,lambda m=mode:self.mode(m),tip)
        rule()
        for op,title,icon,key in (("replace","替换","replace","R"),("add","加点","plus","A"),("subtract","减点","minus","D")):
            self.ops[op]=tool(title,icon,lambda o=op:self.operation(o),f"{title}选区   {key}")
        rule()
        e.undo_button=tool("","undo",e.undo,"撤销   Ctrl+Z")
        e.redo_button=tool("","redo",e.redo,"重做   Ctrl+Y")
        e.clear_button=tool("取消选区","close",self.cancel,"先取消未完成手势，再取消选区   Esc",True)
        self.fit_button=tool("适配候选","fit",lambda:self.workflow("fit"),"两幅视图对准当前黄色候选   F",True)
        self.expand=ui.button(self.tools,"",self.toggle_focus,icon="expand",style="Tool",tip="收起或展开右侧面板   F11")
        self.expand.pack(side="right")
        self.tools.bind("<Configure>",self.resize_tools)
        for text,color in (("重叠",CONFLICT_COLOR),("候选",SELECTION_COLOR)):
            label(self.hints,text=" "+text,image=ui.icon("swatch",color,12),compound="left",
                  fg=FOG,size=12).pack(side="right",padx=(9,0))
        self.hint=label(self.hints,fg=LIGHT,size=12,anchor="w",width=1)
        self.hint.pack(side="left",fill="x",expand=True)
        ui.tip(self.hint,lambda:"\n".join((e.hint.get(),v.side_hint.get(),v.cross_hint.get())))
        self.inspector=Inspector(self,self.dock,e)

    def resize_tools(self,event):
        compact=event.width<795
        if getattr(self,"compact",None)!=compact:
            self.compact=compact
            for b,name in self.compactable:
                b.configure(text="" if compact else name)
            for b in (*self.ops.values(),*self.modes.values()):
                b.configure(padding=(3 if compact else 7,6))

    def export_button(self,panel):
        menu=tk.Menu(self.r,tearoff=False,bg=PAPER,fg=INK,activebackground=ACCENT,activeforeground=PAPER,font=(FONT,-14))
        menu.add_command(label="快速导出 CSV    含未审及未保存的标签",command=panel.start)
        menu.add_command(label="数据增强          生成训练样本 NPZ / PTS",command=self.augment.invoke)
        menu.add_separator()
        def release():
            w=self.v.workflow
            def publish():
                w.open()
                w.release()
            w.run(publish)
        menu.add_command(label="正式发布          仅限已保存且已通过的任务",command=release)
        def show():
            menu.tk_popup(btn.winfo_rootx(),btn.winfo_rooty()+btn.winfo_height()+3)
        btn=self.ui.button(self.actions,"导出 ▾",show,style="Header",icon="export",tip="选择快速导出或正式发布")
        btn.pack(side="left",padx=(6,0))
        return btn

    def workflow(self,name):
        w=self.v.workflow
        w.run(self.e.compare if name=="compare" else getattr(w,name))

    def mount_auto(self,a):
        self.a=a
        self.inspector.build(a)

    def finish(self):
        v,e,a,w=self.v,self.e,self.a,self.v.workflow
        self.stats.configure(textvariable=w.summary)
        for var in (v.src_var,v.range_var,v.count_var,v.side_hint,e.stats,e.summary,e.mode_var,e.op_var,
                    e.category_var,e.hint,a.info,w.stats,a.area):
            var.trace_add("write",self.request_refresh)
        self._keys()
        self.r.bind("<Configure>",self.resize,add="+")
        self.r.bind("<ButtonPress-1>",self.restore_focus,add="+")
        self.ready=True
        self.request_refresh()

    def restore_focus(self,event):
        if event.widget.winfo_class() in ("Canvas","Frame","Label","TButton"):
            self.r.focus_set()

    def resize(self,event):
        if event.widget!=self.r:
            return
        wide=event.width>=1110
        if getattr(self,"wide",None)!=wide:
            self.wide=wide
            self.dock.configure(width=310 if wide else 286)
            if wide:
                self.count.pack(side="right",padx=(4,12))
            else:
                self.count.pack_forget()
        self.request_refresh()

    def toggle_focus(self):
        self.focus=not self.focus
        if self.focus:
            self.dock.pack_forget()
        else:
            self.dock.pack(side="right",fill="y",padx=(10,0),before=self.left)
        self.expand.configure(image=self.ui.icon("restore" if self.focus else "expand",LIGHT))

    def set_page(self,page):
        if self.focus:
            self.toggle_focus()
        self.inspector.set_page(page)

    def mode(self,mode):
        if self.e._drawing() or (mode=="pipe" and self.a.active and self.a.active["category"]!=1):
            return
        self.e.set_mode(mode)
        if mode!="browse" and not self.a.active:
            self.set_page("manual")

    def operation(self,op):
        if self.e._drawing():
            return
        if self.e.mode=="browse":
            self.mode("box")
        self.e.set_op(op)

    def cancel(self):
        e,a=self.e,self.a
        if e._drawing():
            e.undo()
        elif (a.active and e.candidate is a.initial_mask) or not e.n:
            e.clear()
        elif messagebox.askyesno("取消选区","放弃当前黄色选区和修边？可先存草稿，再从草稿恢复。",default="no",parent=self.r):
            e.clear()

    def request_refresh(self,*_):
        if self.ready and self.timer is None and not self.v._closed:
            self.timer=self.r.after_idle(self.refresh)

    def refresh(self):
        self.timer=None
        v,e,a=self.v,self.e,self.a
        self.file.configure(text=v.src_var.get() if getattr(self,"wide",True) or v.cloud is None else v.source.name)
        busy=a.worker or a.pending
        drawing=e._drawing()
        for group,selected in ((self.modes,e.mode),(self.ops,e.operation() if e.mode!="browse" else None)):
            for k,b in group.items():
                active=k==selected
                style="ToolOn.TButton" if active else "Tool.TButton"
                if b.cget('style')!=style:
                    b.configure(style=style)
                enabled(b,not drawing and not (k=="pipe" and a.active and a.active["category"]!=1))
        ready=e._state_ready()
        enabled(self.tasks,e.store is not None)
        enabled(self.fit_button,ready and e.n and not drawing)
        enabled(self.noise,ready and not busy and not drawing)
        enabled(self.augment,ready and not busy and not drawing)
        enabled(v.scene3d_button,ready)
        enabled(self.go,v.current_interval is not None)
        edited=e.store is not None and e.store.dirty
        self.document.configure(text="●  未保存" if edited else "已保存" if e.store is not None and e.store.generation else "",
                                fg="#ae590c" if edited else MUTED)
        hint=e.hint.get()
        if v._picking_band:
            hint="在横断面拖框选择壁带，Esc 取消。"
        elif e.rects:
            hint="请在"+("横断面" if "side" in e.rects else "侧视图")+"画第二个框，Esc 仅取消本次框选。"
        elif a.active:
            hint="双图框选修边  ·  A 加点   D 减点   F 适配候选   K 跳过   Ctrl+Enter "+("应用去噪" if a.noise_preview else "通过")
        elif e.mode=="browse" and hint.startswith("选择“圈管线"):
            hint="单击下方密度条定位  ·  滚轮缩放，右键平移  ·  F1 查看快捷键"
        self.hint.configure(text=hint)
        key=(id(v.cloud),v.current_interval,id(v.cloud.overview[0]) if v.cloud else None)
        if self.last_interval!=key:
            self.last_interval=key
            if self.r.tk.call("focus")!=str(self.entry):
                self.jump_var.set(f"{v.current_interval[0]:.4f}".rstrip("0").rstrip(".") if v.current_interval else "")
            self.draw_strip()
        self.inspector.refresh()

    def confirm(self):
        """A hidden manual selection must never be committed from the auto tab."""
        if self.e._drawing():
            return
        if self.a.active:
            if self.inspector.active is self.a.active and self.a._drawn():
                self.a.accept_button.invoke()
        elif self.inspector.current=="manual" and self.inspector.page=="manual":
            self.e.commit_button.invoke()
        elif self.e.n:
            self.set_page("manual")

    def _keys(self):
        e,v,a=self.e,self.v,self.a
        self.pressed=set()
        def call(ev,fn,once):
            if ev.widget.winfo_class() in ("Entry","TEntry","Text","TCombobox","Spinbox","TSpinbox"):
                return
            if once:
                if ev.keycode in self.pressed:
                    return "break"
                self.pressed.add(ev.keycode)
            fn()
            return "break"
        def bind(key,fn,once=False):
            self.r.bind("<"+key+">",lambda ev:call(ev,fn,once))
        self.r.bind("<KeyRelease>",lambda ev:self.pressed.discard(ev.keycode),add="+")
        self.r.bind("<FocusOut>",lambda ev:self.pressed.clear() if ev.widget==self.r else None,add="+")
        for key,fn in (("Left",lambda:v.step(-1)),("Right",lambda:v.step(1)),("Control-o",v.choose_source),
                       ("Control-s",e.save_button.invoke),("Control-z",e.undo_button.invoke),("Control-y",e.redo_button.invoke),
                       ("Control-Shift-S",lambda:self.workflow("save_draft")),("F1",self.help),("f",self.fit_button.invoke)):
            bind(key,fn)
        for key,b in zip(("v","b","c","r","a","d"),[*self.modes.values(),*self.ops.values()]):
            bind(key,b.invoke)
        for k in range(1,8):
            bind(f"Alt-Key-{k}",a.starts[k-1].invoke,True)
        bind("Control-g",self.augment.invoke,True)
        bind("Escape",self.cancel,True)
        bind("F11",self.toggle_focus,True)
        bind("k",a.skip_button.invoke,True)
        bind("Control-Return",self.confirm,True)

    def help(self):
        if self.help_window:
            self.help_window.lift()
            return
        top=self.help_window=tk.Toplevel(self.r,bg=PAPER,padx=22,pady=18)
        top.title("操作指南  ·  V5.0")
        top.resizable(False,False)
        top.transient(self.r)
        def close(*_):
            self.help_window=None
            top.destroy()
        top.protocol("WM_DELETE_WINDOW",close)
        top.bind("<Escape>",close)
        label(top,"操作指南",fg=INK,size=19,bold=True).pack(anchor="w")
        label(top,"先定位区段，再选设施预标。逐项核对黄色候选，通过后保存并锁定。").pack(anchor="w",pady=(6,16))
        for key,action in (
            ("←   →   /   起点 + Enter","换段或精确定位。也可在下方沿程密度条上单击或拖动。"),
            ("Alt + 1 至 7","依次预标管线、支架、箱柜、衬砌、轨道、轨枕、道床。"),
            ("V   /   B   /   C","浏览、双图框选、圈管线。双图框选取两个矩形的交集。"),
            ("R   /   A   /   D","替换、增加、减去候选。先选操作，再画框。"),
            ("F   /   F11","适配候选、收起或展开右侧面板。滚轮缩放，右键拖动。"),
            ("Ctrl + G","数据增强。对比原图和增强副本，输出独立训练样本。"),
            ("右下角「性能」","内存紧张时选低内存。拖动预览结束后自动恢复清晰图像。"),
            ("Ctrl + Enter   /   K","自动复核时通过或跳过。手工标注时 Ctrl+Enter 确认选区。"),
            ("Esc   /   Ctrl + Z、Y","取消当前手势或选区、撤销、重做。"),
            ("Ctrl + Shift + S","将当前候选保存为草稿。可在手动标注页重新载入。"),
            ("Ctrl + O   /   Ctrl + S","打开 PTS、保存已确认的标签。正式发布只读取已通过任务。")):
            row=tk.Frame(top,bg=PAPER,pady=6)
            row.pack(fill="x")
            label(row,key,fg=ACCENT,bold=True,width=21,anchor="w").pack(side="left")
            label(row,action,fg=INK).pack(side="left")
        self.ui.button(top,"知道了",close,style="Main").pack(anchor="e",pady=(12,0))

    def close(self):
        self.ready=False
        self.ui.cancel_tip()
        if self.timer is not None:
            self.r.after_cancel(self.timer)
            self.timer=None
