"""Contextual controls for prelabelling, manual selection and individual review."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from .auto_jobs import FACILITIES, PRIMARY, NAMES, RANGES, NOTES
from .selection import CLASS_COLORS, SELECTION_COLOR
from .ui_theme import FONT, PAPER, INK, ACCENT, MUTED, LINE, PAGE, SOFT


def _frame(parent,**kw):
    return tk.Frame(parent,bg=PAPER,**kw)


def _text(parent,text="",*,size=13,bold=False,color=MUTED,**kw):
    return tk.Label(parent,text=text,bg=parent["bg"],fg=color,font=(FONT,-size,"bold" if bold else "normal"),
                    anchor="w",justify="left",bd=0,padx=0,pady=0,**kw)


def _enabled(button,ok):
    button.state(["!disabled" if ok else "disabled"])


def _rule(parent):
    tk.Frame(parent,height=1,bg=LINE).pack(fill="x",pady=9)


class Inspector:
    def __init__(self,desk,parent,e):
        self.desk,self.ui,self.v,self.e=desk,desk.ui,desk.v,e
        self.page="auto"
        self.active=self.previous_mask=self.row_key=None
        self.shell=_frame(parent,padx=13,pady=11)
        self.shell.pack(expand=True,fill="both")
        tabs=_frame(self.shell)
        tabs.pack(fill="x")
        self.tabs={}
        self.pages={}
        for idx,(key,title,icon) in enumerate((("auto","自动预标","spark"),("manual","手动标注","manual"))):
            tabs.columnconfigure(idx,weight=1,uniform="tab")
            b=self.ui.button(tabs,title,lambda k=key:desk.set_page(k),style="Quiet",icon=icon)
            b.grid(row=0,column=idx,sticky="ew",padx=(idx*3,3-idx*3))
            self.tabs[key]=b
        self.tray=_frame(self.shell)
        self.tray.pack(side="bottom",fill="x")
        self.workspace=_frame(self.shell)
        self.workspace.pack(fill="both",expand=True,pady=(10,0))
        self.workspace.bind("<Configure>",self._resize)
        for name in ("auto","manual","review"):
            self.pages[name]=_frame(self.workspace)
        self.current=None
        self._manual()

    def _grid(self,parent,manual):
        grid=_frame(parent)
        grid.pack(fill="x",pady=(6,0))
        buttons={}
        for col in (0,1):
            grid.columnconfigure(col,weight=1,uniform="facility")
        for i,k in enumerate((*sorted(FACILITIES),0)):
            if manual:
                title=NAMES[k] if k else "清除标签"
                fn=lambda kind=k:self.choose(kind)
                tip="设为“"+title+"”的手工目标类别"
            elif k:
                title=NAMES[k]
                fn=lambda kind=k:self.a.run(lambda:self.a.start((kind,)))
                tip=f"仅预标{title}    Alt+{k}"
            else:
                title="基础三类"
                fn=lambda:self.a.run(lambda:self.a.start(PRIMARY))
                tip="一起预标管线、衬砌、轨道"
            b=self.ui.button(grid,title,fn,style="Tile",icon="swatch" if k else "close" if manual else "layers",
                             tone=CLASS_COLORS.get(k,MUTED),tip=tip,size=15)
            b.grid(row=i//2,column=i%2,sticky="ew",padx=(3*(i%2),3*(1-i%2)),pady=3)
            buttons[k]=b
        return buttons

    def _manual(self):
        ui,v,e=self.ui,self.v,self.e
        page=self.pages["manual"]
        buttons=_frame(page)
        buttons.pack(side="bottom",fill="x",pady=(5,0))
        e.replace_button=ui.button(buttons,"改类…",lambda:e.commit(overwrite=True),tip="覆盖可修改的异类标签，需二次确认")
        e.replace_button.pack(side="right",padx=(6,0),fill="y")
        e.commit_button=ui.button(buttons,"只补未标",e.commit,style="Brand",tip="提交手动选区   Ctrl+Enter\n不覆盖其他类别或复核锁定的点。")
        e.commit_button.pack(side="left",expand=True,fill="x")
        _text(page,"目标类别",size=14,bold=True,color=INK).pack(fill="x")
        self.classes=self._grid(page,True)
        _rule(page)
        self.manual_count=_text(page,size=16,bold=True,color=INK)
        self.manual_count.pack(fill="x")
        self.manual_stats=_text(page,size=12,color=ACCENT,wraplength=250)
        self.manual_stats.pack(fill="x",pady=(3,6))
        self.manual_view=_text(page,size=12)
        self.manual_view.pack(fill="x")
        self.manual_hint=_text(page,textvariable=e.hint,size=12,wraplength=252)
        self.manual_hint.pack(fill="x",pady=(1,7))
        ui.tip(self.manual_hint,e.hint.get)
        extras=_frame(page)
        self.extras=extras
        extras.pack(fill="x")
        for col in (0,1):
            extras.columnconfigure(col,weight=1,uniform="extra")
        for i,(title,cmd,tip) in enumerate((
            ("智能点选本段",v.open_sam_trial,"智能点选试验，保留人工确认"),
            ("向前追踪",lambda:self.desk.workflow("track"),"试用 · 基于选区生成相邻区段草稿"),
            ("候选对比",lambda:self.desk.workflow("compare"),"比较基准和修边后的选区"),
            ("邻管示例",v.show_pipe_example,"在十号线 BLK360 中定位相邻管线"))):
            b=ui.button(extras,title,cmd,tip=tip,style="Quiet")
            b.grid(row=i//2,column=i%2,sticky="ew",padx=(3*(i%2),3*(1-i%2)),pady=2)
            if i==0:
                v.sam_button=b
            elif i==3:
                v.example_button=b
            _enabled(b,False)
            if i==1:
                self.track=b
            if i==2:
                self.compare=b

    def build(self,a):
        self.a=a
        ui=self.ui
        _rule(self.tray)
        self.queue=ui.button(self.tray,"复核队列",lambda:a.run(a.open_queue),icon="queue",style="Soft",
                             tone=ACCENT,tip="按批次、处理状态和设施筛选历史结果")
        self.queue.pack(side="left",fill="x",expand=True)
        self.draft=ui.button(self.tray,"存草稿",lambda:self.desk.workflow("save_draft"),style="Flat",
                            tip="保存当前黄色选区   Ctrl+Shift+S")
        self.draft.pack(side="left",padx=(4,0))
        self.restore=ui.button(self.tray,"恢复草稿",lambda:self.desk.workflow("show_drafts"),style="Flat")
        self.restore.pack(side="left")
        self._auto()
        self._review()

    def _auto(self):
        page=self.pages["auto"]
        a,ui=self.a,self.ui
        _text(page,"预标范围",size=14,color=INK,bold=True).pack(fill="x",pady=(3,7))
        self.range=ttk.Combobox(page,textvariable=a.area,values=RANGES,state="readonly",font=(FONT,-14))
        self.range.pack(fill="x")
        self.range.bind("<<ComboboxSelected>>",lambda _:self.v.root.focus_set())
        self.range_hint=_text(page,size=12)
        self.range_hint.pack(fill="x",pady=(6,0))
        _rule(page)
        _text(page,"选择设施",size=14,color=INK,bold=True).pack(fill="x")
        self.kinds=self._grid(page,False)
        a.starts=list(self.kinds.values())
        b=ui.button(page,"七类一起预标",lambda:a.run(lambda:a.start(FACILITIES)),style="Brand",
                    icon="spark",size=18,tip="生成七类候选，逐项复核。全程保留已有标签。")
        b.pack(fill="x",pady=(9,0))
        a.starts.append(b)
        self.info_panel=tk.Frame(page,bg=PAGE,padx=10,pady=9)
        self.info_panel.pack(fill="x",pady=(12,0))
        self.info_title=_text(self.info_panel,"预标提示",size=13,bold=True,color=INK)
        self.info_title.pack(fill="x")
        note=_text(self.info_panel,textvariable=a.info,size=12,wraplength=232)
        note.pack(fill="x",pady=(5,0))
        ui.tip(self.info_panel,a.info.get)
        ui.tip(note,a.info.get)
        self.busy=_frame(self.shell)
        a.stop_button=ui.button(self.busy,"停止",a.stop_job,style="Base")
        a.stop_button.pack(side="right")
        note=_text(self.busy,textvariable=a.info,size=12,color=ACCENT,wraplength=184)
        note.pack(fill="x",side="left",expand=True)
        ui.tip(note,a.info.get)

    def _review(self):
        a,ui=self.a,self.ui
        page=self.pages["review"]
        self.decisions=_frame(page)
        self.decisions.pack(side="bottom",fill="x")
        bar=_frame(self.decisions)
        bar.pack(side="bottom",fill="x")
        a.skip_button=ui.button(bar,"跳过",lambda:a.run(a.skip),style="Base",icon="skip",tip="保留在复核队列   K")
        a.skip_button.pack(side="right",fill="y",padx=(6,0))
        a.accept_button=ui.button(bar,"通过并下一项",lambda:a.run(a.accept),style="Brand",icon="check",
                                  tip="确认、保存并锁定当前项，再查看下一项   Ctrl+Enter")
        a.accept_button.pack(side="left",fill="x",expand=True)
        second=_frame(self.decisions)
        second.pack(fill="x",pady=(4,6))
        self.later=ui.button(second,"存为待审",self.e.commit,tip="保存为待复核的任务，暂不锁定")
        self.later.pack(side="left",expand=True,fill="x")
        self.diff=ui.button(second,"修边对比",lambda:self.desk.workflow("compare"),style="Flat",
                            tip="查看原始候选与当前修边之间的差异，可定位到分歧点")
        self.diff.pack(side="left",expand=True,fill="x")
        self.exit=ui.button(second,"退出复核",self.desk.cancel,style="Flat",tip="保留队列，返回自动预标页")
        self.exit.pack(side="right",expand=True,fill="x")
        self.card=tk.Frame(page,bg=SOFT,padx=10,pady=8)
        self.card.pack(fill="x")
        upper=tk.Frame(self.card,bg=SOFT)
        upper.pack(fill="x")
        self.name=_text(upper,size=16,bold=True,color=INK)
        self.name.pack(side="left")
        self.pos=_text(upper,color=ACCENT,size=12)
        self.pos.pack(side="right")
        self.count=_text(self.card,size=21,color=ACCENT,bold=True)
        self.count.pack(fill="x",pady=(4,0))
        self.summary=_text(self.card,size=12,color="#2b655e",wraplength=239)
        self.summary.pack(fill="x",pady=(2,0))
        self.visibility=_text(page,size=12)
        self.visibility.pack(fill="x",pady=(6,0))
        ui.tip(self.visibility,self.v.workflow.stats.get)
        self.note=_text(page,size=12,wraplength=250)
        ui.tip(self.note,a.info.get)
        ui.tip(self.card,a.info.get)
        self.row_head=_text(page,"本段候选",size=13,bold=True,color=INK)
        self.row_head.pack(fill="x",pady=(8,3))
        self.list=_frame(page)
        self.list.pack(fill="both",expand=True)
        self.rows=[]
        for i in range(7):
            b=ui.button(self.list,"",lambda j=i:a.run(lambda:self.select(j)),style="Tile",compound="left")
            self.rows.append(b)

    def _resize(self,event):
        short=event.height<516
        if getattr(self,"short",None)==short:
            return
        self.short=short
        self.desk.request_refresh()

    def set_page(self,page):
        if page not in ("manual","auto"):
            raise ValueError(page)
        e,a=self.e,self.a
        if a.active:
            if page=="auto":
                return
            if e._drawing():
                e.hint.set("请先完成当前手势或按 Esc 取消。")
                return
            if e.candidate is a.initial_mask:
                e.clear()
            elif not a._leave():
                return
        self.page=page
        if page=="manual" and not e.n and not e._drawing():
            if e.mode=="browse":
                e.set_mode("box")
            e.set_op("replace")
        self.desk.request_refresh()

    def choose(self,kind):
        e=self.e
        if self.a.active or e._drawing():
            return
        if e.mode=="browse" or e.mode=="pipe" and kind!=1:
            e.set_mode("box")
        e.set_class(kind)
        if not e.n:
            e.set_op("replace")

    def select(self,index):
        a,e=self.a,self.e
        if not a.active:
            return
        a._free()
        row=self.segment[index]
        if row==a.active:
            if e.n:
                self.desk.workflow("fit")
            return
        if a._state(row) not in ("待核对","已跳过"):
            return
        if not len(a._fresh(a.folder,row)):
            raise ValueError("本条已无可新增点，原候选保持不变。")
        if e.candidate is a.initial_mask:
            e.clear()
        elif not a._leave():
            return
        a.review_kind=None
        a._go(row)

    def _review_info(self,ready,drawing,busy,short):
        a,e=self.a,self.e
        row=a.active
        k=row["category"]
        total=len(a.data["rows"])
        ix=row["index"]
        n=len(a.data["categories"])
        start=ix//n*n
        key=(id(row),a.review_kind,short,e.store.revision)
        if self.row_key!=key:
            self.row_key=key
            self.segment=a.data["rows"][start:start+n]
            self.name.configure(text=NAMES[k]+"复核")
            self.pos.configure(text=f"第 {ix+1} / {total} 项")
            note=row["details"][NOTES[k]]
            self.note.configure(text=note[:35]+"…" if len(note)>36 and n>3 else note)
            if not short or n<=3:
                self.note.pack(before=self.row_head,fill="x",pady=(7,0))
            else:
                self.note.pack_forget()
            self.row_head.configure(text="本段候选   ·   按类别复核中" if a.review_kind is not None else "本段候选")
            self.targets=[]
            for j,b in enumerate(self.rows):
                if j>=len(self.segment):
                    b.pack_forget()
                    continue
                other=self.segment[j]
                kind=other["category"]
                state=a._state(other)
                current=ix==other["index"]
                status="复核中" if current else "待核对" if state=="待核对" else state
                title=f"  {NAMES[kind]}     {other['count']:>8,} 点     {status}"
                b.configure(text=title,image=self.ui.icon("swatch",CLASS_COLORS.get(kind,SELECTION_COLOR),14),
                            style="TileOn.TButton" if current else "Tile.TButton",padding=(4,2 if short else 5))
                b.pack(fill="x",pady=1 if short else 2)
                self.targets.append(current or state in ("待核对","已跳过"))
            if not k:
                self.later.pack_forget()
            elif not self.later.winfo_manager():
                self.later.pack(side="left",expand=True,fill="x",before=self.diff)
        for b,target in zip(self.rows,self.targets):
            _enabled(b,target and not drawing and not busy)
        self.count.configure(text=f"{e.n:,} 点"+("  ·  已修边" if e.candidate is not a.initial_mask else ""))
        self.summary.configure(text=e.summary.get() or "候选已空，撤销修边或跳过本项。")
        notice=self.v.workflow.stats.get().replace("候选在视野外   侧视 0  ·  断面 0","全部候选均在两幅视图内")
        self.visibility.configure(text="请先完成框选或按 Esc" if drawing else notice if a.visible else "正在更新两幅视图…",
                                  fg="#a75c12" if "视野外" in notice else MUTED)
        available=ready and a.visible and not drawing and not busy
        _enabled(a.skip_button,available)
        _enabled(a.accept_button,available and e.n and (not k or e.class_id()==k))
        _enabled(self.later,available and k and e.n and e.class_id()==k)
        _enabled(self.diff,available and e.n and e.candidate is not a.initial_mask)
        _enabled(self.exit,not drawing)

    def refresh(self):
        e,a=self.e,self.a
        ready=e._state_ready()
        drawing=e._drawing()
        busy=bool(a.worker or a.pending)
        short=getattr(self,"short",False)
        if a.active is not self.active:
            self.active=a.active
            self.row_key=None
            self.page="auto"
            if a.active and self.desk.focus:
                self.desk.toggle_focus()
        elif not a.active and e.n and e.candidate is not self.previous_mask:
            self.page="manual"
        self.previous_mask=e.candidate
        name="review" if a.active else self.page
        if self.current!=name:
            if self.current:
                self.pages[self.current].pack_forget()
            self.pages[name].pack(fill="both",expand=True)
            self.current=name
            for k,b in self.tabs.items():
                b.configure(style="Main.TButton" if k==self.page else "Quiet.TButton",
                            image=self.ui.icon("spark" if k=="auto" else "manual",PAPER if k==self.page else MUTED))
        if a.worker and not self.busy.winfo_manager():
            self.busy.pack(side="bottom",before=self.workspace,fill="x",pady=(6,0))
        elif not a.worker:
            self.busy.pack_forget()
        for b in a.starts:
            _enabled(b,ready and not busy and not drawing)
        _enabled(self.queue,e.store is not None and not busy and not drawing)
        _enabled(self.draft,ready and e.n and not a.noise_preview and not drawing)
        _enabled(self.restore,e.store is not None and e.store.drafts and not drawing)
        _enabled(self.track,ready and not drawing)
        _enabled(self.compare,ready and not drawing and e.n)
        pad=(6,(3 if name=="manual" else 5) if short else 10)
        if getattr(self,"_last_pad",None)!=pad:
            for b in [*self.kinds.values(),*self.classes.values()]:
                b.configure(padding=pad)
            self._last_pad=pad
        if a.active:
            self._review_info(ready,drawing,busy,short)
        elif name=="manual":
            for k,b in self.classes.items():
                style="TileOn.TButton" if k==e.class_id() else "Tile.TButton"
                if b.cget('style')!=style:
                    b.configure(style=style)
                _enabled(b,not drawing)
            self.manual_count.configure(text=f"已选 {e.n:,} 点")
            self.manual_stats.configure(text=e.summary.get() or "手工提交后，按 Ctrl+S 保存标签。")
            notice=self.v.workflow.stats.get()
            outside=notice.startswith("候选在视野外") and not notice.endswith("侧视 0  ·  断面 0")
            if e.n and outside:
                self.manual_view.configure(text=notice,fg="#a75c12")
                self.manual_view.pack(fill="x",before=self.manual_hint)
            else:
                self.manual_view.pack_forget()
            self.manual_hint.configure(height=1 if short else 3,wraplength=255 if short else 278)
        else:
            self.range_hint.configure(text={
                RANGES[0]:"当前区段全部原点，忽略侧视壁带",
                RANGES[1]:"仅在当前壁带内生成候选",
                RANGES[2]:"从当前位置开始，连续处理五段",
                RANGES[3]:"整份点云分段处理，开始前需确认"
            }.get(a.area.get(),""))
            self.info_title.configure(text="处理中" if busy else f"手动选区 {e.n:,} 点，请先处理或存草稿" if e.n else "预标提示")
            self.info_panel.configure(pady=4 if short else 9)
