"""Shared Tk palette, scalable line icons and keyboard-aware command buttons."""
from __future__ import annotations

import struct
import tkinter as tk
from tkinter import ttk
import zlib

import numpy as np

FONT = "Microsoft YaHei UI"
PAGE, PAPER, INK, MUTED, LINE = "#f2f5f9", "#ffffff", "#182b40", "#586c81", "#dae3eb"
ACCENT, MINT, SOFT = "#087f74", "#59e1c4", "#def5ef"
NAVY, TOOL, PANEL, EDGE = "#14263a", "#1a2e42", "#112233", "#2c4257"
FOG, LIGHT = "#a8bdce", "#edf5fb"

# Each polyline is drawn on a 24-unit grid. A three-value item is a circle.
_PATHS = {
    "open": [(2,18,2,5,9,5,11,8,21,8,21,11),(2,19,5,11,23,11,20,19,2,19)],
    "save": [(4,3,17,3,21,7,21,21,3,21,3,3,4,3),(7,3,7,10,16,10,16,3),(7,20,7,14,17,14,17,20)],
    "export": [(12,2,12,15),(7,10,12,15,17,10),(3,14,3,20,21,20,21,14)],
    "layers": [(2,7,12,2,22,7,12,12,2,7),(2,12,12,17,22,12),(2,17,12,22,22,17)],
    "cube": [(12,2,21,7,21,17,12,22,3,17,3,7,12,2),(3,7,12,12,21,7),(12,12,12,22)],
    "filter": [(3,6,7,6),(12,6,21,6),(3,17,12,17),(17,17,21,17),(9.5,6,2.5),(14.5,17,2.5)],
    "tasks": [(2,6,4,8,8,4),(11,6,21,6),(2,13,4,15,8,11),(11,13,21,13),(3,20,7,20),(11,20,21,20)],
    "queue": [(4,4,20,4,20,20,4,20,4,4),(8,8,16,8),(8,12,16,12),(8,16,12,16)],
    "left": [(15,5,8,12,15,19)], "right": [(9,5,16,12,9,19)],
    "pointer": [(4,3,20,12,13,13,10,21,4,3)],
    "box": [(3,9,3,4,8,4),(16,4,21,4,21,9),(21,15,21,20,16,20),(8,20,3,20,3,15)],
    "pipe": [(11,13,8),(11,13,20,4),(19,4,21,4,21,6)],
    "plus": [(4,12,20,12),(12,4,12,20)], "minus": [(4,12,20,12)],
    "replace": [(5,5,19,5,19,19,5,19,5,5)],
    "undo": [(9,4,3,10,9,16),(4,10,14,10,18,11,20,14,20,19)],
    "redo": [(15,4,21,10,15,16),(20,10,10,10,6,11,4,14,4,19)],
    "fit": [(3,9,3,3,9,3),(15,3,21,3,21,9),(21,15,21,21,15,21),(9,21,3,21,3,15),(12,12,3)],
    "expand": [(13,4,20,4,20,11),(4,13,4,20,11,20),(20,4,13,11),(4,20,11,13)],
    "restore": [(20,11,13,11,13,4),(4,13,11,13,11,20),(20,4,13,11),(4,20,11,13)],
    "spark": [(10,4,12.6,10.4,19,13,12.6,15.6,10,22,7.4,15.6,1,13,7.4,10.4,10,4),
              (18,2,18,8),(15,5,21,5)],
    "check": [(3,12,9,18,21,5)], "close": [(5,5,19,19),(5,19,19,5)],
    "side": [(3,5,21,5,21,19,3,19,3,5),(7,5,7,19),(17,5,17,19),(10,12,14,12)],
    "cross": [(12,12,9),(12,3,12,7),(12,17,12,21),(3,12,7,12),(17,12,21,12)],
    "locate": [(10,10,7),(15,15,21,21)],
    "track": [(4,18,2),(20,6,2),(6,18,13,18,16,16,16,14,14,12,10,12,8,10,8,8,10,6,18,6)],
    "keyboard": [(2,5,22,5,22,19,2,19,2,5),(6,10,6,10),(10,10,10,10),(14,10,14,10),(18,10,18,10),(7,15,17,15)],
    "manual": [(4,16,17,3,21,7,8,20,3,21,4,16,8,20),(14,6,18,10)],
    "arrow": [(3,12,20,12),(14,6,20,12,14,18)],
    "skip": [(5,5,15,12,5,19,5,5),(19,5,19,19)],
    "dots": [(5,12,.8),(12,12,.8),(19,12,.8)],
}


def _rgb(color):
    return np.frombuffer(bytes.fromhex(color[1:]),np.uint8)


def _image(root,rgba):
    height,width=rgba.shape[:2]
    def block(k,data):
        return struct.pack(">I",len(data))+k+data+struct.pack(">I",zlib.crc32(k+data))
    rows=b"".join(b"\0"+row.tobytes() for row in rgba)
    png=(b"\x89PNG\r\n\x1a\n"+block(b"IHDR",struct.pack(">IIBBBBB",width,height,8,6,0,0,0))
         +block(b"IDAT",zlib.compress(rows))+block(b"IEND",b""))
    return tk.PhotoImage(master=root,data=png,format="png")


def _icon(root, name, color, size):
    y,x=(np.indices((size*3,size*3))+.5)*(24/(size*3))
    buf=np.zeros((*x.shape,4),np.uint8)
    if name=="brand":
        # Tunnel profile with two rails and a segmented survey arc.
        r=np.hypot(x-12,y-12)
        for radius,stroke,shade in [(10,1.95,MINT),(6.4,1.6,"#a1f5e5")]:
            buf[(abs(r-radius)<stroke/2)&(y<16)]=[*_rgb(shade),255]
        buf[(y>=13)&(y<22)&(abs(abs(x-12)-(y-11)*.57)<1)]=[*_rgb("#ffffff"),255]
        buf[(y>17)&(y<18.6)&(abs(x-12)<6.4)]=[*_rgb(MINT),255]
        buf[r<1.55]=[*_rgb(MINT),255]
    elif name=="swatch":
        buf[(x-12)**2+(y-12)**2<96]=[*_rgb(color),255]
    else:
        hit=np.zeros_like(x,bool)
        for path in _PATHS[name]:
            if len(path)==3:
                a,b,r=path
                hit |= abs(np.hypot(x-a,y-b)-r)<=1.02
                continue
            for i in range(2,len(path),2):
                a,b,c,d=path[i-2:i+2]
                dx,dy=c-a,d-b
                t=np.clip(((x-a)*dx+(y-b)*dy)/(dx*dx+dy*dy or 1),0,1)
                hit |= (x-a-t*dx)**2+(y-b-t*dy)**2<=1.05**2
        buf[hit]=[*_rgb(color),255]
    avg=buf.reshape(size,3,size,3,4).mean(axis=(1,3))
    avg[:,:,:3]*=255/np.maximum(avg[:,:,3:],1)
    return _image(root,np.minimum(avg,255).astype(np.uint8))


def _tile(root,fill,stroke):
    # Tk tiles the centre and edges on Windows. Keep the centre large enough
    # for a typical control to avoid hundreds of 3x3 GDI operations per paint.
    y,x=np.indices((53,185))
    dist=np.hypot(np.maximum(abs(x-92)-87,0),np.maximum(abs(y-26)-21,0))
    edge=np.clip(dist-4,0,1)[...,None]
    rgba=np.empty((53,185,4),np.uint8)
    rgba[:,:,:3]=_rgb(fill)*(1-edge)+_rgb(stroke)*edge
    rgba[:,:,3]=np.clip(5.6-dist,0,1)*255
    return _image(root,rgba)


class Theme:
    """All images belong to one Tk interpreter, including repeated test runs."""
    def __init__(self,root):
        self.root=root
        self.icons={}
        self.tiles=[]
        style=self.style=ttk.Style(root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        root.option_add("*Font",(FONT,9))
        root.option_add("*TCombobox*Listbox.font",(FONT,10))
        root.option_add("*TCombobox*Listbox.selectBackground",ACCENT)
        root.option_add("*TCombobox*Listbox.selectForeground","white")
        style.configure(".",font=(FONT,9),foreground=INK,background=PAGE,selectbackground=ACCENT,
                        selectforeground=PAPER,bordercolor=LINE,troughcolor="#e3eaf0")
        style.configure("TEntry",padding=4,fieldbackground=PAPER,lightcolor=PAPER,darkcolor=PAPER)
        style.configure("TCombobox",padding=4,background=PAPER,arrowcolor=MUTED,
                        fieldbackground=PAPER,lightcolor=PAPER,darkcolor=PAPER)
        for k in ("TCombobox","TEntry"):
            style.map(k,bordercolor=[("focus",ACCENT),("active","#95b4c1")],
                      fieldbackground=[("disabled",PAGE),("readonly",PAPER)],
                      foreground=[("disabled","#889bac"),("readonly",INK)],
                      selectbackground=[("!focus",PAPER)],selectforeground=[("!focus",INK)])
        style.configure("Treeview",rowheight=28,background=PAPER,fieldbackground=PAPER,foreground=INK,
                        lightcolor=LINE,darkcolor=LINE,bordercolor=LINE)
        style.map("Treeview",background=[("selected","#caeee7")],foreground=[("selected","#075c55")])
        style.configure("Treeview.Heading",relief="flat",font=(FONT,9,"bold"),padding=(5,6),
                        background="#e9eff5",foreground="#40596f",bordercolor=LINE,
                        lightcolor="#e9eff5",darkcolor="#e9eff5")
        style.configure("TNotebook",tabmargins=0,background=PAGE)
        style.configure("TNotebook.Tab",padding=(15,7),background="#e6edf3",foreground=MUTED)
        style.map("TNotebook.Tab",background=[("selected",PAPER)],foreground=[("selected",ACCENT)])
        style.configure("Horizontal.TProgressbar",background=ACCENT,lightcolor=ACCENT,
                        darkcolor=ACCENT,troughcolor="#e3eaf0",borderwidth=0,thickness=5)
        for key,bg,fg,edge,over,press,pad in (
            ("Base",PAPER,INK,"#cdd9e3","#eff6fa","#ddebf1",(9,5)),
            ("Main",ACCENT,PAPER,ACCENT,"#096f68","#055f58",(14,7)),
            ("Brand","#0a8477",PAPER,"#0a8477","#086d64","#065c56",(12,10)),
            ("Soft",SOFT,"#096f65","#b2e0d7","#d1eee8","#bce7dc",(9,6)),
            ("Flat",PAPER,MUTED,PAPER,"#edf3f7","#deebf1",(8,5)),
            ("Header","#223c54",LIGHT,"#38536a","#2e4c66","#0f2133",(10,7)),
            ("Tool",TOOL,LIGHT,TOOL,"#304861","#0f2236",(7,6)),
            ("ToolOn","#136258","#afffea","#218273","#15756c","#0e504a",(7,6)),
            ("Plot",PANEL,FOG,PANEL,"#24394c","#102034",(6,4)),
            ("PlotOn","#154e4d","#91f4dc","#247769","#1e635e","#113c3b",(6,4)),
            ("Tile","#f8fafc",INK,"#dce5ed","#eef5f8","#d9ecea",(10,9)),
            ("TileOn","#e2f6f0","#07685f","#45ac99","#dbf3eb","#d1eade",(10,9)),
            ("Quiet","#f1f5f9",MUTED,"#f1f5f9","#e1ecf2","#d9e6ed",(7,6)),
        ):
            dark=key.startswith(("Plot","Tool","Header"))
            off=bg if dark else "#f1f4f7"
            self._style(key,bg,fg,edge,over,press,pad,off,"#668097" if dark else "#8999aa")
        root.iconphoto(True,self.icon("brand",size=36))

    def _style(self,key,bg,fg,edge,hover,down,pad,off,muted):
        style=self.style
        element=key+".surface"
        name="TButton" if key=="Base" else key+".TButton"
        normal,active,pressed,disabled,focused=[
            _tile(self.root,f,b) for f,b in ((bg,edge),(hover,edge if bg!=edge else hover),
                                             (down,down),(off,off),(bg,"#38b9a7"))]
        self.tiles.extend([normal,active,pressed,disabled,focused])
        style.element_create(element,"image",normal,("disabled",disabled),("pressed",pressed),
                             ("active",active),("focus",focused),border=7,width=17,height=17,padding=0,sticky="nsew")
        style.layout(name,[(element,dict(sticky="nsew",children=[
            ("Button.padding",dict(sticky="nsew",children=[("Button.label",dict(sticky="nsew"))]))]))])
        weight="bold" if key in ("Main","Brand","ToolOn","TileOn") else "normal"
        style.configure(name,foreground=fg,background=bg,padding=pad,anchor="center",
                        font=(FONT,-14 if key in ("Main","Brand") else -13,weight),relief="flat",borderwidth=0)
        style.map(name,foreground=[("disabled",muted),("!disabled",fg)],
                  background=[("disabled",off),("!disabled",bg)])

    def icon(self,name,color=MINT,size=16):
        key=(name,color,size)
        if key not in self.icons:
            self.icons[key]=_icon(self.root,*key)
        return self.icons[key]

    def button(self,parent,title,fn,*,icon=None,style="Base",tone=None,tip="",size=16,**kw):
        options={}
        if icon:
            color=tone or (LIGHT if style in ("Main","Brand","Tool","Header") else FOG if style=="Plot" else MUTED)
            disabled="#668097" if style in ("Tool","Plot","Header") else "#98a8b9"
            options.update(image=(self.icon(icon,color,size),"disabled",self.icon(icon,disabled,size)),compound="left")
        b=ttk.Button(parent,text=(" "+title if icon and title else title),command=fn,
                     style="TButton" if style=="Base" else style+".TButton",
                     cursor="hand2",width=0,**options,**kw)
        if tip:
            self.tip(b,tip)
        return b

    def tip(self,widget,text):
        widget.bind("<Enter>",lambda e:self._arm(widget,text),add="+")
        for event in ("<Leave>","<ButtonPress>","<Destroy>"):
            widget.bind(event,lambda e:self.cancel_tip(),add="+")

    def _arm(self,widget,text):
        self.cancel_tip()
        self.timer=self.root.after(550,lambda:self._show_tip(widget,text))

    def _show_tip(self,widget,text):
        self.timer=None
        if not widget.winfo_viewable():
            return
        self.popup=win=tk.Toplevel(self.root)
        win.withdraw()
        win.overrideredirect(True)
        win.transient(self.root)
        tk.Label(win,text=text() if callable(text) else text,bg="#21374b",fg=PAPER,
                 justify="left",font=(FONT,-12),padx=10,pady=6,wraplength=350).pack()
        win.update_idletasks()
        x=min(widget.winfo_rootx(),win.winfo_screenwidth()-win.winfo_reqwidth()-12)
        y=widget.winfo_rooty()+widget.winfo_height()+5
        if y+win.winfo_reqheight()>win.winfo_screenheight()-12:
            y=widget.winfo_rooty()-win.winfo_reqheight()-5
        win.geometry(f"+{max(0,x)}+{max(0,y)}")
        win.deiconify()

    def cancel_tip(self):
        if getattr(self,"timer",None):
            self.root.after_cancel(self.timer)
            self.timer=None
        win=getattr(self,"popup",None)
        self.popup=None
        if win is not None:
            win.destroy()
