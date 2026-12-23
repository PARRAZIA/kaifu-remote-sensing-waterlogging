"""以真实分类/掩膜生成空间分布与占比图，沿用软件类别配色。"""
import csv,json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.font_manager import FontProperties
from rsapp.presentation import COLORS,class_name

FONT_PATH=Path("C:/Windows/Fonts/msyh.ttc")
FONT=FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else FontProperties()

def text(axis,title):
    axis.set_title(title,fontproperties=FONT,fontsize=14,pad=14)

def build_statistics_figure(rgb,valid,labels,classes,layers,profile,roi=None):
    if roi:
        x,y,w,h=roi
        index=np.s_[y:y+h,x:x+w]
    else:
        index=np.s_[:,:]
    valid=valid[index]
    count=int(valid.sum())
    if not count:
        raise ValueError("统计范围内没有有效像元")
    figure=Figure(figsize=(10,12),facecolor="white")
    figure.suptitle("地表分类结果与分析"+(" · 框选范围" if roi else " · 全部范围"),fontproperties=FONT,fontsize=25,x=.055,ha="left")
    grid=figure.add_gridspec(2,2,width_ratios=[1.5,1],height_ratios=[1.2,1])
    axes=np.array([[figure.add_subplot(grid[0,0])],[figure.add_subplot(grid[1,0])]])
    legends=[figure.add_subplot(grid[0,1]),figure.add_subplot(grid[1,1])]
    for axis in legends:
        axis.set_axis_off()
    columns=[]
    if labels is not None and classes:
        values=labels[index]
        ids=list(range(1,len(classes)+1))
        names=[class_name(name) for name in classes]
        colors=list(COLORS[:len(classes)])
        counts=[int(((values==value)&valid).sum()) for value in ids]
        unknown=count-sum(counts)
        if unknown:
            ids.append(0);names.append("未分类");colors.append("#b8bec5");counts.append(unknown)
        display=np.zeros((*valid.shape,4))
        for value,color in zip(ids,colors):
            from matplotlib.colors import to_rgba
            display[(values==value)&valid]=to_rgba(color)
        columns.append(("地表场景分类",display,names,colors,counts))
    else:
        columns.append(("地表场景分类",None,[],[],[]))
    records=[]
    for column,(title,display,names,colors,counts) in enumerate(columns):
        top,bottom=axes[:,column]
        text(top,title+"空间分布")
        if display is None:
            top.text(.5,.5,"尚未生成此结果",ha="center",va="center",transform=top.transAxes,fontproperties=FONT)
            bottom.text(.5,.5,"暂无可统计数据",ha="center",transform=bottom.transAxes,fontproperties=FONT)
            top.set_axis_off();bottom.set_axis_off()
            continue
        top.set_facecolor("#20272b")
        top.imshow(display,interpolation="nearest")
        top.set_axis_off()
        legends[0].legend(handles=[Patch(facecolor=color,label=name) for name,color in zip(names,colors)],
                   loc="center left",frameon=False,labelspacing=1.3,
                   prop=FontProperties(fname=str(FONT_PATH),size=10) if FONT_PATH.exists() else FONT)
        transform=profile["transform"]
        if transform.b==0 and transform.d==0 and transform.e<0:
            top.annotate("N",xy=(.94,.94),xytext=(.94,.76),xycoords="axes fraction",ha="center",arrowprops=dict(arrowstyle="->",color="black"))
        crs=profile.get("crs")
        if crs and crs.is_projected:
            metres=abs(transform.a)*crs.linear_units_factor[1]
        elif crs and crs.to_epsg()==4326 and transform.b==0 and transform.d==0:
            centre_y=rgb.shape[0]/2 if not roi else roi[1]+roi[3]/2
            latitude=(transform*(0,centre_y))[1]
            metres=abs(transform.a)*111195*np.cos(np.radians(latitude))
        else:
            metres=None
        if metres:
            width=valid.shape[1]*.2
            y=valid.shape[0]*.93
            top.plot([valid.shape[1]*.05,valid.shape[1]*.05+width],[y,y],c="black",lw=3)
            top.text(valid.shape[1]*.05,y-valid.shape[0]*.03,f"≈{width*metres/1000:.2f} km",fontsize=9,color="black",bbox=dict(facecolor="white",edgecolor="none",alpha=.8))
        positive=[i for i,value in enumerate(counts) if value>0]
        wedges,_=bottom.pie([counts[i] for i in positive],colors=[colors[i] for i in positive],startangle=90,
                             radius=.83,wedgeprops=dict(edgecolor="white",linewidth=.8))
        legend=[f"{names[i]}  {counts[i]/count:.2%}" for i in positive]
        legends[1].legend(wedges,legend,loc="center left",frameon=False,labelspacing=1.3,prop=FontProperties(fname=str(FONT_PATH),size=9) if FONT_PATH.exists() else FONT)
        text(bottom,title+"像元占比")
        bottom.text(.5,-.06,f"有效像元 {count:,}；候选结果需人工复核",transform=bottom.transAxes,ha="center",fontproperties=FONT,fontsize=9)
        for name,value in zip(names,counts):
            records.append(dict(layer=title,category=name,pixels=value,proportion=value/count,total_valid_pixels=count))
    figure.subplots_adjust(left=.06,right=.97,top=.89,bottom=.09,hspace=.30,wspace=.08)
    return figure,records

def save_statistics(folder,rgb,valid,labels,classes,layers,profile,roi=None):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    figure,records=build_statistics_figure(rgb,valid,labels,classes,layers,profile,roi)
    figure.savefig(folder/"classification_statistics.png",dpi=180)
    figure.savefig(folder/"classification_statistics.pdf")
    with (folder/"statistics_values.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=["layer","category","pixels","proportion","total_valid_pixels"])
        writer.writeheader();writer.writerows(records)
    return figure,records
