"""按用户已确认的国土空间规划版式绘制分类专题图。"""
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle,Polygon
from matplotlib.font_manager import FontProperties
from matplotlib.colors import ListedColormap,BoundaryNorm
from matplotlib.ticker import MaxNLocator,ScalarFormatter
import rasterio
from rasterio.warp import calculate_default_transform,reproject,Resampling,transform
from rasterio.transform import array_bounds
from rsapp.presentation import COLORS,class_name

from rsapp.charts import FONT
FANG=FontProperties(fname="C:/Windows/Fonts/simfang.ttf",size=11) if Path("C:/Windows/Fonts/simfang.ttf").exists() else FONT.copy()
TITLE=FontProperties(fname="C:/Windows/Fonts/simhei.ttf",size=18) if Path("C:/Windows/Fonts/simhei.ttf").exists() else FONT.copy()

def thematic_figure(labels,valid,profile,classes,title="地物分类专题图"):
    data=np.where(valid,labels,0).astype(np.uint8)
    source_crs=profile.get("crs")
    crs=source_crs
    affine=profile["transform"]
    if source_crs and source_crs.is_geographic:
        west,south,east,north=array_bounds(*data.shape,affine)
        lng,lat=transform(source_crs,"EPSG:4326",[(west+east)/2],[(south+north)/2])
        zone=max(1,min(60,int((lng[0]+180)//6)+1))
        crs=rasterio.crs.CRS.from_epsg((32600 if lat[0]>=0 else 32700)+zone)
        affine,width,height=calculate_default_transform(source_crs,crs,data.shape[1],data.shape[0],west,south,east,north)
        destination=np.zeros((height,width),np.uint8)
        reproject(data,destination,src_transform=profile["transform"],src_crs=source_crs,
                  dst_transform=affine,dst_crs=crs,src_nodata=0,dst_nodata=0,resampling=Resampling.nearest)
        data=destination
    figure=Figure(figsize=(8,8.5),facecolor="white")
    figure.add_artist(Rectangle((.025,.025),.95,.95,transform=figure.transFigure,fill=False,lw=1.1))
    figure.text(.5,.935,title,ha="center",fontproperties=TITLE)
    axis=figure.add_axes([.12,.28,.82,.59])
    west,south,east,north=array_bounds(*data.shape,affine)
    cmap=ListedColormap(COLORS[:len(classes)])
    axis.imshow(np.ma.masked_equal(data,0),extent=(west,east,south,north),interpolation="nearest",
                cmap=cmap,norm=BoundaryNorm(np.arange(.5,len(classes)+1.5),len(classes)))
    axis.set_aspect("equal")
    axis.xaxis.set_major_locator(MaxNLocator(4));axis.yaxis.set_major_locator(MaxNLocator(4))
    formatter=ScalarFormatter(useOffset=False);formatter.set_scientific(False)
    axis.xaxis.set_major_formatter(formatter);axis.yaxis.set_major_formatter(formatter)
    for item in axis.get_xticklabels()+axis.get_yticklabels():
        item.set_fontproperties(FANG)
        item.set_fontsize(9)
    axis.set_xlabel("东坐标（米）" if crs and crs.is_projected else "像素列坐标",fontproperties=FANG)
    axis.set_ylabel("北坐标（米）" if crs and crs.is_projected else "像素行坐标",fontproperties=FANG)
    north_axis=figure.add_axes([.88,.875,.05,.06])
    north_axis.set_axis_off()
    north_axis.text(.5,.95,"N",ha="center",fontsize=12)
    north_axis.add_patch(Polygon([[.5,.8],[.17,.08],[.5,.26]],facecolor="black"))
    north_axis.add_patch(Polygon([[.5,.8],[.83,.08],[.5,.26]],facecolor="white",edgecolor="black"))
    present=[value for value in range(1,len(classes)+1) if np.any(data==value)]
    x0=.52
    figure.text(x0,.205,"地表类别",fontproperties=FANG,ha="left")
    for index,value in enumerate(present):
        column,row=divmod(index,5)
        x=x0+column*.225;y=.172-row*.026
        figure.add_artist(Rectangle((x,y-.007),.025,.014,transform=figure.transFigure,facecolor=COLORS[value-1],edgecolor="#777",lw=.5))
        figure.text(x+.035,y,class_name(classes[value-1]),fontproperties=FANG,va="center")
    if crs and crs.is_projected:
        metres=(east-west)*crs.linear_units_factor[1]
        options=[1,2,5,10,20,50,100,200,500,1000,2000,5000,10000,20000,50000,100000]
        total=max((v for v in options if v<metres*.3),default=1)
        half=total/2
        if total>=2000 and total%2000==0:
            unit="KM";factor=1000
        else:
            unit="M";factor=1
        figure.canvas.draw()
        width=axis.get_position().width*total/metres
        x=.12;y=.145
        for index,color in enumerate(("black","white")):
            figure.add_artist(Rectangle((x+index*width/2,y),width/2,.012,transform=figure.transFigure,facecolor=color,edgecolor="black",lw=.7))
        for index,value in enumerate((0,half,total)):
            figure.text(x+index*width/2,y+.025,f"{value/factor:g}{unit}" if value else "0",fontproperties=FANG,ha="center")
    map_name=crs.to_string() if crs else "无空间参考"
    figure.text(.12,.085,f"制图坐标系：{map_name}",fontproperties=FANG)
    figure.text(.12,.055,f"原始坐标系：{source_crs.to_string() if source_crs else '未提供'}",fontproperties=FANG)
    return figure

def save_thematic(folder,labels,valid,profile,classes,title="地物分类专题图"):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    figure=thematic_figure(labels,valid,profile,classes,title)
    for ext in ("png","jpg","pdf"):
        figure.savefig(folder/f"landcover_thematic.{ext}",dpi=300,facecolor="white")
    return figure
