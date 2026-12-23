"""成果导出共用入口，供桌面和批处理使用。"""
import csv,json
from datetime import datetime
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap,BoundaryNorm
from rsapp.core import write_raster
from rsapp.analysis import vectorize,statistics

PALETTE=np.array([[56,160,76],[56,110,210],[219,160,55],[160,80,170],
    [240,110,90],[100,180,190],[190,190,70],[200,90,120],[60,180,230],[40,90,130]])/255

def export_results(folder,rgb,profile,labels,rows,classes,mask,candidates,evaluation,valid):
    out=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    counts=[]
    if labels is not None and rows:
        write_raster(out/"classification.tif",labels,profile)
        with (out/"predictions.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            fields=sorted({key for row in rows for key in row})
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        counts=statistics(labels,profile,classes)
        if profile.get("crs"):
            vectorize(out/"classification.geojson",labels,profile)
        difficult=sorted(rows,key=lambda row:row["score"])[:max(1,int(len(rows)*.1))]
        with (out/"review_priority.csv").open("w",newline="",encoding="utf-8-sig") as stream:
            writer=csv.DictWriter(stream,fieldnames=fields)
            writer.writeheader()
            writer.writerows(difficult)
    else:
        difficult=[]
    for array,name in ((mask,"segmentation"),(candidates,"unconfirmed_connections")):
        if array is not None:
            write_raster(out/f"{name}.tif",np.where(valid,array,255),profile,nodata=255)
            if profile.get("crs"):
                vectorize(out/f"{name}.geojson",array.astype(np.uint8),profile)
    (out/"statistics.json").write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding="utf-8")
    if evaluation:
        (out/"evaluation.json").write_text(json.dumps(evaluation,ensure_ascii=False,indent=2),encoding="utf-8")
    figure=Figure(figsize=(12,8))
    axis=figure.subplots()
    axis.imshow(rgb)
    handles=[]
    if labels is not None and rows:
        cmap=ListedColormap(PALETTE[:len(classes)])
        axis.imshow(np.ma.masked_equal(labels,0),cmap=cmap,norm=BoundaryNorm(np.arange(.5,len(classes)+1.5),len(classes)),alpha=.45)
        handles=[Patch(color=PALETTE[i],label=name) for i,name in enumerate(classes)]
    if mask is not None:
        overlay=np.zeros((*mask.shape,4))
        overlay[mask]=[.1,.8,1,.5]
        axis.imshow(overlay)
        handles.append(Patch(color="deepskyblue",label="Segmented foreground"))
    if candidates is not None:
        yy,xx=np.where(candidates)
        axis.scatter(xx,yy,s=2,c="magenta")
        handles.append(Patch(color="magenta",label="Unconfirmed connection"))
    from matplotlib.patches import Rectangle
    for row in difficult:
        axis.add_patch(Rectangle((row["x"],row["y"]),row.get("width",64),row.get("height",64),fill=False,edgecolor="gold",linewidth=.8))
    if difficult:
        handles.append(Patch(facecolor="none",edgecolor="gold",label="Review priority (lowest 10%)"))
    if handles:
        axis.legend(handles=handles,loc="upper left",bbox_to_anchor=(1,1),fontsize=8)
    transform=profile["transform"]
    crs=profile.get("crs")
    if crs:
        # North is up only on north-up grids.
        if abs(transform.b)<1e-9 and abs(transform.d)<1e-9 and transform.e<0:
            axis.annotate("N",xy=(.94,.96),xytext=(.94,.82),xycoords="axes fraction",ha="center",color="white",arrowprops=dict(arrowstyle="->",color="white"))
        if crs.is_projected:
            scale=np.hypot(transform.a,transform.d)*crs.linear_units_factor[1]
            width=rgb.shape[1]/5
            y=rgb.shape[0]*.93
            axis.plot([10,10+width],[y,y],color="white",linewidth=3)
            axis.text(10,y-rgb.shape[0]*.025,f"{width*scale:.0f} m",color="white")
    subtitle="Accuracy requires reference labels"
    if evaluation and "accuracy" in evaluation:
        subtitle=f"Reference accuracy: {evaluation['accuracy']:.3f}; samples/pixels: {evaluation.get('evaluated_pixels','see report')}"
    axis.set_title(f"Remote sensing interpretation\n{subtitle}")
    axis.set_xlabel(f"Pixel X | CRS: {crs or 'unknown'}")
    axis.set_ylabel("Pixel Y")
    figure.tight_layout()
    figure.savefig(out/"map.png",dpi=180)
    figure.savefig(out/"map.pdf")
    summary=[
        "# Interpretation report","",
        f"Image size: {rgb.shape[1]} × {rgb.shape[0]}",
        f"Classified blocks: {len(rows)}",
        f"Valid pixels: {int(valid.sum())}",
        f"Foreground pixels: {int(mask.sum()) if mask is not None else 'not run'}",
        f"Unconfirmed connecting pixels: {int(candidates.sum()) if candidates is not None else 'not run'}",
        "",
        "Candidate connections are geometric hypotheses. Review before using.",
        "Model scores are ranking signals, not measured accuracy.",
        "",
        "## Evaluation","",
        json.dumps(evaluation,ensure_ascii=False,indent=2) if evaluation else "No reference labels were evaluated for this image."
    ]
    (out/"report.md").write_text("\n".join(summary),encoding="utf-8")
    if labels is not None and rows:
        from rsapp.charts import save_statistics
        save_statistics(out,rgb,valid,labels,classes,{},profile)
        from rsapp.thematic import save_thematic
        save_thematic(out,labels,valid,profile,classes)
    return out
