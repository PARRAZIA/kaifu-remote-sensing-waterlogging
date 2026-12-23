"""GIS导出和参考标注评价。"""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import shapes
from sklearn.metrics import classification_report, confusion_matrix

def evaluate(reference_path, prediction, profile, classes):
    with rasterio.open(reference_path) as source:
        if (source.height,source.width)!=prediction.shape or source.crs!=profile["crs"] or not source.transform.almost_equals(profile["transform"]):
            raise ValueError("参考栅格必须与结果具有相同尺寸、投影和网格")
        truth=source.read(1)
        selected=(source.read_masks(1)>0)&(truth>0)&(prediction>0)
    if not selected.any():
        raise ValueError("没有可评价的重叠像素")
    ids=list(range(1,len(classes)+1))
    if np.any(~np.isin(truth[selected],ids)):
        raise ValueError("参考栅格类别编号必须与模型一致，0为无效")
    report=classification_report(truth[selected],prediction[selected],labels=ids,target_names=classes,output_dict=True,zero_division=0)
    report["confusion_matrix"]=confusion_matrix(truth[selected],prediction[selected],labels=ids).tolist()
    report["evaluated_pixels"]=int(selected.sum())
    report["unit"]="pixel; block predictions expanded to pixels"
    return report

def vectorize(path, labels, profile):
    features=[]
    for geometry,value in shapes(labels.astype("uint8"),mask=labels>0,transform=profile["transform"]):
        features.append(dict(type="Feature",geometry=geometry,properties=dict(class_id=int(value))))
    # RFC7946 GeoJSON requires longitude/latitude.
    from rasterio.warp import transform_geom
    if profile.get("crs") is None:
        raise ValueError("缺少投影，无法导出地理矢量")
    for item in features:
        item["geometry"]=transform_geom(profile["crs"],"EPSG:4326",item["geometry"])
    Path(path).write_text(json.dumps(dict(type="FeatureCollection",features=features)),encoding="utf-8")

def statistics(labels, profile, classes):
    result=[]
    crs=profile.get("crs")
    transform=profile["transform"]
    area=abs(transform.a*transform.e-transform.b*transform.d)
    total=int((labels>0).sum())
    for index,name in enumerate(classes,1):
        count=int((labels==index).sum())
        row=dict(class_id=index,name=name,pixels=count,proportion=count/total if total else 0)
        if crs and crs.is_projected:
            factor=crs.linear_units_factor[1]
            row["area_m2"]=count*area*factor**2
        result.append(row)
    return result

def evaluate_binary(reference_path,prediction,profile,valid):
    with rasterio.open(reference_path) as source:
        if source.shape!=prediction.shape or source.crs!=profile.get("crs") or not source.transform.almost_equals(profile["transform"]):
            raise ValueError("参考掩膜与影像的尺寸、投影、网格须一致")
        values=source.read(1)
        # 0是合法背景，不通过nodata=0丢弃背景像素。
        selected=valid & np.isfinite(values)
        if source.nodata is not None and source.nodata!=0:
            selected &= values!=source.nodata
        truth=values>0
    if not selected.any():
        raise ValueError("没有可评价像素")
    p=prediction[selected]
    t=truth[selected]
    tp=int((p&t).sum())
    fp=int((p&~t).sum())
    fn=int((~p&t).sum())
    tn=int((~p&~t).sum())
    return dict(task="binary_segmentation",iou=tp/max(tp+fp+fn,1),precision=tp/max(tp+fp,1),
        recall=tp/max(tp+fn,1),f1=2*tp/max(2*tp+fp+fn,1),
        accuracy=(tp+tn)/len(t),evaluated_pixels=len(t),tp=tp,fp=fp,fn=fn,tn=tn)
