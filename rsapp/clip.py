"""Polygon masking without resampling, preserves every source raster band."""
import json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.features import geometry_window,geometry_mask
from rasterio.warp import transform_geom
from rasterio.windows import Window

def load_faces(path):
    d=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    features=d.get('features',[]) if d.get('type')=='FeatureCollection' else [dict(type='Feature',geometry=d.get('geometry',d),properties=d.get('properties',{}))]
    features=[f for f in features if f.get('geometry',{}).get('type') in ('Polygon','MultiPolygon')]
    if not features:raise ValueError('文件中没有Polygon/MultiPolygon面')
    name=d.get('crs',{}).get('properties',{}).get('name','EPSG:4326')
    return features,CRS.from_user_input(name),d.get('coordinate_processing','')

def clip_raster(source,target,features,vector_crs,all_touched=False,progress=lambda p:None):
    if Path(source).resolve()==Path(target).resolve():raise ValueError('请另存新文件，不能覆盖源影像')
    if not features:raise ValueError('请选择至少一个面')
    with rasterio.open(source) as src:
        if not src.crs:raise ValueError('源影像缺少坐标系')
        geometries=[transform_geom(vector_crs,src.crs,f['geometry']) for f in features]
        try:win=geometry_window(src,geometries)
        except rasterio.errors.WindowError:raise ValueError('所选行政区与影像不重叠，请更换源影像或行政区')
        tf=src.window_transform(win);w,h=int(win.width),int(win.height)
        profile=src.profile.copy();profile.update(driver='GTiff',width=w,height=h,transform=tf,compress='deflate')
        total_valid=0
        with rasterio.open(target,'w',**profile) as dst:
            dst.update_tags(**src.tags());dst.update_tags(CLIP_METHOD='polygon mask; no resampling',CLIP_SOURCE=str(source),CLIP_ALL_TOUCHED=str(all_touched))
            for i,desc in enumerate(src.descriptions,1):
                if desc:dst.set_band_description(i,desc)
                dst.update_tags(i,**src.tags(i))
            for y in range(0,h,256):
                height=min(256,h-y);local=Window(0,y,w,height);original=Window(win.col_off,win.row_off+y,w,height)
                data=src.read(window=original)
                inside=geometry_mask(geometries,(height,w),src.window_transform(original),invert=True,all_touched=all_touched)
                valid=inside & np.all(src.read_masks(window=original)>0,axis=0) & np.all(np.isfinite(data),axis=0)
                total_valid+=int(valid.sum());data[:,~valid]=src.nodata if src.nodata is not None else 0
                dst.write(data,window=local);dst.write_mask(valid.astype('uint8')*255,window=local);progress(int(100*(y+height)/h))
    if not total_valid:raise ValueError('裁剪范围内没有有效影像像元，输出为空，请核对输入数据')
    return dict(path=str(Path(target).resolve()),width=w,height=h,bands=profile['count'],valid_pixels=total_valid,crs=str(profile['crs']))
