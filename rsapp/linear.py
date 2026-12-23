"""线状目标提取与保留交汇、闭环的中心线导出。"""
import json
from pathlib import Path
import numpy as np
import rasterio
from skimage.morphology import skeletonize,remove_small_objects
from skimage.filters import sato,threshold_otsu
from skimage.color import rgb2gray

def road_candidates(rgb,valid):
    gray=rgb2gray(rgb)
    response=np.maximum(sato(gray,sigmas=[1,2,3],black_ridges=False),
                        sato(gray,sigmas=[1,2,3],black_ridges=True))
    values=response[valid]
    if not values.size or np.ptp(values)<1e-10:
        return np.zeros(valid.shape,bool)
    threshold=threshold_otsu(values)
    # Suppress green vegetation; buildings and other line-like objects still need review.
    vegetation=(rgb[:,:,1].astype(float)>rgb[:,:,0]*1.15)&(rgb[:,:,1]>rgb[:,:,2]*1.15)
    return remove_small_objects((response>threshold)&valid&~vegetation,min_size=24)

def road_scheme_04(rgb, valid, profile, six_band_path, water=None):
    """UI interval, directional opening and local RGB texture, as trial 04."""
    from scipy import ndimage as ndi
    from skimage.draw import line as drawline
    from rasterio.warp import reproject, Resampling
    with rasterio.open(six_band_path) as source:
        names=[str(name).upper() for name in source.descriptions]
        if 'B8' not in names or 'B12' not in names:
            raise ValueError('方案04需要包含B8和B12的多光谱影像')
        bands=[]
        for name in ('B8','B12'):
            band=np.full(valid.shape,np.nan,np.float32)
            reproject(rasterio.band(source,names.index(name)+1),band,
                      src_transform=source.transform,src_crs=source.crs,
                      src_nodata=source.nodata,dst_transform=profile['transform'],
                      dst_crs=profile['crs'],dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            bands.append(band)
    nir,swir=bands
    denominator=swir+nir
    ui=np.divide(swir-nir,denominator,out=np.full(valid.shape,np.nan,np.float32),
                 where=np.isfinite(denominator)&(denominator>0))
    base=valid&np.isfinite(ui)&(ui>=-.2)&(ui<=.2)
    if water is not None:
        base &= ~water
    gray=np.dot(rgb.astype(np.float32)/255,[.299,.587,.114])
    mean=ndi.uniform_filter(gray,7)
    texture=np.sqrt(np.maximum(ndi.uniform_filter(gray*gray,7)-mean*mean,0))
    direction=np.zeros(valid.shape,bool)
    for angle in np.arange(0,180,30):
        rad=np.deg2rad(angle)
        se=np.zeros((17,17),bool)
        y,x=drawline(8-int(round(7*np.sin(rad))),8-int(round(7*np.cos(rad))),
                     8+int(round(7*np.sin(rad))),8+int(round(7*np.cos(rad))))
        se[y,x]=True
        direction |= ndi.binary_opening(base,structure=se)
    direction=ndi.binary_dilation(direction,iterations=2)&base
    return base&direction&(texture<.12)

def guided_roads(rgb, valid, profile, reference_path, half_width_m=15):
    """Screen image pixels inside a supplied WGS84 road-reference corridor."""
    from scipy import ndimage as ndi
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    if not profile.get('crs') or not profile['crs'].is_projected:
        raise ValueError('请先将影像转换到以米为单位的投影坐标系，再运行路网辅助提取')
    geo=json.loads(Path(reference_path).read_text(encoding='utf-8-sig'))
    if geo.get('crs'):
        raise ValueError('参考路网应为WGS84 GeoJSON，请先转换坐标系')
    geoms=[transform_geom('EPSG:4326',profile['crs'],f['geometry'])
           for f in geo.get('features',[]) if f.get('geometry',{}).get('type') in ('LineString','MultiLineString')]
    if not geoms:raise ValueError('参考文件没有可用的线要素')
    tf=profile['transform']
    if abs(tf.b)>1e-9 or abs(tf.d)>1e-9:raise ValueError('请先将影像重采样到正北向网格')
    unit=profile['crs'].linear_units_factor[1]
    reference=rasterize([(g,1) for g in geoms],out_shape=valid.shape,transform=tf,
                        fill=0,all_touched=True,dtype='uint8')>0
    if not (reference&valid).any():raise ValueError('参考路网与当前影像有效范围没有重叠')
    distance=ndi.distance_transform_edt(~reference,sampling=(abs(tf.e)*unit,abs(tf.a)*unit))
    corridor=valid&(distance<=half_width_m)
    a=np.asarray(rgb,dtype=float)/255
    red,green,blue=np.moveaxis(a,-1,0)
    vegetation=(green>red*1.25)&(green>blue*1.20)
    # Image evidence excludes dense vegetation, dark water and strong colour.
    brightness=a.mean(axis=2)
    saturation=(a.max(axis=2)-a.min(axis=2))/np.maximum(a.max(axis=2),.01)
    evidence=(brightness>.09)&(saturation<.55)&~vegetation
    mask=corridor&evidence
    # Close only short pixel gaps, retaining the same reference corridor.
    mask=ndi.binary_closing(mask,structure=np.ones((3,3)))&corridor
    return mask,reference&valid,corridor

def centerlines(mask,transform):
    skeleton=skeletonize(mask)
    pixels=set(map(tuple,np.argwhere(skeleton)))
    def adjacent(point):
        y,x=point
        result=[]
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                neighbor=(y+dy,x+dx)
                if (dy or dx) and neighbor in pixels:
                    if dy and dx and ((y+dy,x) in pixels or (y,x+dx) in pixels):
                        continue
                    result.append(neighbor)
        return sorted(result)
    neighbors={point:adjacent(point) for point in pixels}
    used=set()
    paths=[]
    def edge(a,b):
        return tuple(sorted((a,b)))
    def trace(start,next_point):
        path=[start,next_point]
        used.add(edge(start,next_point))
        previous,current=start,next_point
        while len(neighbors[current])==2:
            following=next(p for p in neighbors[current] if p!=previous)
            if edge(current,following) in used:
                break
            used.add(edge(current,following))
            path.append(following)
            previous,current=current,following
        return path
    for point in sorted(pixels):
        if len(neighbors[point])!=2:
            for neighbor in neighbors[point]:
                if edge(point,neighbor) not in used:
                    paths.append(trace(point,neighbor))
    for point in sorted(pixels):
        for neighbor in neighbors[point]:
            if edge(point,neighbor) not in used:
                paths.append(trace(point,neighbor))
    return [[[float(v) for v in transform*(x+.5,y+.5)] for y,x in path] for path in paths]

def export_lines(path,mask,profile,kind):
    lines=centerlines(mask,profile["transform"])
    crs=profile.get("crs")
    features=[]
    from rasterio.warp import transform_geom
    for index,coordinates in enumerate(lines):
        geometry=dict(type="LineString",coordinates=coordinates)
        properties=dict(id=index+1,target=kind)
        if crs and crs.is_projected:
            properties["length_m"]=float(np.linalg.norm(np.diff(np.asarray(coordinates),axis=0),axis=1).sum()*crs.linear_units_factor[1])
        if crs:
            geometry=transform_geom(crs,"EPSG:4326",geometry)
        features.append(dict(type="Feature",geometry=geometry,properties=properties))
    target=Path(path)
    data=dict(type="FeatureCollection",features=features)
    if crs is None:
        target=target.with_suffix(".pixel.json")
        data["coordinate_system"]="image pixels; no geographic reference available"
    target.write_text(json.dumps(data,ensure_ascii=False),encoding="utf-8")
    return target
