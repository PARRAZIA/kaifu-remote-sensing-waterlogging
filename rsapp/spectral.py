"""原始多光谱水体指数，用于已有空间网格的辅助提取。"""
import numpy as np
import rasterio
from rasterio.warp import reproject,Resampling
from skimage.filters import apply_hysteresis_threshold
from skimage.morphology import remove_small_objects

def spectral_water(path,profile,valid):
    channels=[]
    with rasterio.open(path) as source:
        descriptions=[str(name).upper() for name in source.descriptions]
        for name in ("B3","B8","B11"):
            if name not in descriptions:
                raise ValueError("原始影像需要明确命名的B3、B8、B11波段")
            array=np.full(valid.shape,np.nan,dtype=np.float32)
            reproject(rasterio.band(source,descriptions.index(name)+1),array,
                      src_transform=source.transform,src_crs=source.crs,src_nodata=source.nodata,
                      dst_transform=profile["transform"],dst_crs=profile["crs"],dst_nodata=np.nan,
                      resampling=Resampling.bilinear)
            channels.append(array)
    green,nir,swir=channels
    ndwi=(green-nir)/(green+nir+1e-8)
    mndwi=(green-swir)/(green+swir+1e-8)
    allowed=valid & np.isfinite(ndwi) & np.isfinite(mndwi)
    # Conservative water seeds expand only into neighboring, spectrally plausible water.
    score=np.minimum(mndwi,ndwi+.15)
    score=np.where(allowed,score,-1)
    mask=apply_hysteresis_threshold(score,-.05,.15) & allowed
    return remove_small_objects(mask,min_size=12),ndwi,mndwi

def matched_sentinel_rgb(source_path,profile,valid):
    """EuroSAT作者给出的DN 0—2750线性缩放，RGB顺序B4/B3/B2。"""
    channels=[]
    with rasterio.open(source_path) as source:
        names=list(source.descriptions)
        if not all(name in names for name in ("B4","B3","B2")):
            raise ValueError("原始影像需要B4、B3、B2波段名称")
        for name in ("B4","B3","B2"):
            array=np.full(valid.shape,np.nan,np.float32)
            reproject(rasterio.band(source,names.index(name)+1),array,
                src_transform=source.transform,src_crs=source.crs,src_nodata=source.nodata,
                dst_transform=profile["transform"],dst_crs=profile["crs"],dst_nodata=np.nan,
                resampling=Resampling.bilinear)
            channels.append(array)
    data=np.stack(channels)
    allowed=valid & np.isfinite(data).all(axis=0)
    if not allowed.any():
        raise ValueError("原始影像与研究区无有效重叠")
    reflectance=np.percentile(data[:,allowed],99)<2
    limit=.275 if reflectance else 2750
    rgb=np.moveaxis(np.clip(np.nan_to_num(data)/limit*254+1,1,255).astype(np.uint8),0,-1)
    rgb[~allowed]=0
    return rgb,allowed
