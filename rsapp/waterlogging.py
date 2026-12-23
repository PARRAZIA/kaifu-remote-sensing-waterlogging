"""Static waterlogging screening from existing rasters; no rainfall is synthesized."""
import csv
import hashlib
import json
import math
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, shapes
from rasterio.transform import array_bounds
from rasterio.warp import calculate_default_transform, reproject, transform, transform_geom
from scipy import ndimage as ndi
from matplotlib.figure import Figure
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, Rectangle
from matplotlib.font_manager import FontProperties
from rsapp.journal_map import factor_map as _map, STYLE
FONT = FontProperties(family=STYLE['font.family'])

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / 'runs/kaifu_20261008_20261207'
ZONE_NAMES = {1:'一般巡查区', 2:'生态滞蓄核查区', 3:'城区低洼排涝关注区',
              4:'滨水建设低地重点关注区', 5:'现状预测水体', 6:'资料不足待核查区'}
ZONE_COLORS = ['#e4e5dc','#8bb89a','#e9ae63','#cf5a55','#83bfd6','#a8acb5']
LEVEL_NAMES = {0:'常规关注', 1:'一般关注', 2:'较高关注', 3:'重点关注', 4:'水体单列', 5:'资料不足'}
LEVEL_COLORS = ['#e7e9df','#eedda4','#e99b59','#cb4e50','#83bfd6','#a8acb5']
ADVICE = {
 1:('未满足重点筛选组合','保持常规巡查，更新地物覆盖与积水记录。'),
 2:('植被场景覆盖与低缓地形叠加','核查实际调蓄条件与径流通道，维护现有绿地和水体联系；不直接认定为可建设调蓄设施用地。'),
 3:('建设场景覆盖、低缓地形，位于设定滨水距离之外','优先现场核查道路低点、雨水口和地下空间入口；根据调查结果安排排水维护。'),
 4:('建设场景覆盖、低缓地形及邻近主要预测水体同时满足','优先巡查滨水低地、排水出口和地下空间；结合实际河道水位及排水设施情况制定排涝安排。'),
 5:('输入水体掩膜判为水体','单列统计，核查岸线与河湖连通情况，不计入陆地重点候选区。'),
 6:('DEM邻域、分类或水体掩膜资料不完整','优先核查资料覆盖和模型错分，补足有效数据后重新分析。')}


@dataclass(frozen=True)
class Options:
    resolution: float = 30
    tpi_window: float = 600
    tpi_limit: float = .5
    slope_limit: float = 2
    water_distance: float = 500
    water_min_area: float = 225000
    min_patch_pixels: int = 4
    grid_size: float = 500


def sample_inputs():
    return dict(dem=str(SAMPLE/'DEM分析/FABDEM_context_30m.tif'),
                classification=str(SAMPLE/'classification_4px.tif'),
                water=str(SAMPLE/'rivers_mask.tif'),
                boundary=str(SAMPLE/'开福区_WGS84.geojson'),
                classes_json=str(SAMPLE/'predictions_checkpoint.json'))


def class_list(inputs):
    classes = inputs.get('classes')
    if classes is None:
        classes = json.loads(Path(inputs['classes_json']).read_text(encoding='utf-8-sig'))['classes']
    if not classes or len(set(classes)) != len(classes):
        raise ValueError('类别表为空或存在重复类别')
    return list(classes)


def clean(mask, minimum):
    ids, _ = ndi.label(mask, np.ones((3,3), np.uint8))
    keep = np.bincount(ids.ravel()) >= minimum
    keep[0] = False
    return keep[ids]


def terrain(dem, good, cell, window):
    if not good.any():
        raise ValueError('DEM没有有效高程')
    # Fill only for differentiation; retain masks and reject incomplete neighbourhoods.
    indices = ndi.distance_transform_edt(~good, return_distances=False, return_indices=True)
    filled = dem[tuple(indices)]
    gy, gx = np.gradient(filled, cell, cell)
    slope = np.degrees(np.arctan(np.hypot(gx,gy)))
    size = max(3, int(round(window/cell)) | 1)
    support = ndi.uniform_filter(good.astype(float), size=size, mode='constant')
    local = ndi.uniform_filter(np.where(good,dem,0.), size=size, mode='constant')
    tpi = dem - local/np.maximum(support, 1e-9)
    reliable = good & (support >= .8) & ndi.minimum_filter(good, size=3, mode='constant', cval=0)
    return slope, tpi, reliable, size


def classify_zones(slope, tpi, distance, labels, water, valid, known, urban_ids, green_ids, options):
    urban = np.isin(labels, urban_ids)
    green = np.isin(labels, green_ids)
    land = valid & known & ~water
    low = land & (tpi < options.tpi_limit) & (slope <= options.slope_limit)
    near = distance <= options.water_distance
    # Clean the combined urban candidate first; then split near/far without losing
    # patches at an arbitrary buffer boundary.
    urban_low = clean(low & urban, options.min_patch_pixels)
    riverside = urban_low & near
    inland = urban_low & ~near
    ecology = clean(low & green, options.min_patch_pixels)
    zones = np.full(valid.shape,255,np.uint8)
    zones[valid] = 1
    zones[ecology] = 2
    zones[inland] = 3
    zones[riverside] = 4
    zones[valid & water & known] = 5
    zones[valid & ~known] = 6
    levels = np.full(valid.shape,255,np.uint8)
    levels[valid] = 0
    levels[land & (low | (urban & near))] = 1
    levels[zones == 3] = 2
    levels[zones == 4] = 3
    levels[zones == 5] = 4
    levels[zones == 6] = 5
    return zones, levels, low, urban


def _table(path, rows, fields):
    with Path(path).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def _write(path, values, valid, profile, categorical=False):
    p = profile.copy()
    p.update(driver='GTiff',count=1,dtype='uint8' if categorical else 'float32',
             nodata=255 if categorical else -9999,compress='deflate')
    a = np.where(valid,values,p['nodata']).astype(p['dtype'])
    with rasterio.open(path,'w',**p) as dst:
        dst.write(a,1)
        dst.update_tags(analysis='static waterlogging screening; not observed inundation')


def _save(fig, folder, name, pdf=False):
    fig.savefig(Path(folder)/(name+'.png'),dpi=300,facecolor='white')
    if pdf or Path(folder).name=='步骤成果图': fig.savefig(Path(folder)/(name+'.pdf'),facecolor='white')
    fig.clear()


def run_screening(inputs, output, options=None, progress=lambda percent:None):
    options = options or Options()
    if any(not np.isfinite(v) for v in asdict(options).values()): raise ValueError('参数必须为有限数')
    if (options.resolution <= 0 or options.tpi_window < 3*options.resolution or
        options.slope_limit < 0 or options.water_distance <= 0 or options.water_min_area < 0 or
        options.min_patch_pixels < 1 or options.grid_size < options.resolution): raise ValueError('分析参数范围不正确')
    for key in ('dem','classification','water','boundary'):
        if not Path(inputs[key]).is_file(): raise ValueError(f'缺少输入文件：{key}：{inputs[key]}')
    classes = class_list(inputs)
    urban_ids = [i+1 for i,name in enumerate(classes) if name in ('Residential','Industrial','居民区','工业区')]
    green_ids = [i+1 for i,name in enumerate(classes) if name in ('Forest','HerbaceousVegetation','Pasture','森林','草本植被','牧场')]
    if not urban_ids: raise ValueError('类别表中未找到Residential/Industrial（居民区/工业区），请使用匹配的场景类别表')
    output = Path(output);output.mkdir(parents=True,exist_ok=True)
    shots = output/'步骤成果图';shots.mkdir(exist_ok=True)
    with rasterio.open(inputs['dem']) as src:
        if not src.crs: raise ValueError('DEM缺少坐标系')
        lon,lat=transform(src.crs,'EPSG:4326',[(src.bounds.left+src.bounds.right)/2],[(src.bounds.top+src.bounds.bottom)/2])
        if not -80 <= lat[0] <= 84: raise ValueError('目前仅支持UTM覆盖纬度范围')
        target=CRS.from_epsg((32600 if lat[0]>=0 else 32700)+max(1,min(60,int((lon[0]+180)/6)+1)))
        tf,w,h=calculate_default_transform(src.crs,target,src.width,src.height,*src.bounds,resolution=options.resolution)
        if w*h>4_000_000 or min(w,h)<3: raise ValueError('DEM范围过大或过小，请先裁剪到研究区及周边')
        dem=np.full((h,w),np.nan,np.float32)
        source=np.where(src.read_masks(1)>0,src.read(1).astype(float),np.nan)
        reproject(source,dem,src_transform=src.transform,src_crs=src.crs,src_nodata=np.nan,
                  dst_transform=tf,dst_crs=target,dst_nodata=np.nan,resampling=Resampling.bilinear)
    profile=dict(driver='GTiff',width=w,height=h,crs=target,transform=tf)
    good=np.isfinite(dem)
    boundary=json.loads(Path(inputs['boundary']).read_text(encoding='utf-8-sig'))
    if boundary.get('crs'): raise ValueError('研究区GeoJSON须为WGS84，不能包含其他CRS声明')
    geoms=[transform_geom('EPSG:4326',target,f['geometry']) for f in boundary.get('features',[]) if f.get('geometry')]
    if not geoms or any(g['type'] not in ('Polygon','MultiPolygon') for g in geoms): raise ValueError('研究区文件需要WGS84面要素')
    admin=geometry_mask(geoms,dem.shape,tf,invert=True)
    valid=admin & good
    if not valid.any(): raise ValueError('DEM与研究区没有有效交集')
    def warp_file(path, kind):
        with rasterio.open(path) as src:
            if not src.crs: raise ValueError(f'{kind}缺少坐标系')
            a=src.read(1); ok=(src.read_masks(1)>0)&np.isfinite(a)
            if kind=='水体' and not np.isin(a[ok],[0,1]).all(): raise ValueError('水体掩膜须使用0背景、1水体，255可作无效值')
            if kind=='分类' and (np.any(a[ok]!=np.floor(a[ok])) or np.any(a[ok]<0) or np.any(a[ok]>len(classes))): raise ValueError('分类栅格编号与类别表不一致')
            dst=np.full(dem.shape,-9999,np.float32)
            reproject(np.where(ok,a.astype(np.float32),-9999),dst,src_transform=src.transform,src_crs=src.crs,
                      src_nodata=-9999,dst_transform=tf,dst_crs=target,dst_nodata=-9999,resampling=Resampling.mode)
            return dst, dst!=-9999
    labels,class_ok=warp_file(inputs['classification'],'分类')
    raw_water,water_ok=warp_file(inputs['water'],'水体')
    water=(raw_water==1)&water_ok&valid
    progress(15)
    slope,tpi,reliable,size=terrain(dem,good,options.resolution,options.tpi_window)
    known=reliable & class_ok & (labels>0) & water_ok
    minimum=max(1,int(math.ceil(options.water_min_area/options.resolution**2)))
    major=clean(water,minimum)
    if not major.any(): raise ValueError('没有达到所选最小面积的水体，请改选“全部有效水体”或核查水体掩膜')
    distance=ndi.distance_transform_edt(~major,sampling=options.resolution)
    zones,levels,low,urban=classify_zones(slope,tpi,distance,labels,water,valid,known,urban_ids,green_ids,options)
    area=options.resolution**2/1e6
    residential_ids=[i+1 for i,name in enumerate(classes) if name in ('Residential','居民区')]
    industrial_ids=[i+1 for i,name in enumerate(classes) if name in ('Industrial','工业区')]
    residential=valid&known&~water&np.isin(labels,residential_ids)
    industrial=valid&known&~water&np.isin(labels,industrial_ids)
    built=residential|industrial
    exposure=np.full(valid.shape,255,np.uint8)
    exposure[valid]=0
    exposure[built]=1
    exposure[built&(distance<=options.water_distance)]=2
    exposure[built&(zones==3)]=3
    exposure[built&(zones==4)]=4
    exposure_names={0:'其他地表或水体',1:'建设场景常规核查',2:'近水建设场景补充核查',
                    3:'城区低洼建设场景优先核查',4:'滨水建设低地重点核查'}
    exposure_colors=['#e7e9e4','#d9d5bd','#e7c486','#e39457','#c64f4b']
    for name,a,cat in [('高程',dem,False),('坡度',slope,False),('TPI',tpi,False),('距主要水体距离',distance,False),
                       ('敏感程度分级',levels,True),('管控建议分区',zones,True),
                       ('居民区工业区管控关注',exposure,True)]:
        _write(output/(name+'.tif'),a,valid,profile,cat)
    _save(_map(exposure,valid,profile,'居民区与工业区管控关注',
               exposure_names,exposure_colors),output,'居民区工业区管控关注专题图',True)
    exposure_rows=[]
    for scene,scene_mask in [('居民区场景',residential),('工业区场景',industrial)]:
        for code,name in exposure_names.items():
            count=int((scene_mask&(exposure==code)).sum())
            exposure_rows.append(dict(场景=scene,关注类别=name,像元数=count,
                                      面积平方公里=count*area))
    _table(output/'居民区工业区分级关注统计.csv',exposure_rows,list(exposure_rows[0]))
    progress(30)
    _save(_map(dem,valid,profile,'01 研究区与DEM输入核验',unit='高程（米）'),shots,'01_研究区与DEM')
    # Save every intermediate factor and both screening paths, independently.
    for name,a,title,unit,limits in [
        ('02_坡度',slope,'02 地形坡度','度',(0,10)),
        ('03_局部相对高程TPI',tpi,'03 局部相对高程 TPI','米',(-5,5)),
        ('04_距主要预测水体',distance,'04 距主要预测水体','米',(0,2000))]:
        _save(_map(a,valid,profile,title,unit=unit,limits=limits),shots,name)
    cover=np.zeros(dem.shape,np.uint8);cover[urban]=1;cover[water]=2;cover[~known]=3
    _save(_map(cover,valid,profile,'05 建设场景代理与水体覆盖',
               {0:'其他地表场景',1:'居民区 / 工业区场景',2:'预测水体',3:'资料不足'},
               ['#dedfce','#d8a17e','#83bfd6','#a8acb5']),shots,'05_建设覆盖与水体')
    paths=np.zeros(dem.shape,np.uint8);paths[zones==3]=1;paths[zones==4]=2;paths[water]=3
    _save(_map(paths,valid,profile,'06 双路径低地候选识别',
               {0:'其余有效范围',1:'非滨水城区低洼候选',2:'滨水建设低地候选',3:'预测水体'},
               ['#e4e5dc','#e9ae63','#cf5a55','#83bfd6']),shots,'06_双路径候选识别')
    _save(_map(levels,valid,profile,'城市内涝敏感程度分级',LEVEL_NAMES,LEVEL_COLORS),output,'敏感程度分级专题图',True)
    _save(_map(zones,valid,profile,'城市内涝分级管控建议',ZONE_NAMES,ZONE_COLORS),output,'管控建议分区专题图',True)
    progress(60)
    rows=[]
    for i,name in ZONE_NAMES.items():
        selected=valid&(zones==i);n=int(selected.sum());usable=selected&known
        rows.append(dict(分区编号=i,分区名称=name,像元数=n,面积平方公里=n*area,
                         占有效区百分比=100*n/valid.sum(),建设场景面积平方公里=int((selected&urban).sum())*area,
                         平均坡度=float(slope[usable].mean()) if usable.any() else '',
                         平均TPI米=float(tpi[usable].mean()) if usable.any() else '',
                         平均距主要水体米=float(distance[usable].mean()) if usable.any() else '',
                         识别依据=ADVICE[i][0],管控建议=ADVICE[i][1]))
    _table(output/'管控分区统计.csv',rows,list(rows[0]))
    levelrows=[dict(等级编号=i,关注等级=name,面积平方公里=int((valid&(levels==i)).sum())*area,
                    占有效区百分比=100*int((valid&(levels==i)).sum())/int(valid.sum())) for i,name in LEVEL_NAMES.items()]
    _table(output/'敏感程度统计.csv',levelrows,list(levelrows[0]))
    # Stable metric grid statistics, denominators contain only valid study pixels.
    rr,cc=np.indices(dem.shape)
    ncols=int(np.floor((w-.5)*options.resolution/options.grid_size))+1
    gid=(np.floor((rr+.5)*options.resolution/options.grid_size).astype(int)*ncols+
         np.floor((cc+.5)*options.resolution/options.grid_size).astype(int))
    grids=[]
    for g in np.unique(gid[valid]):
        m=valid&(gid==g);num=int(m.sum());row,col=divmod(int(g),ncols)
        grids.append(dict(网格编号=f'G_{row:03d}_{col:03d}',有效面积平方公里=num*area,
                          滨水重点面积平方公里=int((m&(zones==4)).sum())*area,
                          城区低洼面积平方公里=int((m&(zones==3)).sum())*area,
                          资料不足面积平方公里=int((m&(zones==6)).sum())*area,
                          重点候选占比百分比=100*int((m&np.isin(zones,[3,4])).sum())/num))
    _table(output/'网格分区统计.csv',grids,list(grids[0]))
    # GeoJSON uses 4-connected polygon faces to avoid self-touching diagonal rings.
    features=[]
    for geom,val in shapes(zones,mask=valid,transform=tf,connectivity=4):
        i=int(val)
        features.append(dict(type='Feature',properties=dict(zone_id=i,name=ZONE_NAMES[i],advice=ADVICE[i][1]),
                             geometry=transform_geom(target,'EPSG:4326',geom)))
    (output/'管控建议分区.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False),encoding='utf-8')
    patchrows=[]
    for code in (4,3):
        ids,count=ndi.label(zones==code,np.ones((3,3),np.uint8))
        for j,sl in enumerate(ndi.find_objects(ids),1):
            if sl is None: continue
            m=ids[sl]==j;n=int(m.sum());r,c=np.where(m);r=r+sl[0].start;c=c+sl[1].start
            x,y=tf*(float(c.mean()+.5),float(r.mean()+.5));lo,la=transform(target,'EPSG:4326',[x],[y])
            patchrows.append(dict(候选编号=f'C{code}_{j:04d}',类型=ZONE_NAMES[code],面积平方公里=n*area,
                                  代表经度=lo[0],代表纬度=la[0],识别依据=ADVICE[code][0],建议=ADVICE[code][1]))
    patchrows.sort(key=lambda r:r['面积平方公里'],reverse=True)
    _table(output/'重点候选区清单.csv',patchrows,['候选编号','类型','面积平方公里','代表经度','代表纬度','识别依据','建议'])
    fig=Figure(figsize=(11,7.2),facecolor='white');ax=fig.add_axes([.29,.13,.65,.77])
    vals=[r['面积平方公里'] for r in rows]; ax.barh(range(6),vals,color=ZONE_COLORS)
    ax.set_yticks(range(6));ax.set_yticklabels(list(ZONE_NAMES.values()),fontproperties=FONT,fontsize=11)
    ax.invert_yaxis();ax.set_xlabel('面积（km²）',fontproperties=FONT);ax.set_xlim(0,max(max(vals)*1.35,1))
    for i,r in enumerate(rows):ax.text(vals[i]+max(max(vals)*.015,.01),i,f"{vals[i]:.3f} km² / {r['占有效区百分比']:.1f}%",va='center',fontsize=10)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(axis='y',length=0)
    ax.grid(axis='x',color='#e2e3e0',lw=.5);ax.set_axisbelow(True)
    _save(fig,output,'管控分区统计图',True)
    fig=Figure(figsize=(13,9.5),facecolor='white');ax=fig.add_axes([.04,.04,.92,.89]);ax.axis('off')
    ax.axhline(.996,color='#314448',lw=.9)
    for j,r in enumerate(rows):
        y=.98-j*.163
        ax.axhline(y+.008,color='#bbc2c0',lw=.55)
        ax.text(0,y,f"{r['分区名称']}　{r['面积平方公里']:.3f} km²",fontproperties=FONT,fontsize=13,va='top',color='#28444b')
        text='依据：'+r['识别依据']+'。\n建议：'+ '\n　　　'.join(textwrap.wrap(r['管控建议'],width=44))
        ax.text(.01,y-.042,text,fontproperties=FONT,fontsize=11,va='top',linespacing=1.6,color='#20272b')
    _save(fig,output,'分区管控建议图',True)
    # Hash actual source files for traceability; no external data or generated rain.
    def fingerprint(path):
        p=Path(path);digest=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):digest.update(block)
        return dict(path=str(p.resolve()),bytes=p.stat().st_size,sha256=digest.hexdigest())
    meta=dict(options=asdict(options),actual_tpi_window_pixels=size,actual_tpi_window_m=size*options.resolution,
              sources={k:fingerprint(inputs[k]) for k in ('dem','classification','water','boundary')},
              classes=classes,urban_ids=urban_ids,green_ids=green_ids,crs=str(target),
              effective_area_km2=int(valid.sum())*area,study_pixels=int(admin.sum()),valid_dem_pixels=int(valid.sum()),
              unknown_pixels=int((zones==6).sum()),min_water_component_pixels=minimum,
              candidate_area_km2=int(np.isin(zones,[3,4]).sum())*area,candidate_patches=len(patchrows),
              zone_statistics=rows,level_statistics=levelrows,
              residential_industrial_attention=exposure_rows,
              method='static spatial screening; 8-connected candidate cleaning; 4-connected vector faces',
              rules={'terrain':f'TPI<{options.tpi_limit}m AND slope<={options.slope_limit}deg',
                     'urban':'Residential or Industrial scene proxy',
                     'near':f'pixel-centre distance to filtered predicted water <= {options.water_distance}m',
                     'built_attention':'residential and industrial scene pixels; near-water supplementary check, inland lowland priority, riverside lowland highest priority',
                     'ecology':'Forest/HerbaceousVegetation/Pasture scene and low gentle terrain; survey candidate only'},
              limitations=['No rainfall, drainage, river-stage or historical-inundation data were added.',
                           'Levels are relative screening categories, not calibrated flood probabilities or official zoning.',
                           'Construction is a scene proxy, not impervious fraction; green scenes do not prove storage capacity.',
                           'Distances use in-area predicted water pixels, including lakes, not surveyed banks.',
                           'DEM resolution and source classification constrain spatial detail.'],
              no_new_data=True,snapshots=[])
    for name in ('敏感程度分级专题图','管控建议分区专题图','管控分区统计图','分区管控建议图','居民区工业区管控关注专题图'):
        import shutil
        shutil.copy2(output/(name+'.png'),shots/({'敏感程度分级专题图':'07','管控建议分区专题图':'08','管控分区统计图':'09','分区管控建议图':'10','居民区工业区管控关注专题图':'11'}[name]+'_'+name+'.png'))
    meta['snapshots']=[p.name for p in sorted(shots.glob('*.png'))]
    (output/'分析参数与来源.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    report=['# 城市内涝敏感区识别与分级管控分析','',
            f"有效分析面积：{meta['effective_area_km2']:.4f} km²；城区低洼及滨水重点候选合计：{meta['candidate_area_km2']:.4f} km²。",'',
            '## 数据与方法','本次仅使用已下载影像派生的分类、水体掩膜、DEM和研究区边界，无新增或虚构雨情。',
            f'统一使用{options.resolution:g}米UTM网格。TPI窗口实际边长{size*options.resolution:g}米；TPI<{options.tpi_limit:g}米、坡度≤{options.slope_limit:g}度、滨水距离≤{options.water_distance:g}米；候选连通斑块至少{options.min_patch_pixels}像元。',
            '参数属于可调整的空间筛查设置。生态类仅列为调蓄条件核查对象；敏感程度为相对关注等级，不代表实测积水、淹没深度或实时预警。',
            '## 统计及建议']
    for row in rows:report.extend([f"### {row['分区名称']}",f"面积{row['面积平方公里']:.4f} km²，占有效区{row['占有效区百分比']:.2f}%。",'识别依据：'+row['识别依据']+'。','建议：'+row['管控建议'],''])
    report.extend(['## 居民区与工业区专项关注',
                   '居民区场景重点核查地下空间入口、住宅小区出入口、雨水口和居民通行道路的低点。工业区场景重点核查厂区出入口、地下设施、危化品存放位置及生产交通通道。实际设施及人口暴露需现场核实。',
                   '滨水建设低地列为重点核查；非滨水城区低洼建设场景列为优先核查；距主要预测水体较近但未满足低缓地形组合的建设场景列为补充核查。类别与面积见《居民区工业区分级关注统计.csv》。这些类别属于静态空间关注顺序。',
                   '专题图见《居民区工业区管控关注专题图.png》。居民区与工业区来自场景分类模型，未用本地独立标签验证，不能据此认定建筑物、厂界或人口位置。'])
    report.extend(['## 可追溯文件','输入文件路径、SHA256、参数、类别映射和全部统计见`分析参数与来源.json`。','阶段成果见`步骤成果图`；界面运行时另存窗口截图，命名中明确区分成果图与界面截图。',
                   '## 方法参考','Li B, Jiao S, Zhou Y, et al. The Causes of Waterlogging in Chinese Southern Hilly Cities Based on Hydrological Processes. Sustainability, 2024,16(17):7804. DOI:10.3390/su16177804.',
                   '该文支持从地形、建设覆盖和水文空间联系综合分析内涝，未据此声称本文具体阈值经过当地校准。'])
    (output/'分析报告与管控建议.md').write_text('\n\n'.join(report),encoding='utf-8')
    final_dir=output/'最终展示成果'
    final_dir.mkdir(exist_ok=True)
    final_files=(
        '敏感程度分级专题图.png','管控建议分区专题图.png',
        '居民区工业区管控关注专题图.png','管控分区统计图.png',
        '分区管控建议图.png','敏感程度分级.tif','管控建议分区.tif',
        '管控建议分区.geojson','居民区工业区管控关注.tif',
        '敏感程度统计.csv','管控分区统计.csv',
        '居民区工业区分级关注统计.csv','分析报告与管控建议.md',
        '分析参数与来源.json')
    for filename in final_files:
        shutil.copy2(output/filename,final_dir/filename)
    (final_dir/'阅读顺序.md').write_text(
        '# 开福区内涝敏感区与建设场景管控成果\n\n'
        '1. 查看《敏感程度分级专题图》与《管控建议分区专题图》，了解原有预警分区。\n'
        '2. 查看《居民区工业区管控关注专题图》及其分级统计，了解两类建设场景的关注位置与面积。\n'
        '3. 查看《管控分区统计图》和《分区管控建议图》，结合《分析报告与管控建议》阅读措施。\n'
        '4. TIFF 和 GeoJSON 可用于 GIS；CSV 可用于复核统计。完整中间计算和步骤截图保存在上一级目录。\n'
        '本成果为静态空间筛查与管控关注等级。\n',encoding='utf-8')
    progress(100)
    return dict(folder=str(output.resolve()),final_dir=str(final_dir.resolve()),shots=str(shots.resolve()),metadata=meta,title='城市内涝敏感区识别与分级管控',rows=len(rows))
