"""Local metric GIS analysis. All densities are descriptive estimates, not population inference."""
import csv,json,math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import reproject,Resampling,calculate_default_transform,transform as project_points,transform_geom
from rasterio.transform import array_bounds,rowcol
from rasterio.features import rasterize
from scipy import ndimage as ndi
from skimage.measure import regionprops
from rsapp.presentation import class_name,COLORS
from rsapp.charts import FONT
from matplotlib.figure import Figure

NODATA=-9999.

def metric_inputs(labels,valid,profile,layers,roi=None):
    """Nearest-neighbor warp to a local UTM, never calculate area in angular units."""
    if not profile.get('crs'): raise ValueError('影像缺少坐标系，无法进行米制GIS分析')
    crs=CRS.from_user_input(profile['crs'])
    h,w=valid.shape
    bounds=array_bounds(h,w,profile['transform'])
    lon,lat=project_points(crs,'EPSG:4326',[(bounds[0]+bounds[2])/2],[(bounds[1]+bounds[3])/2])
    if not -80<=lat[0]<=84: raise ValueError('目前仅支持UTM纬度范围内的局地分析')
    target=CRS.from_epsg((32600 if lat[0]>=0 else 32700)+min(60,max(1,int((lon[0]+180)/6)+1)))
    tf,width,height=calculate_default_transform(crs,target,w,h,*bounds)
    if width*height>20_000_000: raise ValueError('分析网格超过2000万像元，请先裁剪研究区')
    def warp(a):
        out=np.zeros((height,width),np.uint16)
        reproject(np.asarray(a,dtype=np.uint16),out,src_transform=profile['transform'],src_crs=crs,dst_transform=tf,dst_crs=target,resampling=Resampling.nearest)
        return out
    selected=valid.copy()
    if roi:
        x,y,rw,rh=roi
        selected[:]=False;selected[y:y+rh,x:x+rw]=valid[y:y+rh,x:x+rw]
    v=warp(selected)>0
    if not v.any(): raise ValueError('分析范围无有效像元')
    p=dict(driver='GTiff',width=width,height=height,count=1,dtype='float32',transform=tf,crs=target,nodata=NODATA)
    return (warp(labels) if labels is not None else None),v,p,{k:warp(np.asarray(mask,dtype=bool)&valid)>0 for k,mask in layers.items()}

def write_tif(path,data,valid,p):
    out=np.where(valid,data,NODATA).astype('float32')
    with rasterio.open(path,'w',**p,compress='deflate') as dst: dst.write(out,1)

def table(path,rows):
    if not rows: return
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def map_figure(data,valid,p,title,unit,categorical=False):
    fig=Figure(figsize=(10,8),layout='constrained',facecolor='white')
    ax=fig.add_subplot()
    bounds=array_bounds(*valid.shape,p['transform'])
    im=ax.imshow(np.ma.array(data,mask=~valid),extent=[bounds[0],bounds[2],bounds[1],bounds[3]],interpolation='nearest',cmap='tab20' if categorical else 'YlOrRd',vmin=None if categorical else 0)
    ax.set_title(title,fontproperties=FONT,fontsize=16,pad=14)
    ax.set_xlabel('Easting (m)');ax.set_ylabel('Northing (m)');ax.ticklabel_format(style='plain',useOffset=False)
    cb=fig.colorbar(im,ax=ax,shrink=.75,pad=.03);cb.set_label(unit,fontproperties=FONT)
    fig.text(.02,.005,f"{p['crs']} | 估计结果，需结合输入精度解释",fontproperties=FONT,fontsize=9)
    return fig

def grid_zones(valid,p,cell):
    if cell<=0: raise ValueError('网格大小必须为正数')
    h,w=valid.shape
    xx=np.floor((np.arange(w)+.5)*p['transform'].a/cell).astype(int)
    yy=np.floor((np.arange(h)+.5)*abs(p['transform'].e)/cell).astype(int)
    return yy[:,None]*(xx.max()+1)+xx[None,:]+1

def polygon_zones(path,valid,p):
    d=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if d.get('crs'): raise ValueError('GeoJSON必须采用RFC7946经纬度WGS84，不能包含其他CRS声明')
    geoms=[]
    for feature in d.get('features',[]):
        g=feature.get('geometry')
        if not g or g['type'] not in ('Polygon','MultiPolygon'): raise ValueError('分区文件仅支持Polygon/MultiPolygon')
        geoms.append(transform_geom('EPSG:4326',p['crs'],g))
    if not geoms: raise ValueError('分区文件没有多边形')
    cover=rasterize([(g,1) for g in geoms],out_shape=valid.shape,transform=p['transform'],merge_alg=rasterio.enums.MergeAlg.add,dtype='uint16')
    if (cover>1).any(): raise ValueError('分区多边形存在重叠，请先修复；当前按像元中心判定')
    return rasterize([(g,i+1) for i,g in enumerate(geoms)],out_shape=valid.shape,transform=p['transform'],dtype='int32')

def class_rows(labels,valid,zones,classes,p):
    area=abs(p['transform'].a*p['transform'].e)
    rows=[]
    for zone in np.unique(zones[valid & (zones>0)]):
        selected=valid & (zones==zone);total=int(selected.sum())
        for i,name in [(0,'未分类')]+[(j,class_name(n)) for j,n in enumerate(classes,1)]:
            count=int((selected & (labels==i)).sum())
            rows.append(dict(zone_id=int(zone),class_id=i,category=name,pixels=count,area_m2=count*area,proportion=count/total,total_valid_area_m2=total*area))
    return rows

def kde(labels,valid,p,class_id,bandwidth,min_pixels=4,points_path='',weight_field=''):
    if bandwidth<max(p['transform'].a,abs(p['transform'].e)): raise ValueError('核带宽应至少等于一个分析像元尺寸')
    seeds=np.zeros(valid.shape,float); points=[];omitted=0
    if points_path:
        with Path(points_path).open(encoding='utf-8-sig',newline='') as f:
            for line in csv.DictReader(f):
                lon,lat=float(line['longitude']),float(line['latitude'])
                weight=float(line[weight_field]) if weight_field else 1.
                if not all(np.isfinite([lon,lat,weight])) or not(-180<=lon<=180 and -90<=lat<=90) or weight<0: raise ValueError('点经纬度或权重非法，权重须非负有限数')
                points.append((lon,lat,weight))
        if not points: raise ValueError('CSV没有点数据')
        xs,ys=project_points('EPSG:4326',p['crs'],[a[0] for a in points],[a[1] for a in points])
        rr,cc=rowcol(p['transform'],xs,ys)
        for r,c,point in zip(rr,cc,points):
            if 0<=r<valid.shape[0] and 0<=c<valid.shape[1]: seeds[r,c]+=point[2]
            else: omitted+=1
    else:
        if labels is None: raise ValueError('需先分类或导入点CSV')
        patches,_=ndi.label((labels==class_id)&valid,np.ones((3,3)))
        for prop in regionprops(patches):
            if prop.area>=min_pixels:
                r,c=prop.centroid;seeds[min(int(r),valid.shape[0]-1),min(int(c),valid.shape[1]-1)]+=1
                points.append((r,c,1))
    if seeds.sum()<=0: raise ValueError('分析网格中没有正权重点/目标斑块，请调整类别、阈值或范围')
    dy,dx=abs(p['transform'].e),p['transform'].a
    density=ndi.gaussian_filter(seeds,sigma=(bandwidth/dy,bandwidth/dx),mode='constant',truncate=4)*1e6/(dx*dy)
    return density,dict(input_points=len(points),omitted_outside_grid=omitted,in_grid_weight=float(seeds.sum()),bandwidth_sigma_m=bandwidth,kernel='Gaussian; raster binned; truncate 4 sigma; no edge correction',unit='人口权重/km²' if weight_field else '聚落或事件点/km²')

def patches(labels,valid,p,class_id,min_pixels):
    raw,_=ndi.label((labels==class_id)&valid,np.ones((3,3)))
    sizes=np.bincount(raw.ravel());keep=sizes>=min_pixels;keep[0]=False
    out,_=ndi.label(keep[raw],np.ones((3,3)))
    area=abs(p['transform'].a*p['transform'].e)
    rows=[dict(patch_id=int(r.label),pixels=int(r.area),area_m2=float(r.area*area)) for r in regionprops(out)]
    total=sum(r['area_m2'] for r in rows)
    summary=dict(patch_count=len(rows),total_patch_area_m2=total,largest_patch_share=max([r['area_m2'] for r in rows],default=0)/max(total,1),patches_per_km2=len(rows)/(valid.sum()*area/1e6),connectivity=8,min_pixels=min_pixels)
    return out,rows,summary

def road_density(mask,valid,zones,p):
    from rsapp.linear import centerlines
    lengths={}
    # Split each centerline edge at cell scale; deposit midpoint length into zones.
    for line in centerlines(mask,p['transform']):
        for a,b in zip(line,line[1:]):
            r,c=rowcol(p['transform'],(a[0]+b[0])/2,(a[1]+b[1])/2)
            if 0<=r<valid.shape[0] and 0<=c<valid.shape[1] and valid[r,c]:
                z=int(zones[r,c]);lengths[z]=lengths.get(z,0)+math.hypot(b[0]-a[0],b[1]-a[1])
    area=abs(p['transform'].a*p['transform'].e)
    out=np.zeros(valid.shape);rows=[]
    for z in np.unique(zones[valid]):
        selected=valid&(zones==z);a=selected.sum()*area;length=lengths.get(int(z),0);d=length/1000/(a/1e6)
        out[selected]=d;rows.append(dict(zone_id=int(z),valid_area_m2=float(a),road_length_m=length,density_km_per_km2=d))
    return out,rows

def changes(labels,valid,p,path,classes):
    with rasterio.open(path) as src:
        if not src.crs: raise ValueError('第二期分类缺少坐标系')
        raw=src.read(1);sv=(src.read_masks(1)>0)&np.isfinite(raw)
        if np.any(sv&((raw<0)|(raw>len(classes))|(raw!=np.floor(raw)))): raise ValueError('第二期须为同一编码体系的整数类别栅格（0为未知）')
        other=np.zeros(valid.shape,np.uint16);ov=np.zeros(valid.shape,np.uint8)
        for source,dest in [(np.where(sv,raw,0).astype('uint16'),other),(sv.astype('uint8'),ov)]:
            reproject(source,dest,src_transform=src.transform,src_crs=src.crs,dst_transform=p['transform'],dst_crs=p['crs'],resampling=Resampling.nearest)
    common=valid&(ov>0)&(labels>0)&(other>0)
    if not common.any(): raise ValueError('两期没有共同有效分类范围')
    area=abs(p['transform'].a*p['transform'].e)
    matrix=np.bincount((labels[common]-1)*len(classes)+(other[common]-1),minlength=len(classes)**2).reshape(len(classes),len(classes))
    rows=[dict(from_class=class_name(a),to_class=class_name(b),pixels=int(matrix[i,j]),area_m2=float(matrix[i,j]*area)) for i,a in enumerate(classes) for j,b in enumerate(classes)]
    return (labels!=other).astype('uint8'),common,rows,matrix

def density_hotspots(density,valid,percentile=80):
    if not 0<percentile<95:raise ValueError('热点分位数应在0和95之间')
    values=density[valid & np.isfinite(density) & (density>0)]
    result=np.zeros(valid.shape,np.uint8)
    if not values.size:raise ValueError('有效范围内没有正密度像元，不能识别热点')
    high,core=np.percentile(values,[percentile,min(percentile+10,95)])
    selected=valid & (density>0)
    result[selected & (density>=high)]=1
    result[selected & (density>=core)]=2
    meta=dict(hotspot_method='positive-density quantiles, descriptive; no significance test',hotspot_threshold=float(high),core_threshold=float(core),hotspot_percentile=percentile,actual_hotspot_share=float(((result>0)&valid).sum()/valid.sum()))
    return result,meta


def run_analysis(kind,labels,valid,profile,layers,classes,folder,options,roi=None,progress=lambda p:None):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    labels,v,p,layers=metric_inputs(labels,valid,profile,layers,roi);progress(20)
    if labels is not None and np.any(v & (labels>len(classes))): raise ValueError('当前类别编码超出类别表')
    dx,dy=p['transform'].a,abs(p['transform'].e)
    metadata=dict(task=kind,options=options,crs=str(p['crs']),transform=list(p['transform']),valid_pixels=int(v.sum()),roi=roi,class_order=classes,area_method='local UTM pixel centre, nearest neighbor',warning='输入分类与候选线的误差会传递；结果不是法定用地、实际人口或因果关系')
    rows=[];fig2=None
    if kind=='kde':
        out,summary=kde(labels,v,p,options['class_id'],options['bandwidth'],options['min_pixels'],options.get('points_path',''),options.get('weight_field',''))
        metadata.update(summary);unit=summary['unit'];title='人口权重点核密度' if options.get('weight_field') else '聚落 / 事件点核密度'
        rows=[dict(metric=k,value=value) for k,value in summary.items()]
        hot,hotmeta=density_hotspots(out,v,options.get('hotspot_percentile',80))
        metadata.update(hotmeta)
        write_tif(folder/'hotspots.tif',hot,v,p)
        regions,_=ndi.label(hot>0,np.ones((3,3)))
        area=abs(p['transform'].a*p['transform'].e)
        region_rows=[]
        for patch in regionprops(regions,intensity_image=out):
            region_rows.append(dict(hotspot_id=int(patch.label),area_m2=float(patch.area*area),mean_density=float(patch.intensity_mean),max_density=float(patch.intensity_max)))
        table(folder/'hotspot_regions.csv',region_rows)
        from rasterio.features import shapes
        features=[]
        for geom,value in shapes(regions.astype('int32'),mask=(hot>0)&v,transform=p['transform'],connectivity=8):
            features.append(dict(type='Feature',geometry=transform_geom(p['crs'],'EPSG:4326',geom),properties=region_rows[int(value)-1]))
        (folder/'hotspots.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features),ensure_ascii=False),encoding='utf-8')
        hotfig=map_figure(hot,v,p,'热点区分析（密度高值分区）','分区类型',True)
        from matplotlib.colors import ListedColormap
        hotfig.axes[0].images[0].set_cmap(ListedColormap(['#eeeeee','#ffbb66','#c62929']))
        hotfig.axes[0].images[0].set_clim(-.5,2.5)
        hotfig.axes[1].set_yticks([0,1,2],['其他区域','热点区','核心热点'],fontproperties=FONT)
        hotfig.savefig(folder/'hotspots.png',dpi=160);hotfig.savefig(folder/'hotspots.pdf')

    elif kind=='zonal':
        if labels is None: raise ValueError('请先完成分类')
        out=polygon_zones(options['zones_path'],v,p) if options.get('zones_path') else grid_zones(v,p,options['cell'])
        rows=class_rows(labels,v,out,classes,p)
        if not rows: raise ValueError('分区与有效研究区没有重叠')
        unit='分区编号';title='地表分类分区统计'
        totals={r['zone_id']:r['total_valid_area_m2'] for r in rows}
        zones=sorted(totals,key=totals.get,reverse=True)[:20]
        fig2=Figure(figsize=(12,7),layout='constrained');ax=fig2.add_subplot();base=np.zeros(len(zones))
        for i,name in [(0,'未分类')]+[(j,class_name(n)) for j,n in enumerate(classes,1)]:
            values=np.array([next(r['proportion'] for r in rows if r['zone_id']==z and r['class_id']==i) for z in zones])
            ax.bar(range(len(zones)),values,bottom=base,label=name,color=('#b8bec5' if i==0 else COLORS[(i-1)%len(COLORS)]));base+=values
        ax.set_xticks(range(len(zones)),[str(z) for z in zones],rotation=45)
        ax.set_xlabel('分区编号（有效面积最大的前20区；完整结果见CSV）',fontproperties=FONT)
        ax.set_ylabel('有效面积比例',fontproperties=FONT);ax.legend(prop=FONT,bbox_to_anchor=(1.02,1),loc='upper left')
        ax.set_title('各分区地表覆盖组成',fontproperties=FONT)
    elif kind=='buffer':
        if labels is None: raise ValueError('请先完成分类')
        target=layers.get(options['target'])
        if target is None or not target.any(): raise ValueError('尚无该目标的独立提取掩膜，请先提取或导入')
        edges=options['edges']
        if not edges or not np.all(np.isfinite(edges)) or edges[0]<=0 or any(b<=a for a,b in zip(edges,edges[1:])): raise ValueError('距离必须为递增正数')
        dist=ndi.distance_transform_edt(~target,sampling=(dy,dx));out=np.zeros(v.shape,np.int32)
        for i,(lo,hi) in enumerate(zip([0]+edges[:-1],edges),1): out[(dist>lo)&(dist<=hi)&~target]=i
        rows=class_rows(labels,v,out,classes,p)
        if not rows: raise ValueError('有效范围内没有环带像元')
        for r in rows: r.update(from_m=([0]+edges[:-1])[r['zone_id']-1],to_m=edges[r['zone_id']-1])
        fig2=Figure(figsize=(10,6),layout='constrained');ax=fig2.add_subplot()
        for i,name in enumerate(classes,1):
            vals=[next((r['proportion'] for r in rows if r['zone_id']==z and r['class_id']==i),np.nan) for z in range(1,len(edges)+1)]
            ax.plot(edges,vals,marker='o',label=class_name(name),color=COLORS[(i-1)%len(COLORS)])
        ax.set_xlabel('环带外边界距离 (m)',fontproperties=FONT);ax.set_ylabel('有效像元比例',fontproperties=FONT)
        ax.legend(prop=FONT,bbox_to_anchor=(1.02,1),loc='upper left');ax.set_title('距提取目标边缘的覆盖梯度',fontproperties=FONT)
        unit='不重叠环带编号';title='道路 / 河流边缘距离环带';metadata['distance_reference']='extracted mask pixel centres; excludes target; not vector centreline'
    elif kind=='roads':
        mask=layers.get('roads')
        if mask is None or not mask.any(): raise ValueError('请先提取道路，或导入道路掩膜')
        out,rows=road_density(mask,v,grid_zones(v,p,options['cell']),p);unit='km/km²';title='道路中心线长度密度（网格）'
        metadata['length_method']='skeleton graph Euclidean segments; zone assigned by segment midpoint; denominator valid study area'
    elif kind=='patches':
        if labels is None: raise ValueError('请先完成分类')
        out,rows,summary=patches(labels,v,p,options['class_id'],options['min_pixels']);metadata.update(summary)
        if not rows: raise ValueError('没有满足面积阈值的目标斑块')
        unit='斑块编号';title='目标地物斑块分布'
        table(folder/'patch_summary.csv',[summary])
        fig2=Figure(figsize=(10,6),layout='constrained');ax=fig2.add_subplot()
        ax.hist([r['area_m2']/1e4 for r in rows],bins=min(30,max(1,len(rows))),color='#369568',edgecolor='white')
        ax.set_xlabel('斑块面积 (ha)',fontproperties=FONT);ax.set_ylabel('斑块数量',fontproperties=FONT)
        ax.set_title('目标类别斑块面积分布',fontproperties=FONT)
    elif kind=='change':
        if labels is None: raise ValueError('请先完成分类')
        out,v,rows,matrix=changes(labels,v,p,options['second_path'],classes)
        metadata['common_valid_pixels']=int(v.sum());metadata['changed_pixels']=int(out[v].sum())
        unit='0=未变化，1=变化';title='两期地表分类变化'
        fig2=Figure(figsize=(11,9),layout='constrained');ax=fig2.add_subplot();im=ax.imshow(matrix,cmap='YlOrRd')
        ax.set_xticks(range(len(classes)),[class_name(n) for n in classes],rotation=45,ha='right',fontproperties=FONT)
        ax.set_yticks(range(len(classes)),[class_name(n) for n in classes],fontproperties=FONT)
        ax.set_xlabel('第二期',fontproperties=FONT);ax.set_ylabel('当前期',fontproperties=FONT);ax.set_title('类别转移像元数',fontproperties=FONT);fig2.colorbar(im,ax=ax)
    else: raise ValueError('未知分析类型')
    progress(80)
    write_tif(folder/'analysis.tif',out,v,p);table(folder/'statistics.csv',rows)
    fig=map_figure(out,v,p,title,unit,kind in ('zonal','buffer','patches'))
    fig.savefig(folder/'map.png',dpi=160);fig.savefig(folder/'map.pdf')
    if fig2:
        fig2.savefig(folder/'chart.png',dpi=160);fig2.savefig(folder/'chart.pdf')
    (folder/'parameters.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    progress(100)
    return dict(folder=str(folder.resolve()),title=title,rows=len(rows),metadata=metadata)
