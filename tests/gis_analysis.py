"""Numerical GIS regression on explicitly synthetic data, not accuracy evaluation."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import tempfile,csv,json
from pathlib import Path
import numpy as np
import rsapp
import rasterio
from rasterio.transform import from_origin,xy
from rasterio.crs import CRS
from rasterio.warp import transform
from rsapp.gis import metric_inputs,kde,patches,road_density,grid_zones,changes,run_analysis,polygon_zones
p=dict(driver='GTiff',width=128,height=128,count=1,dtype='uint8',transform=from_origin(500000,3100000,10,10),crs=CRS.from_epsg(32650))
v=np.ones((128,128),bool);labels=np.ones((128,128),np.uint8);labels[60:64,60:64]=2;labels[80:84,80:84]=2
classes=['Forest','Residential'];roads=np.zeros_like(v);roads[30,10:111]=True
l,m,mp,layers=metric_inputs(labels,v,p,{'roads':roads})
assert mp['crs']==p['crs'] and m.sum()==v.sum()
out,rows,summary=patches(l,m,mp,2,4)
assert summary['patch_count']==2 and summary['total_patch_area_m2']==3200
z=grid_zones(v,p,2000)
d,rows=road_density(roads,v,z,p)
assert abs(sum(r['road_length_m'] for r in rows)-1000)<1e-6
kd,meta=kde(labels,v,p,2,50,4)
assert meta['input_points']==2 and abs(kd.sum()*100/1e6-2)<1e-6
with tempfile.TemporaryDirectory() as f:
 root=Path(f);second=labels.copy();second[10:20,10:20]=2
 with rasterio.open(root/'second.tif','w',**p) as dst:dst.write(second,1)
 changed,common,rows,matrix=changes(labels,v,p,root/'second.tif',classes)
 assert changed[common].sum()==100 and matrix[0,1]==100 and matrix.sum()==v.sum()
 x,y=xy(p['transform'],64,64);lon,lat=transform(p['crs'],'EPSG:4326',[x],[y])
 (root/'points.csv').write_text(f'longitude,latitude,population\n{lon[0]},{lat[0]},100\n',encoding='utf-8')
 kd,meta=kde(None,v,p,1,50,4,str(root/'points.csv'),'population')
 assert abs(kd.sum()*100/1e6-100)<1e-6 and meta['unit']=='人口权重/km²'
 opts=dict(class_id=2,bandwidth=50,min_pixels=4,cell=500,target='roads',edges=[100,300,500],second_path=str(root/'second.tif'))
 for kind in ['kde','zonal','roads','buffer','patches','change']:
  result=run_analysis(kind,labels,v,p,{'roads':roads},classes,root/kind,opts)
  assert (root/kind/'map.png').exists() and (root/kind/'analysis.tif').exists()
  with rasterio.open(root/kind/'analysis.tif') as src:assert src.crs.is_projected and src.nodata==-9999
  if kind=='zonal':
   with (root/kind/'statistics.csv').open(encoding='utf-8-sig') as stream:assert abs(sum(float(r['area_m2']) for r in csv.DictReader(stream))-v.sum()*100)<1e-6
 from PySide6.QtWidgets import QApplication
 from rsapp.app import Window
 from rsapp.gis_ui import GISDialog,TASKS
 app=QApplication([]);window=Window();window.classes=classes
 for _,task in TASKS:
  ui=GISDialog(window,task);assert ui.task.currentData()==task;ui.close()
 window.close()
print('PASS: metric reprojection, patch area, skeleton length, KDE count/population mass, transition matrix, six exports, dialog task configuration')
