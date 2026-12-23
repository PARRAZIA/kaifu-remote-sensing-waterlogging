import rsapp,tempfile,numpy as np,rasterio
from pathlib import Path
from rasterio.transform import from_origin
from rsapp.clip import clip_raster,load_faces
with tempfile.TemporaryDirectory() as folder:
 p=Path(folder);src=p/'a.tif';data=np.ones((6,20,20),np.uint16)*123
 with rasterio.open(src,'w',driver='GTiff',width=20,height=20,count=6,dtype='uint16',transform=from_origin(0,20,1,1),crs='EPSG:32650') as dst:dst.write(data)
 f=[dict(geometry=dict(type='Polygon',coordinates=[[[2,18],[12,18],[12,8],[2,8],[2,18]],[[5,15],[5,12],[8,12],[8,15],[5,15]]]))]
 result=clip_raster(src,p/'b.tif',f,'EPSG:32650');assert result['valid_pixels']==91
 with rasterio.open(p/'b.tif') as dst:assert dst.count==6 and dst.shape==(10,10) and dst.dtypes[0]=='uint16' and (dst.read(1)[dst.dataset_mask()>0]==123).all()
 print('PASS polygon hole, spatial transform, original bands and dtype')
features,crs,note=load_faces('data/boundaries/changsha_local_wgs84.geojson')
result=clip_raster(r'C:/Users/y/Downloads/Changsha_S2_Median-0000000000-0000013568.tif','changsha_admin_clip.tif',features,crs)
print(result)
