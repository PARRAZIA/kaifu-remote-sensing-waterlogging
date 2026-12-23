"""Verify dropdown preprocessing, crop georeferencing and output pixel values."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import rsapp,tempfile,numpy as np,rasterio
from pathlib import Path
from rasterio.transform import from_origin
from PySide6.QtWidgets import QApplication
from rsapp.app import Window
from rsapp.preprocess_ui import prepare,save_prepared,PreprocessDialog
with tempfile.TemporaryDirectory() as folder:
 root=Path(folder);source=root/'six.tif';tf=from_origin(500000,3100000,10,10)
 data=np.stack([np.full((100,120),i*100,np.uint16) for i in range(1,7)])
 with rasterio.open(source,'w',driver='GTiff',count=6,width=120,height=100,crs='EPSG:32650',transform=tf,dtype='uint16') as dst:dst.write(data)
 rgb,valid,p=prepare(source,(3,2,1),'dn',(10,20,40,30))
 assert rgb.shape==(30,40,3) and tuple(rgb[0,0])==(28,19,10)
 assert p['transform']*(0,0)==tf*(10,20)
 target=root/'rgb.tif';save_prepared(source,target,(3,2,1),'dn',(10,20,40,30))
 with rasterio.open(target) as src:
  assert src.shape==(30,40) and src.crs.to_epsg()==32650
  assert src.transform==p['transform'] and src.tags()['SOURCE_BANDS']=='3,2,1'
 try:save_prepared(source,source,(1,2,3),'p2')
 except ValueError:pass
 else:raise AssertionError('source overwrite accepted')
 app=QApplication([]);owner=Window();owner.image_path=str(source);owner.roi=(10,20,40,30)
 ui=PreprocessDialog(owner);assert ui.crop.itemText(1)=='使用当前鼠标框选范围'
 ui.preset.setCurrentIndex(3);assert ui.parameters()[0]==(3,2,1)
 assert not ui.channels[0].isEnabled()
 ui.preset.setCurrentIndex(ui.preset.count()-1);assert ui.channels[0].isEnabled()
 ui.crop.setCurrentIndex(1);ui.stretch.setCurrentIndex(4);ui.update_preview();assert ui.preview.pixmap() is not None
 ui.close();owner.close()
print('PASS: dropdown presets, custom channel selection, ROI crop, exact scaling, output transform/CRS/tags, source overwrite protection, preview')
