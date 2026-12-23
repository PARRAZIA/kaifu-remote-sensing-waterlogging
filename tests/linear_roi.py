"""Regression: rectangle drag, centerline branches/loops, raster georeferencing."""
import os
os.environ["QT_QPA_PLATFORM"]="offscreen"
import tempfile,json
from pathlib import Path
import rsapp
import numpy as np
from rasterio.transform import from_origin
from rasterio.crs import CRS
from PySide6.QtWidgets import QApplication,QMessageBox
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt,QPointF
from rsapp.app import Window
from rsapp.linear import centerlines,export_lines,road_candidates
app=QApplication([])
window=Window()
window.rgb=np.full((128,128,3),100,np.uint8)
window.valid=np.ones((128,128),bool)
window.profile=dict(transform=from_origin(500000,3000000,1,1),crs=CRS.from_epsg(32650),width=128,height=128)
window.redraw()
window.show()
app.processEvents()
seen=[]
window.labels=np.ones((128,128),np.uint8)
window.classes=["Forest"]
window.statistics_chart=lambda:seen.append(window.roi)
for canvas in (window.original_view,window.view):
    window.select_region()
    click=canvas.mapFromScene(QPointF(30,30))
    QTest.mouseClick(canvas.viewport(),Qt.MouseButton.LeftButton,pos=click)
    assert len(seen)==(0 if canvas is window.original_view else 1)
    assert canvas.selecting
    window.select_region()
    start=canvas.mapFromScene(QPointF(10,10))
    end=canvas.mapFromScene(QPointF(70,60))
    QTest.mousePress(canvas.viewport(),Qt.MouseButton.LeftButton,pos=start)
    QTest.mouseMove(canvas.viewport(),end)
    QTest.mouseRelease(canvas.viewport(),Qt.MouseButton.LeftButton,pos=end)
    assert window.roi is not None
    assert 58<=window.roi[2]<=63,window.roi
assert len(seen)==2
mask=np.zeros((32,32),bool)
mask[16,3:29]=True
mask[5:17,16]=True
lines=centerlines(mask,window.profile["transform"])
assert len(lines)==3,len(lines)
ring=np.zeros((32,32),bool)
ring[5,5:25]=ring[24,5:25]=True
ring[5:25,5]=ring[5:25,24]=True
assert centerlines(ring,window.profile["transform"])
with tempfile.TemporaryDirectory() as folder:
    target=export_lines(Path(folder)/"roads.geojson",mask,window.profile,"roads")
    data=json.loads(target.read_text())
    assert all(item["geometry"]["type"]=="LineString" for item in data["features"])
    assert all(item["properties"]["length_m"]>0 for item in data["features"])
    assert export_lines(Path(folder)/"local.geojson",mask,dict(window.profile,crs=None),"rivers").suffix==".json"
assert not road_candidates(window.rgb,window.valid).any()
window.clear_region()
window.install_linear("roads",np.ones((128,128),bool))
window.install_linear("rivers",np.zeros((128,128),bool))
assert window.linear_layers["roads"].all()
print("PASS: drag ROI on both views, branches, cycles, geographic lines, pixel fallback, independent layers")
window.close()

