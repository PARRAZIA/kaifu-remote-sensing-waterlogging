"""Synthetic integration check; random weights verify plumbing, not accuracy."""
import os
os.environ["QT_QPA_PLATFORM"]="offscreen"
import tempfile
from pathlib import Path
import numpy as np
import torch
import rsapp
from rasterio.transform import from_origin
from rasterio.crs import CRS
from torchvision.models import mobilenet_v3_small
from PySide6.QtWidgets import QApplication,QFileDialog
from rsapp.core import classify,write_raster,read_image,propose_connections
from rsapp.analysis import statistics,evaluate
from rsapp.app import Window
from rsapp.train_segment import SmallSegmenter
from rsapp.core import segment

with tempfile.TemporaryDirectory() as folder:
    root=Path(folder)
    profile=dict(driver="GTiff",width=128,height=128,crs=CRS.from_epsg(32650),transform=from_origin(500000,3000000,10,10))
    rgb=np.full((128,128,3),128,np.uint8)
    valid=np.ones((128,128),bool)
    model=mobilenet_v3_small(num_classes=10).eval()
    labels,rows=classify(rgb,valid,model,tile_size=64)
    assert len(rows)==4
    write_raster(root/"truth.tif",labels,profile)
    report=evaluate(root/"truth.tif",labels,profile,[str(i) for i in range(10)])
    assert report["accuracy"]==1
    assert sum(item["area_m2"] for item in statistics(labels,profile,[str(i) for i in range(10)]))==1638400
    torch.jit.script(SmallSegmenter().eval()).save(str(root/"segment.ts"))
    assert segment(rgb,valid,root/"segment.ts").shape==(128,128)
    app=QApplication([])
    window=Window()
    window.rgb,window.valid,window.profile=rgb,valid,profile
    window.labels,window.rows,window.classes=labels,rows,[str(i) for i in range(10)]
    window.redraw()
    window.table.selectRow(0)
    previous=window.rows[0]["label"]
    window.choice.setCurrentIndex((previous+1)%10)
    window.correct()
    window.restore()
    assert window.rows[0]["label"]==previous
    window.segmentation_mask=np.zeros((128,128),bool)
    window.edit_mask=True
    window.canvas_click(50,50,1)
    assert window.segmentation_mask[50,50]
    window.undo_mask()
    assert not window.segmentation_mask[50,50]
    QFileDialog.getExistingDirectory=lambda *a:str(root)
    window.export()
    while window.worker.isRunning():
        app.processEvents()
        window.worker.wait(10)
    app.processEvents()
    assert (root/"map.png").exists()
    assert (root/"classification.geojson").exists()
    project=root/"project.json"
    window.image_path=str(root/"input.tif")
    import rasterio
    with rasterio.open(window.image_path,"w",**dict(profile,count=3,dtype="uint8")) as destination:
        destination.write(np.moveaxis(rgb,-1,0))
    QFileDialog.getSaveFileName=lambda *a:(str(project),"")
    window.save_project()
    QFileDialog.getOpenFileName=lambda *a:(str(project),"")
    window.load_project()
    assert window.segmentation_mask.shape==(128,128)
    assert len(window.rows)==4
    from rsapp.core import propose_connections
    lines=np.zeros((64,64),bool)
    lines[30,5:25]=True
    lines[30,35:55]=True
    suggestions=propose_connections(lines)
    assert suggestions[30,25:35].all()
    from rsapp.analysis import evaluate_binary
    binary=evaluate_binary(root/"truth.tif",np.ones((128,128),bool),profile,valid)
    assert binary["recall"]==1
    print("PASS: classification, segmentation, evaluation, area, Qt editing, raster/vector/map export")


