import rsapp,torch,json
from pathlib import Path
from rsapp.app import Window
from rsapp.analysis import evaluate_binary
from PySide6.QtWidgets import QApplication
import os
os.environ["QT_QPA_PLATFORM"]="offscreen"
torch.set_num_threads(4)
app=QApplication([])
window=Window()
window.water_demo()
errors=[]
window.error=errors.append
window.run_segment()
while window.worker.isRunning():
    app.processEvents()
    window.worker.wait(10)
app.processEvents()
assert not errors, errors
assert hasattr(window,"segmentation_mask")
result=evaluate_binary("demo/water_reference.tif",window.segmentation_mask,window.profile,window.valid)
Path("demo/water_validation.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
print("REAL UI SEGMENTATION PASS",result)
