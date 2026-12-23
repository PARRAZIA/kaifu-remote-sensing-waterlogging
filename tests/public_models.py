"""Diagnostic check only. External model's training split may overlap these samples."""
import rsapp,torch,json
from pathlib import Path
from PIL import Image
from rsapp.pretrained import load_resnet,load_ensemble
from rsapp.core import TRANSFORM
torch.set_num_threads(4)
root=Path("data/EuroSAT_RGB/EuroSAT_RGB")
paths=json.loads(Path("models/classifier/splits.json").read_text())["test"]
for name,model in [("resnet18",load_resnet()[0]),("ensemble",load_ensemble("models/classifier/best.pt")[0])]:
 classes=sorted(p.name for p in root.iterdir() if p.is_dir())
 selected=[next(p for p in paths if Path(p).parent.name==c) for c in classes]
 transform=getattr(model,"rs_transform",TRANSFORM)
 images=[]
 for path in selected:
  with Image.open(root/path) as image:
   images.append(transform(image.convert("RGB")))
 with torch.inference_mode():
  output=model(torch.stack(images))
 assert output.shape==(10,10) and torch.isfinite(output).all()
 print(name,"diagnostic sample predictions",output.argmax(1).tolist(),flush=True)
