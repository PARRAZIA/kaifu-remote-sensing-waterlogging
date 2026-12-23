"""python -m rsapp.train --data data/EuroSAT_RGB/EuroSAT_RGB --epochs 10"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from rsapp.core import TRANSFORM

class Samples(Dataset):
    def __init__(self, paths, labels):
        self.paths, self.labels = paths, labels
    def __len__(self):
        return len(self.paths)
    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return TRANSFORM(image.convert("RGB")), self.labels[index]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", default="models/classifier")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.epochs<1:
        parser.error("epochs必须大于0")
    torch.manual_seed(42)
    root, out = Path(args.data), Path(args.output)
    classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if len(classes)!=10:
        raise ValueError("数据目录应直接包含EuroSAT的10个类别目录")
    paths, labels = [], []
    for index, name in enumerate(classes):
        for path in sorted((root/name).glob("*.jpg")):
            paths.append(path)
            labels.append(index)
    train, rest = train_test_split(np.arange(len(paths)), test_size=.3, stratify=labels, random_state=42)
    val, test = train_test_split(rest, test_size=.5, stratify=np.array(labels)[rest], random_state=42)
    out.mkdir(parents=True, exist_ok=True)
    splits = {name:[str(paths[i].relative_to(root)) for i in ids] for name,ids in (("train",train),("val",val),("test",test))}
    (out/"splits.json").write_text(json.dumps(splits,indent=2),encoding="utf-8")
    def loader(ids, shuffle=False):
        return DataLoader(Samples([paths[i] for i in ids],[labels[i] for i in ids]),
                          batch_size=args.batch_size, shuffle=shuffle)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features,len(classes))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=.0001)
    loss_fn = torch.nn.CrossEntropyLoss()
    best, history = -1, []
    def evaluate(ids):
        model.eval()
        truth, predicted = [], []
        with torch.inference_mode():
            for images, targets in loader(ids):
                predicted.extend(model(images.to(device)).argmax(1).cpu().tolist())
                truth.extend(targets.tolist())
        return truth, predicted
    for epoch in range(args.epochs):
        model.train()
        total = 0
        for images, targets in loader(train,True):
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()*len(targets)
        truth, predicted = evaluate(val)
        report = classification_report(truth,predicted,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0)
        f1 = report["macro avg"]["f1-score"]
        history.append(dict(epoch=epoch+1,loss=total/len(train),val_f1=f1))
        print(history[-1], flush=True)
        (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
        if f1>best:
            best=f1
            torch.save(dict(state_dict={k:v.cpu() for k,v in model.state_dict().items()},
                            classes=classes,transform="resize224_imagenet_rgb"),out/"best.pt")
    checkpoint=torch.load(out/"best.pt",map_location=device,weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    truth,predicted=evaluate(test)
    metrics=classification_report(truth,predicted,labels=list(range(10)),target_names=classes,output_dict=True,zero_division=0)
    metrics["confusion_matrix"]=confusion_matrix(truth,predicted,labels=list(range(10))).tolist()
    (out/"test_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
