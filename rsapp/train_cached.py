"""CPU友好的预训练特征缓存训练，完整数据划分和独立测试。"""
import argparse,json,time
from pathlib import Path
import torch
import numpy as np
from sklearn.metrics import classification_report,confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader,TensorDataset
from torchvision.models import mobilenet_v3_small,MobileNet_V3_Small_Weights
from rsapp.train import Samples

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",default="data/EuroSAT_RGB/EuroSAT_RGB")
    parser.add_argument("--epochs",type=int,default=35)
    args=parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(42)
    out=Path("models/classifier")
    out.mkdir(parents=True,exist_ok=True)
    root=Path(args.data)
    classes=sorted(p.name for p in root.iterdir() if p.is_dir())
    paths=[p for name in classes for p in sorted((root/name).glob("*.jpg"))]
    labels=torch.tensor([classes.index(p.parent.name) for p in paths])
    train,rest=train_test_split(np.arange(len(paths)),test_size=.3,stratify=labels,random_state=42)
    val,test=train_test_split(rest,test_size=.5,stratify=labels[rest],random_state=42)
    splits={name:[str(paths[i].relative_to(root)) for i in ids] for name,ids in (("train",train),("val",val),("test",test))}
    (out/"splits.json").write_text(json.dumps(splits),encoding="utf-8")
    model=mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT).eval()
    cache=out/"features.pt"
    if cache.exists():
        features=torch.load(cache,weights_only=True)
    else:
        chunks=[]
        started=time.time()
        with torch.inference_mode():
            for index,(images,_) in enumerate(DataLoader(Samples(paths,labels),batch_size=64)):
                chunks.append(model.avgpool(model.features(images)).flatten(1))
                if index%10==0:
                    print(f"features {min((index+1)*64,len(paths))}/{len(paths)} {time.time()-started:.0f}s",flush=True)
        features=torch.cat(chunks).clone()
        torch.save(features,cache)
    model.classifier[-1]=torch.nn.Linear(model.classifier[-1].in_features,len(classes))
    optimizer=torch.optim.AdamW(model.classifier.parameters(),lr=.001)
    best=-1
    history=[]
    for epoch in range(args.epochs):
        model.classifier.train()
        total=0
        for x,y in DataLoader(TensorDataset(features[train],labels[train]),batch_size=256,shuffle=True):
            optimizer.zero_grad()
            loss=torch.nn.functional.cross_entropy(model.classifier(x),y)
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(y)
        model.classifier.eval()
        with torch.inference_mode():
            predicted=model.classifier(features[val]).argmax(1)
        report=classification_report(labels[val],predicted,output_dict=True,zero_division=0)
        score=report["macro avg"]["f1-score"]
        history.append(dict(epoch=epoch+1,loss=total/len(train),val_f1=score))
        print(history[-1],flush=True)
        if score>best:
            best=score
            torch.save(dict(state_dict=model.state_dict(),classes=classes,transform="resize224_imagenet_rgb",training="frozen pretrained backbone; trained classifier"),out/"best.pt")
    model.load_state_dict(torch.load(out/"best.pt",weights_only=True)["state_dict"])
    model.eval()
    with torch.inference_mode():
        predicted=model.classifier(features[test]).argmax(1)
    metrics=classification_report(labels[test],predicted,target_names=classes,output_dict=True,zero_division=0)
    metrics["confusion_matrix"]=confusion_matrix(labels[test],predicted).tolist()
    metrics["test_samples"]=len(test)
    (out/"test_metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    print("TEST",metrics["accuracy"],flush=True)

if __name__=="__main__":
    main()
