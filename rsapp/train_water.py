"""轻量U-Net水体分割，固定划分、验证选模、独立测试及TorchScript导出。"""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader,Dataset
from PIL import Image
from sklearn.model_selection import train_test_split

class TinyUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1=self.block(3,8)
        self.e2=self.block(8,16)
        self.bottom=self.block(16,32)
        self.d2=self.block(48,16)
        self.d1=self.block(24,8)
        self.head=nn.Conv2d(8,1,1)
    def block(self,a,b):
        return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),nn.Conv2d(b,b,3,padding=1),nn.ReLU())
    def forward(self,x):
        a=self.e1(x)
        b=self.e2(nn.functional.max_pool2d(a,2))
        c=self.bottom(nn.functional.max_pool2d(b,2))
        d=self.d2(torch.cat([nn.functional.interpolate(c,size=[b.shape[2],b.shape[3]],mode="bilinear",align_corners=False),b],1))
        return self.head(self.d1(torch.cat([nn.functional.interpolate(d,size=[a.shape[2],a.shape[3]],mode="bilinear",align_corners=False),a],1)))

class Water(Dataset):
    def __init__(self,names,root,augment=False):
        self.samples=[]
        self.augment=augment
        for name in names:
            with Image.open(root/"images"/name) as image:
                x=np.asarray(image.convert("RGB").resize((128,128))).copy()
            with Image.open(root/"masks"/name) as mask:
                y=np.asarray(mask.convert("L").resize((128,128),Image.Resampling.NEAREST)).copy()>127
            self.samples.append((x,y))
    def __len__(self):
        return len(self.samples)
    def __getitem__(self,i):
        x,y=self.samples[i]
        if self.augment and torch.rand(1).item()<.5:
            x=x[:,::-1].copy()
            y=y[:,::-1].copy()
        x=torch.from_numpy(x).permute(2,0,1).float()/255
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return x,torch.from_numpy(y).float()[None]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",default="data/water")
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--roads",action="store_true")
    parser.add_argument("--output",default="models/water")
    parser.add_argument("--model-path",default="models/segmenter.ts")
    args=parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(42)
    root=Path(args.root)
    if args.roads:
        roots=[root/part for part in ("subset_train","subset_valid","subset_test")]
        import re
        scene_list=json.loads((root/"subset_scenes.json").read_text(encoding="utf-8"))
        def selected_tiles(part, split):
            stems={Path(name).stem for name in scene_list[split]}
            return sorted(p.name for p in (part/"images").glob("*.jpg")
                          if re.sub(r"_\d+_\d+$","",p.stem) in stems)
        train,val,test=[selected_tiles(part,split) for part,split in zip(roots,("train","validation","test"))]
    else:
        names=sorted(p.name for p in (root/"images").glob("*.jpg") if (root/"masks"/p.name).exists())
        train,remaining=train_test_split(names,test_size=.3,random_state=42)
        val,test=train_test_split(remaining,test_size=.5,random_state=42)
        roots=[root]*3
    if not all((train,val,test)):
        raise ValueError("训练、验证和测试集均需有样本")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    (out/"splits.json").write_text(json.dumps(dict(train=train,val=val,test=test)),encoding="utf-8")
    loaders=[DataLoader(Water(items,part,augment=i==0),batch_size=32,shuffle=i==0) for i,(items,part) in enumerate(zip((train,val,test),roots))]
    model=TinyUNet()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    def metrics(loader):
        model.eval()
        tp=fp=fn=tn=0
        with torch.inference_mode():
            for x,y in loader:
                predicted=model(x).sigmoid()>=.5
                truth=y>0
                tp+=int((predicted&truth).sum())
                fp+=int((predicted&~truth).sum())
                fn+=int((~predicted&truth).sum())
                tn+=int((~predicted&~truth).sum())
        return dict(iou=tp/max(tp+fp+fn,1),precision=tp/max(tp+fp,1),recall=tp/max(tp+fn,1),
                    accuracy=(tp+tn)/max(tp+fp+fn+tn,1),tp=tp,fp=fp,fn=fn,tn=tn)
    best=-1
    history=[]
    for epoch in range(args.epochs):
        model.train()
        total=0
        for x,y in loaders[0]:
            optimizer.zero_grad()
            logits=model(x)
            probability=logits.sigmoid()
            dice=1-(2*(probability*y).sum()+1)/(probability.sum()+y.sum()+1)
            loss=nn.functional.binary_cross_entropy_with_logits(logits,y)+dice
            loss.backward()
            optimizer.step()
            total+=loss.item()*len(x)
        report=metrics(loaders[1])
        history.append(dict(epoch=epoch+1,loss=total/len(train),validation=report))
        print(history[-1],flush=True)
        if report["iou"]>best:
            best=report["iou"]
            torch.save(model.state_dict(),out/"best.pt")
        (out/"history.json").write_text(json.dumps(history,indent=2),encoding="utf-8")
    model.load_state_dict(torch.load(out/"best.pt",weights_only=True))
    model.eval()
    result=metrics(loaders[2])
    result.update(test_images=len(test),evaluation_size=128,threshold=.5,split="held-out source scenes" if args.roads else "random image split; spatial grouping unavailable")
    (out/"test_metrics.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    torch.jit.script(model).save(args.model_path)
    print("TEST",result,flush=True)

if __name__=="__main__":
    main()
