"""二分类分割训练：image目录内RGB PNG，与mask目录同名0/255 PNG成对。"""
import argparse
from pathlib import Path
import torch
from PIL import Image
import numpy as np
from torch.utils.data import Dataset,DataLoader
from sklearn.model_selection import train_test_split

class SmallSegmenter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=torch.nn.Sequential(
            torch.nn.Conv2d(3,16,3,padding=1),torch.nn.ReLU(),
            torch.nn.Conv2d(16,32,3,padding=1),torch.nn.ReLU(),
            torch.nn.Conv2d(32,32,3,padding=2,dilation=2),torch.nn.ReLU(),
            torch.nn.Conv2d(32,16,3,padding=1),torch.nn.ReLU(),
            torch.nn.Conv2d(16,1,1))
    def forward(self,x):
        return self.layers(x)

class Pairs(Dataset):
    def __init__(self,files,masks):
        self.files,self.masks=files,Path(masks)
    def __len__(self):
        return len(self.files)
    def __getitem__(self,index):
        path=self.files[index]
        with Image.open(path) as image:
            image=np.asarray(image.convert("RGB").resize((256,256))).copy()
        with Image.open(self.masks/path.name) as mask:
            mask=np.asarray(mask.convert("L").resize((256,256),Image.Resampling.NEAREST)).copy()>127
        x=torch.from_numpy(image).permute(2,0,1).float()/255
        x=(x-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
        return x,torch.from_numpy(mask).float()[None]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--images",required=True)
    parser.add_argument("--masks",required=True)
    parser.add_argument("--epochs",type=int,default=10)
    parser.add_argument("--output",default="models/segmenter.ts")
    args=parser.parse_args()
    files=sorted(Path(args.images).glob("*.png"))
    if len(files)<10 or args.epochs<1:
        raise ValueError("至少10对PNG样本且epochs大于0")
    for image in files:
        if not (Path(args.masks)/image.name).exists():
            raise ValueError(f"缺少标注 {image.name}")
    train,val=train_test_split(files,test_size=.2,random_state=42)
    torch.manual_seed(42)
    model=SmallSegmenter()
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    criterion=torch.nn.BCEWithLogitsLoss()
    best=float("inf")
    output=Path(args.output)
    output.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for x,y in DataLoader(Pairs(train,args.masks),batch_size=4,shuffle=True):
            optimizer.zero_grad()
            loss=criterion(model(x),y)
            loss.backward()
            optimizer.step()
        model.eval()
        total=0
        with torch.inference_mode():
            for x,y in DataLoader(Pairs(val,args.masks),batch_size=4):
                total+=criterion(model(x),y).item()*len(x)
        value=total/len(val)
        print(f"epoch={epoch+1} validation_loss={value:.5f}",flush=True)
        if value<best:
            best=value
            torch.jit.script(model).save(str(output))
if __name__=="__main__":
    main()
