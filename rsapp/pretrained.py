"""公开 Sentinel-2 六波段权重适配。来源与预处理保存在本地模型卡。"""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject,Resampling
import torch

def pretrained_water(path,profile,valid,progress=lambda value:None):
    import segmentation_models_pytorch as smp
    model=smp.create_model("unetplusplus",encoder_name="efficientnet-b4",encoder_weights=None,in_channels=6,classes=2)
    weights=Path(__file__).resolve().parent.parent/"models/pretrained_s2/model.pth"
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    model.eval()
    channels=[]
    with rasterio.open(path) as source:
        descriptions=list(source.descriptions)
        names=("B2","B3","B4","B8","B11","B12")
        if not all(name in descriptions for name in names):
            raise ValueError("需原始六波段B2/B3/B4/B8/B11/B12数据")
        for name in names:
            array=np.full(valid.shape,np.nan,np.float32)
            reproject(rasterio.band(source,descriptions.index(name)+1),array,
                src_transform=source.transform,src_crs=source.crs,src_nodata=source.nodata,
                dst_transform=profile["transform"],dst_crs=profile["crs"],dst_nodata=np.nan,resampling=Resampling.bilinear)
            channels.append(array)
    data=np.stack(channels)
    allowed=valid & np.all(np.isfinite(data),axis=0)
    values=data[:,allowed]
    if not values.size:
        raise ValueError("没有重叠有效像元")
    # GeoAI reference divides raw Sentinel DN values by 255.
    reflectance=np.percentile(values,99)<2
    data=np.nan_to_num(data)*(10000/255 if reflectance else 1/255)
    h,w=valid.shape
    def starts(length):
        positions=list(range(0,max(length-512,0)+1,256))
        if positions[-1]!=max(length-512,0):
            positions.append(max(length-512,0))
        return positions
    positions=[(y,x) for y in starts(h) for x in starts(w)]
    total=np.zeros((h,w),np.float32);denominator=np.zeros((h,w),np.float32)
    ramp=np.maximum(np.hanning(512),.05)
    weight=(ramp[:,None]*ramp[None,:]).astype(np.float32)
    with torch.inference_mode():
        for index,(y,x) in enumerate(positions):
            tile=data[:,y:y+512,x:x+512]
            th,tw=tile.shape[1:]
            tile=np.pad(tile,((0,0),(0,512-th),(0,512-tw)),mode="edge")
            probability=model(torch.from_numpy(tile[None].astype(np.float32))).softmax(1)[0,1].numpy()[:th,:tw]
            total[y:y+th,x:x+tw]+=probability*weight[:th,:tw]
            denominator[y:y+th,x:x+tw]+=weight[:th,:tw]
            progress(int((index+1)*100/len(positions)))
    probability=total/np.maximum(denominator,1e-8)
    return (probability>=.5)&allowed,probability

def load_resnet():
    import json,timm
    from safetensors.torch import load_file
    from timm.data import create_transform
    root=Path(__file__).resolve().parent.parent/"models/resnet18_eurosat"
    config=json.loads((root/"config.json").read_text(encoding="utf-8"))
    base=timm.create_model(config["architecture"],pretrained=False,num_classes=config["num_classes"])
    base.load_state_dict(load_file(str(root/"model.safetensors")))
    classes=sorted(config["label_names"])
    order=[config["label_names"].index(name) for name in classes]
    class OrderedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.base=base
        def forward(self,images):
            return self.base(images)[:,order]
    model=OrderedModel().eval()
    cfg=config["pretrained_cfg"]
    model.rs_transform=create_transform(input_size=tuple(cfg["input_size"]),is_training=False,
        mean=tuple(cfg["mean"]),std=tuple(cfg["std"]),interpolation=cfg["interpolation"],crop_pct=cfg["crop_pct"])
    model.source_config=config
    return model,classes

def load_ensemble(mobile_path):
    from rsapp.core import load_classifier
    mobile,classes=load_classifier(mobile_path)
    resnet,resnet_classes=load_resnet()
    if classes!=resnet_classes:
        raise ValueError("两个模型的类别不一致")
    config=resnet.source_config["pretrained_cfg"]
    class Ensemble(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mobile=mobile
            self.resnet=resnet
        def forward(self,images):
            raw=images*images.new_tensor([.229,.224,.225])[None,:,None,None]+images.new_tensor([.485,.456,.406])[None,:,None,None]
            size=int(224/config["crop_pct"])
            resized=torch.nn.functional.interpolate(raw,size=(size,size),mode="bicubic",align_corners=False,antialias=True)
            offset=(size-224)//2
            cropped=resized[:,:,offset:offset+224,offset:offset+224]
            normalized=(cropped-images.new_tensor(config["mean"])[None,:,None,None])/images.new_tensor(config["std"])[None,:,None,None]
            probabilities=(self.mobile(images).softmax(1)+self.resnet(normalized).softmax(1))/2
            return probabilities.clamp_min(1e-8).log()
    return Ensemble().eval(),classes
