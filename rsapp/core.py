from pathlib import Path
import numpy as np
import rasterio
import torch
from PIL import Image
from torchvision.models import mobilenet_v3_small
from torchvision.transforms import Compose, Resize, ToTensor, Normalize

TRANSFORM = Compose([Resize((224, 224)), ToTensor(),
                     Normalize([.485, .456, .406], [.229, .224, .225])])

def read_image(path, bands=(1,2,3), stretch=False):
    with rasterio.open(path) as src:
        if src.count < 3:
            raise ValueError("需要至少三个波段，且前三波段必须按 RGB 排列")
        if max(bands)>src.count or min(bands)<1:
            raise ValueError("波段编号超出范围")
        rgb = src.read(list(bands))
        valid = np.all(src.read_masks(list(bands)) > 0, axis=0) & np.all(np.isfinite(rgb),axis=0)
        profile = src.profile.copy()
    if stretch or rgb.dtype != np.uint8:
        result=np.zeros(rgb.shape,np.uint8)
        for index,band in enumerate(rgb):
            values=band[valid]
            if not values.size:
                raise ValueError("影像没有有效像素")
            low,high=np.percentile(values,[2,98])
            result[index]=np.clip((band.astype(float)-low)/max(high-low,1e-8)*255,0,255).astype(np.uint8)
        rgb=result
    return np.moveaxis(rgb, 0, -1), valid, profile

def load_classifier(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    model = mobilenet_v3_small(num_classes=len(classes))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), classes

def classify(rgb, valid, model, progress=lambda n: None, tile_size=64, *, roi_mask=None, batch_size=64):
    if tile_size not in (4,8,16,32,64):
        raise ValueError("分类图块大小应为4、8、16、32或64")
    height, width = valid.shape
    if roi_mask is not None and roi_mask.shape != valid.shape:
        raise ValueError("分类分析范围掩膜必须与影像同网格")
    if batch_size < 1:
        raise ValueError("推理批次大小必须大于0")
    labels = np.zeros((height, width), np.uint8)
    rows = []
    tiles, locations = [], []
    def flush():
        if not tiles:
            return
        with torch.inference_mode():
            probabilities = model(torch.stack(tiles)).softmax(1)
        scores, indices = probabilities.topk(2, dim=1)
        for (x, y), score, index in zip(locations, scores.tolist(), indices.tolist()):
            labels[y:y+tile_size, x:x+tile_size] = index[0] + 1
            rows.append(dict(x=x, y=y, label=index[0]+1, score=score[0],
                             second_label=index[1]+1, second_score=score[1],width=tile_size,height=tile_size,
                             predicted_label=index[0]+1,corrected=False))
        tiles.clear()
        locations.clear()
    for y in range(0, height-tile_size+1, tile_size):
        for x in range(0, width-tile_size+1, tile_size):
            selected = roi_mask is None or roi_mask[y:y+tile_size, x:x+tile_size].any()
            if selected and valid[y:y+tile_size, x:x+tile_size].all():
                # Keep the trained 64-pixel context even when output cells are smaller.
                top=y-(64-tile_size)//2
                left=x-(64-tile_size)//2
                context=rgb[max(top,0):min(top+64,height),max(left,0):min(left+64,width)]
                context=np.pad(context,((max(-top,0),max(top+64-height,0)),(max(-left,0),max(left+64-width,0)),(0,0)),mode="edge")
                context_valid=valid[max(top,0):min(top+64,height),max(left,0):min(left+64,width)]
                if context_valid.all():
                    tiles.append(getattr(model,"rs_transform",TRANSFORM)(Image.fromarray(context)))
                    locations.append((x, y))
            if len(tiles) == batch_size:
                flush()
        progress(int(100*(y+tile_size)/height))
    flush()
    if not rows:
        raise ValueError(f"没有完整有效的{tile_size}×{tile_size}图块")
    progress(100)
    return labels, rows

def segment(rgb, valid, model_path, threshold=.5, tile_size=256, progress=lambda n:None):
    """TorchScript contract: RGB/ImageNet input, one logit channel, matching spatial size."""
    # Python handles Unicode Windows paths before passing the stream to PyTorch.
    with Path(model_path).open("rb") as stream:
        model = torch.jit.load(stream, map_location="cpu").eval()
    if tile_size<16:
        raise ValueError("分割窗口至少16像元")
    height,width=valid.shape
    # Give original outer pixels context too; each internal seam is covered by
    # another tile's centre. Blend probabilities before applying the threshold.
    halo=tile_size//4
    padded_rgb=np.pad(rgb,((halo,halo),(halo,halo),(0,0)),mode="edge")
    ph,pw=padded_rgb.shape[:2]
    def starts(length):
        last=max(length-tile_size,0)
        values=list(range(0,last+1,tile_size//2))
        if values[-1]!=last:values.append(last)
        return values
    positions=[(y,x) for y in starts(ph) for x in starts(pw)]
    total=np.zeros((ph,pw),np.float32)
    denominator=np.zeros((ph,pw),np.float32)
    ramp=np.maximum(np.hanning(tile_size),1e-3).astype(np.float32)
    weight=ramp[:,None]*ramp[None,:]
    with torch.inference_mode():
        for index,(y,x) in enumerate(positions):
            patch=padded_rgb[y:y+tile_size,x:x+tile_size]
            th,tw=patch.shape[:2]
            patch=np.pad(patch,((0,tile_size-th),(0,tile_size-tw),(0,0)),mode="edge")
            tensor=torch.from_numpy(patch.copy()).permute(2,0,1).float()/255
            tensor=(tensor-torch.tensor([.485,.456,.406])[:,None,None])/torch.tensor([.229,.224,.225])[:,None,None]
            logits=model(tensor[None])
            if not isinstance(logits,torch.Tensor) or tuple(logits.shape)!=(1,1,tile_size,tile_size):
                raise ValueError(f"分割模型输出必须是[1,1,{tile_size},{tile_size}] logits")
            probability=logits.sigmoid()[0,0,:th,:tw].numpy()
            total[y:y+th,x:x+tw]+=probability*weight[:th,:tw]
            denominator[y:y+th,x:x+tw]+=weight[:th,:tw]
            progress(int(100*(index+1)/len(positions)))
    probability=total[halo:halo+height,halo:halo+width]/np.maximum(denominator[halo:halo+height,halo:halo+width],1e-12)
    return (probability>=threshold)&valid


def propose_connections(mask, max_gap=20):
    from skimage.morphology import skeletonize
    from skimage.draw import line
    skeleton = skeletonize(mask)
    padded = np.pad(skeleton.astype(np.uint8), 1)
    neighbors = sum(padded[dy:dy+mask.shape[0],dx:dx+mask.shape[1]]
                    for dy in range(3) for dx in range(3) if (dy,dx)!=(1,1))
    endpoints = np.argwhere(skeleton & (neighbors==1))
    if len(endpoints)<2:
        return np.zeros_like(mask,dtype=bool)
    from scipy.spatial import cKDTree
    tree=cKDTree(endpoints)
    from skimage.measure import label
    components=label(skeleton,connectivity=2)
    def outward(point):
        current=point.copy()
        previous=None
        for _ in range(5):
            options=[]
            for dy in (-1,0,1):
                for dx in (-1,0,1):
                    neighbor=current+np.array([dy,dx])
                    y,x=neighbor
                    if (dy or dx) and 0<=y<mask.shape[0] and 0<=x<mask.shape[1] and skeleton[y,x]:
                        if previous is None or not np.array_equal(neighbor,previous):
                            options.append(neighbor)
            if len(options)!=1:
                break
            previous,current=current,options[0]
        vector=point-current
        return vector/max(np.linalg.norm(vector),1e-8)
    directions=[outward(point) for point in endpoints]
    pairs=[]
    for i,a in enumerate(endpoints):
        for j in tree.query_ball_point(a,max_gap):
            if j<=i:
                continue
            b=endpoints[j]
            distance=np.linalg.norm(a-b)
            if not 2<distance<=max_gap or components[tuple(a)]==components[tuple(b)]:
                continue
            direction=(b-a)/distance
            if np.dot(directions[i],direction)<.65 or np.dot(directions[j],-direction)<.65:
                continue
            pairs.append((distance,i,j))
    candidates=np.zeros_like(mask)
    used=set()
    for distance,i,j in sorted(pairs):
        if i in used or j in used:
            continue
        yy,xx=line(*endpoints[i],*endpoints[j])
        candidates[yy,xx]=True
        used.update((i,j))
    return candidates & ~mask


def propose_connections_in_region(mask,valid,roi=None,max_gap=20):
    """Use a context halo so selection edges do not create nearby false endpoints."""
    if roi is None:
        return propose_connections(mask & valid,max_gap) & valid
    x,y,w,h=roi
    margin=max_gap+6
    left,top=max(0,x-margin),max(0,y-margin)
    right,bottom=min(mask.shape[1],x+w+margin),min(mask.shape[0],y+h+margin)
    local=propose_connections((mask & valid)[top:bottom,left:right],max_gap)
    result=np.zeros(mask.shape,bool)
    result[y:y+h,x:x+w]=local[y-top:y-top+h,x-left:x-left+w]
    return result & valid


def write_raster(path, array, profile, nodata=0):
    info = {key:profile[key] for key in ("driver","width","height","crs","transform") if key in profile}
    info.update(driver="GTiff", count=1, dtype="uint8", nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **info) as dst:
        dst.write(array.astype(np.uint8), 1)
