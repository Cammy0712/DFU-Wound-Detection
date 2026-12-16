from pathlib import Path
from io import BytesIO
from PIL import Image
import math

WEIGHT = Path(__file__).parent/'weights'/'E3_seed42.pt'

def decode(data, name):
    if not data:
        raise ValueError('請先選擇非空白的影像檔。')
    if len(data)>5*1024**2:
        raise ValueError('檔案超過 5 MB。')
    fmt = {'.jpg':'JPEG','.jpeg':'JPEG','.png':'PNG'}.get(Path(name).suffix.lower())
    if not fmt:
        raise ValueError('請使用 JPG、JPEG 或 PNG。')
    try:
        with Image.open(BytesIO(data)) as im:
            if im.format!=fmt or im.width*im.height>12000000 or getattr(im,"n_frames",1)!=1:
                raise ValueError
            im.verify()
        with Image.open(BytesIO(data)) as im:
            rgb=im.convert('RGB')
            rgb.info.clear()
            return rgb
    except Exception:
        raise ValueError('無法讀取。請確認副檔名符合內容、單張影像完整且不超過 1,200 萬畫素。') from None

def classify(p):
    if not 0<=p<=1 or not math.isfinite(p):
        raise ValueError('模型輸出無效')
    return 'Abnormal' if p>=.5 else 'Normal'

def network(tag="E3"):
    from torchvision.models import resnet18,efficientnet_b0
    if tag=="E4": return efficientnet_b0(weights=None,num_classes=2)
    return resnet18(weights=None,num_classes=2)

def load(path=WEIGHT,tag="E3"):
    import torch
    ck=torch.load(path,map_location='cpu',weights_only=True)
    for k,v in dict(tag=tag,seed=42,arch={'E3':'resnet18','E4':'effb0'}[tag],class_order=['Normal','Abnormal']).items():
        if ck.get(k)!=v:
            raise ValueError('模型資訊不符')
    m=network(tag)
    m.load_state_dict(ck['state_dict'],strict=True)
    return m.eval()

def predict(im,m):
    import torch
    from torchvision.transforms.functional import to_tensor,normalize
    base=im.resize((224,224),Image.Resampling.BILINEAR)
    x=normalize(to_tensor(base),[.485,.456,.406],[.229,.224,.225])[None]
    acts=[]
    hook=(m.layer4[-1] if hasattr(m,"layer4") else m.features[-1]).register_forward_hook(lambda mod,inp,out: acts.append(out))
    try:
        logits=m(x)
    finally:
        hook.remove()
    p=logits.softmax(1)[0,1].item()
    label=classify(p)
    a=acts[0]
    g=torch.autograd.grad(logits[0,1],a)[0]
    heat=(a*g.mean((2,3),keepdim=True)).sum(1)[0].relu().detach()
    if not torch.isfinite(heat).all():
        raise ValueError('熱圖無效')
    heat-=heat.min()
    if heat.max()==0:
        return label,p,None
    mask=Image.fromarray((heat/heat.max()*150).byte().numpy()).resize(base.size,Image.Resampling.BILINEAR)
    return label,p,Image.composite(Image.new('RGB',base.size,'#ff4010'),base,mask)
