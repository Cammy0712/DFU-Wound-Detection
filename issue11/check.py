import csv, io, time, sys, tempfile
from core import *
import torch
torch.set_num_threads(2)
torch.manual_seed(42)
rows=[]
def check(name,fn,exc=None):
    t=time.perf_counter()
    try:
        ok=bool(fn()) and exc is None
    except Exception as err:
        if exc is None: print(repr(err))
        ok=exc is not None and isinstance(err,exc)
    rows.append([name,'PASS' if ok else 'FAIL',round(1000*(time.perf_counter()-t),3)])
import numpy as np
im=Image.fromarray(np.random.default_rng(42).integers(0,256,(240,300,3),dtype=np.uint8))
for ext in ['jpg','JPEG','png']:
    buf=io.BytesIO()
    im.save(buf,'PNG' if ext=='png' else 'JPEG')
    data=buf.getvalue()
    check(ext,lambda:decode(data,'test.'+ext).mode=='RGB')
for name,b,f in [('空輸入',b'','a.jpg'),('偽裝格式',data,'a.jpg'),('損壞',b'xx','a.png'),('不支援',data,'a.gif'),('超限',bytes(5242881),'a.png')]:
    check(name,lambda:decode(b,f),ValueError)
check('重複解碼',lambda:all(decode(data,'a.png').size==im.size for _ in range(10)))
check('分類邊界',lambda:[classify(x) for x in [.4999,.5]]==['Normal','Abnormal'])
check('無效分數',lambda:classify(float('nan')),ValueError)
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'sample.pt'
    check('權重不存在',lambda:load(path),FileNotFoundError)
    torch.save({'tag':'E4'},path)
    check('錯誤模型',lambda:load(path),ValueError)
    fixture=network()
    with torch.no_grad(): fixture.fc.weight[1].abs_()
    torch.save(dict(state_dict=fixture.state_dict(),tag='E3',seed=42,arch='resnet18',class_order=['Normal','Abnormal']),path)
    check('隨機權重載入與熱圖尺寸',lambda:predict(im,load(path))[2].size==(224,224))
check('推論失敗',lambda:predict(im,network().eval().double()),RuntimeError)
with open('tests.csv','w',encoding='utf-8-sig',newline='') as f:
    csv.writer(f).writerows([['測試','狀態','毫秒']]+rows)
print(rows)
sys.exit(any(r[1]!='PASS' for r in rows))
