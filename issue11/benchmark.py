import hashlib,zipfile,csv,sys,time,statistics
from core import *
import torch
torch.set_num_threads(2)
with open(sys.argv[1],encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
wanted={r['md5'] for r in rows}
images={}
with zipfile.ZipFile(sys.argv[2]) as z:
    for n in z.namelist():
        if n.lower().endswith(('.jpeg','.png','.jpg')):
            data=z.read(n)
            key=hashlib.md5(data).hexdigest()
            if key in wanted: images[key]=(data,n)
print('matched',len(images),len(wanted),flush=True)
with open('benchmark.csv','w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','row','truth','score','pred','correct','matches_reference_class','cam','milliseconds'])
    for tag in ['E3','E4']:
        m=load(WEIGHT.with_name(tag+'_seed42.pt'),tag)
        results=[]
        for i,r in enumerate(x for x in rows if x['model']==tag+'_seed42'):
            data,name=images[r['md5']]
            im=decode(data,name)
            t=time.perf_counter()
            label,p,cam=predict(im,m)
            ms=round((time.perf_counter()-t)*1000,3)
            y=int(r['label'])
            results.append([tag,i+1,y,p,label,int(p>=.5)==y,label==classify(float(r['p_abnormal'])),cam is not None,ms])
            w.writerow(results[-1])
        print(tag,len(results),[sum(x[j] for x in results) for j in [5,6,7]],statistics.mean(x[-1] for x in results),flush=True)
