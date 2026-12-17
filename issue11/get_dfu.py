# -*- coding: utf-8 -*-
SAMPLES=[('c016484d4f6d4227bc5b119d4f957a25', 'Abnormal'), ('afa6dab1e69fe649e5f3ee6529bb961a', 'Normal'), ('a4cfa017d0550f5140f957bd0b99d538', 'Abnormal'), ('27dc04ddb4344a69d6418f899c3e1c4e', 'Normal'), ('ab603eb1d448093e66df8d5b80e7ba49', 'Abnormal'), ('537fb8e91f23514a897212a30594ba98', 'Normal'), ('03680bb698bb9c07cae4d5ce5e4edba2', 'Normal'), ('aa5fe15f383751f19016c958c85652c1', 'Abnormal'), ('0250605e455ad27ace574679fb46d10b', 'Normal'), ('c0ac1949f2c2b1457ea8f2216b23a37a', 'Abnormal')]
import csv, hashlib, io, os, sys, tempfile, zipfile, urllib.request, shutil
from pathlib import Path
from PIL import Image

def prepare(src):
    images={}
    with zipfile.ZipFile(src) as z:
        for entry in z.infolist():
            if entry.file_size>5*1024**2 or not entry.filename.lower().endswith(('.jpg','.jpeg','.png')): continue
            b=z.read(entry)
            key=hashlib.md5(b).hexdigest()
            if key in dict(SAMPLES):
                with Image.open(io.BytesIO(b)) as im:
                    ext={'JPEG':'jpg','PNG':'png'}[im.format]
                    im.verify()
                images[key]=(b,ext)
            if len(images)==10: break
    if len(images)!=10: raise ValueError('不符合原始測試清單，請檢查 ZIP 版本。')
    root=Path(__file__).resolve().parent/'DFU_test'
    if root.exists(): root=Path(tempfile.mkdtemp(prefix='DFU_test_',dir=root.parent))
    folder=root/'images'
    folder.mkdir(parents=True)
    with (root/'answers.csv').open('w',encoding='utf-8-sig',newline='') as f, (root/'record.csv').open('w',encoding='utf-8-sig',newline='') as g:
        w=csv.writer(f);v=csv.writer(g)
        w.writerow(['檔名','資料集標籤'])
        v.writerow(['檔名','模型','預測類別','異常分數','秒數','有無熱圖','備註'])
        for i,(key,y) in enumerate(SAMPLES,1):
            data,ext=images[key]
            name=f'T{i:02d}.{ext}'
            (folder/name).write_bytes(data)
            w.writerow([name,y])
            for tag in ['E3','E4']:v.writerow([name,tag]+['']*5)
    print('成功！10 張測試圖位於',folder)
    print('答案與紀錄表在上一層。請保留在本機，勿上傳 GitHub 或雲端。')
    if os.name=='nt':os.startfile(str(folder))

if __name__=='__main__':
    try:
        if len(sys.argv)>1:prepare(sys.argv[1])
        else:
            with tempfile.TemporaryDirectory() as d:
                p=Path(d)/'dfu.zip'
                print('正在從 Kaggle 下載原始資料集，約 129 MB，請稍候…')
                with urllib.request.urlopen('https://www.kaggle.com/api/v1/datasets/download/laithjj/diabetic-foot-ulcer-dfu',timeout=120) as r,p.open('wb') as out:
                    shutil.copyfileobj(r,out)
                prepare(p)
    except Exception as e:
        print('未完成：',e)
        print('請手動下載 ZIP：https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu')
        path=input('把下載的 ZIP 拖到這裡，再按 Enter（留空退出）：').strip().strip('"').strip("'")
        if path:prepare(path)
