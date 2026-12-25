"""Offline Streamlit AppTest. Run with the same Python environment as app.py."""
from pathlib import Path
from datetime import datetime
from io import BytesIO
from time import perf_counter
from unittest.mock import patch
import csv
import torch
from streamlit.testing.v1 import AppTest
import heatmap_support

def main():
    root=Path(__file__).resolve().parent
    torch.set_num_threads(2)
    source=root/'DFU_test'/'images'/'T01.jpg'
    sample=BytesIO(source.read_bytes())
    sample.name=source.name
    rows=[]
    app=AppTest.from_file(str(root/'app.py'),default_timeout=120)
    def fail(image,model,tag):
        raise RuntimeError('Simulated inference failure')
    with patch('streamlit.file_uploader',return_value=sample):
        app.run()
        if app.exception or app.error:
            raise RuntimeError('無法預覽 T01.jpg，請檢查 app.py 與測試圖。')
        start=perf_counter()
        with patch.object(heatmap_support,'predict',side_effect=fail) as injected:
            app.button[0].click().run()
        message='分析失敗。請確認權重版本及環境，未產生結果。'
        ok=(injected.call_count==1 and not app.exception and not app.subheader
            and any(x.value==message for x in app.error))
        rows.append(['E3 模擬推論失敗','PASS' if ok else 'FAIL',round(perf_counter()-start,3),message if ok else '請檢查模型載入及介面訊息'])
        start=perf_counter()
        app.button[0].click().run()
        label=app.subheader[0].value if app.subheader else ''
        ok=not app.exception and not app.error and label.split()==['模型','A','Abnormal']
        rows.append(['E3 解除模擬並重試','PASS' if ok else 'FAIL',round(perf_counter()-start,3),label])
    dest=source.parents[1]/datetime.now().strftime('failure_test_%Y%m%d_%H%M%S_%f.csv')
    with dest.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['Streamlit AppTest（T01.jpg）','結果','按鈕重跑秒數（含載入）','介面訊息'])
        w.writerows(rows)
    for row in rows: print(*row)
    print('紀錄檔',dest)
    if not all(row[1]=='PASS' for row in rows): raise SystemExit(1)

if __name__=='__main__':
    main()
