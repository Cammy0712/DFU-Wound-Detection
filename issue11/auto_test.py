"""Run beside app.py using the issue11 environment. Requires openpyxl."""
import csv,hashlib,platform,os,time
from pathlib import Path
from datetime import datetime
import torch
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from core import WEIGHT,decode,load,predict
SAMPLES=[('c016484d4f6d4227bc5b119d4f957a25', 'Abnormal'), ('afa6dab1e69fe649e5f3ee6529bb961a', 'Normal'), ('a4cfa017d0550f5140f957bd0b99d538', 'Abnormal'), ('27dc04ddb4344a69d6418f899c3e1c4e', 'Normal'), ('ab603eb1d448093e66df8d5b80e7ba49', 'Abnormal'), ('537fb8e91f23514a897212a30594ba98', 'Normal'), ('03680bb698bb9c07cae4d5ce5e4edba2', 'Normal'), ('aa5fe15f383751f19016c958c85652c1', 'Abnormal'), ('0250605e455ad27ace574679fb46d10b', 'Normal'), ('c0ac1949f2c2b1457ea8f2216b23a37a', 'Abnormal')]
base=Path(__file__).resolve().parent
folder=base/'DFU_test'
with (folder/'answers.csv').open(encoding='utf-8-sig',newline='') as f:
    labels=dict(list(csv.reader(f))[1:])
inputs=[]
for i,(digest,y) in enumerate(SAMPLES,1):
    name=f'T{i:02d}.jpg'
    data=(folder/'images'/name).read_bytes()
    if labels.get(name)!=y or hashlib.md5(data).hexdigest()!=digest:
        raise ValueError(name+' 與測試清單不符，請確認圖片和答案表。')
    inputs.append((name,data,y))
torch.set_num_threads(2)
book=Workbook()
book.remove(book.active)
def sheet(name,title,cols,widths):
    s=book.create_sheet(name)
    s.append([title]);s.merge_cells(start_row=1,end_row=1,start_column=1,end_column=len(cols))
    s.append(cols);s.freeze_panes='B3';s.sheet_view.showGridLines=False
    for i,w in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=w
    return s
summary=sheet('摘要','DFU  |  10 張影像的批次測試（同一組圖各跑兩個模型）',
    ['模型','筆數','正確','準確率','誤報','漏報','平均秒數','載入秒數'],[16,12,12,14,12,12,16,16])
detail=sheet('逐張結果','異常分數 ≥ 0.5 判為 Abnormal。熱圖無差異時仍可完成分類。',
    ['模型','檔名','資料標籤','預測','異常分數','正確','秒數','熱圖'],[12,16,18,18,16,12,14,18])
web=sheet('網站實測','使用者提供的 Windows 網站截圖  |  2026-12-16  |  時間含載入',
    ['順序','檔名','模型','預測','異常分數','秒數','熱圖','操作'],[10,16,12,18,15,14,16,18])
web.append([1,'T01.jpg','E3','Abnormal',1,17.220,'已顯示','第一次'])
web.append([2,'T02.jpg','E3','Normal',0.000130,1.319,'無差異','換圖'])
web.append([3,'T01.jpg','E3','Abnormal',1,1.429,'已顯示','重測'])
for tag in ['E3','E4']:
    print('載入',tag,flush=True)
    t=time.perf_counter()
    m=load(WEIGHT.with_name(tag+'_seed42.pt'),tag)
    elapsed=time.perf_counter()-t
    start=detail.max_row+1
    for name,data,y in inputs:
        t=time.perf_counter()
        label,p,cam=predict(decode(data,name),m)
        seconds=time.perf_counter()-t
        detail.append([tag,name,y,label,p,'是' if label==y else '否',seconds,'已顯示' if cam is not None else '無差異'])
        print(tag,name,label,f'{p:.6f}',f'{seconds:.3f}s',flush=True)
    end=detail.max_row
    def ref(col):return f"'逐張結果'!{col}{start}:{col}{end}"
    n=summary.max_row+1
    summary.append([tag,f'=COUNT({ref("E")})',f'=COUNTIF({ref("F")},"是")',f'=C{n}/B{n}',
        f'=COUNTIFS({ref("C")},"Normal",{ref("D")},"Abnormal")',
        f'=COUNTIFS({ref("C")},"Abnormal",{ref("D")},"Normal")',f'=AVERAGE({ref("G")})',elapsed])
    summary[f'D{n}'].number_format='0.00%'
for note in [f'批次執行環境：{platform.system()}  |  Python {platform.python_version()}  |  torch {torch.__version__}  |  CPU 2 執行緒',
 '批次平均時間含解碼、前處理、推論與熱圖。每個模型只載入一次，載入時間另列。',
 '網站實測分頁來自三張使用者截圖，含重測。請勿合併計算批次準確率或平均耗時。',
 '這 10 張選自原始測試集，僅用於檢查功能，不能取代完整測試集的評估。',
 '本次批次時間為 '+datetime.now().astimezone().isoformat(timespec='seconds')]:
    summary.append([note]);r=summary.max_row;summary.merge_cells(start_row=r,end_row=r,start_column=1,end_column=8)
detail.auto_filter.ref='A2:H22'
for s in book:
    for i,row in enumerate(s.rows,1):
        s.row_dimensions[i].height=28 if i==1 else 23
        for c in row:
            c.fill=PatternFill('solid',fgColor='14384C' if i==1 else '087B73' if i==2 else 'EDF6F6' if i%2 else 'FFFFFF')
            c.font=Font(name='Microsoft JhengHei',size=11,bold=i<3,color='FFFFFF' if i<3 else '173946')
            c.alignment=Alignment(vertical='center',indent=1)
    s.sheet_properties.pageSetUpPr.fitToPage=True
    s.page_setup.orientation='landscape';s.page_setup.fitToWidth=1;s.page_setup.fitToHeight=1
for s,cols in [(detail,'G'),(web,'F'),(summary,'GH')]:
    for col in cols:
        for c in s[col][2:4 if s==summary else s.max_row]:c.number_format='0.000'
for s in (web,detail):
    for c in s['E'][2:]:c.number_format='0.000000'
dest=folder/('DFU_results_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.xlsx')
book.save(dest)
assert load_workbook(dest)['逐張結果'].max_row==22
print('完成！',dest)
if os.name=='nt':os.startfile(str(folder))
