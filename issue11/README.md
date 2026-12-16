# Issue #11　DFU Lab 足部影像分類
張鉯喬｜教學研究用，不作為臨床診斷依據。此目錄內 app.py 為第四版介面。限使用獲授權、去識別的局部影像與匿名檔名。請勿公開病人影像、個別原始回饋及模型權重。

## Windows 啟動
從專案根目錄進入 issue11，在此建立 weights 資料夾，向組長取得 E3_seed42.pt 和 E4_seed42.pt，放入 weights/。sha256.txt 可核對雜湊。安裝 Python 3.12 後，雙擊 start.bat，或在本目錄開啟 PowerShell 執行下列指令。
~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
~~~
瀏覽 http://127.0.0.1:8501 。先選 A（E3，ResNet-18），上傳一張 JPG/JPEG/PNG（5 MB 內）按開始分析。切換 B（E4，EfficientNet-B0）再分析同圖。兩者均採 seed 42、異常分數 ≥ 0.5 判異常。熱圖對應異常類，無明顯差異時顯示提示。按 × 移除，Ctrl+C 停止。

## 重現與驗收
工作目錄為 issue11。以 .venv 的 python 執行下列程式。本機產物請勿上傳。
- check.py 以合成資料測試 15 項功能，寫入 tests.csv。封存結果在 results/tests.csv。
- get_dfu.py 由 Kaggle laithjj/diabetic-foot-ulcer-dfu 取回資料，依雜湊選取兩類各五張。請先確認使用權限。亦可傳入本機資料集 ZIP 路徑。測試腳本使用第一次建立的 DFU_test/。
- auto_test.py 重跑兩模型共 20 次推論，產生 Excel。網站實測分頁是先前手動操作的截圖轉錄，不會重新計時。
- test_failure.py 對本版介面注入推論例外，再解除模擬並重試。results/failure_test_*.csv 為先前 Windows 版的測試紀錄。
- 完整重測可執行下列指令。原始 CSV 取自 [組內 PR #13](https://github.com/Cammy0712/DFU-Wound-Detection/blob/4af0a1d3aa4c9e3dd09fa85bcb670c7a7a4ef787/results/error_analysis/test_cases_all.csv)，ZIP 為 [Kaggle 原始資料](https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu)。結果輸出 benchmark.csv。封存的 results/benchmark.csv 來自 Linux CPU，按 MD5 比對 106 種影像內容，共 161 筆。兩模型各 161 筆，E3 判對 156 筆，E4 判對 158 筆。
~~~powershell
.\.venv\Scripts\python.exe benchmark.py test_cases_all.csv "D:\data\dfu.zip"
~~~

## 文件
docs/ 收錄 Word 第 2、5 章整合稿、Demo 腳本與問答、簡報、系統圖、規劃流程及遮蔽影像的截圖。DFU_trial.xlsx 包含 Windows 批次結果、錯誤處理與匿名試用紀錄。5 位皆完成測量，未記錄個別時間或是否需要協助。第二項介面改善待原使用者確認。文獻、老師範本及個人查核紀錄待確認。請組長驗收後再關閉 #11。

### 期末送審版

章節請以以下兩份 Word 為準，DFU_report_trial.docx 保留作為先前整合稿。全組合稿時請合併附錄 B，完成文獻複核與簽署。

- [第二章　文獻探討](docs/DFU_Chapter2.docx)
- [第五章　系統實作與臨床情境（含附錄 C）](docs/DFU_Chapter5.docx)
- [Demo 腳本](docs/DFU_Demo.md) · [字幕展示影片](docs/DFU_Demo.mp4)（2 分 35 秒，請下載播放）
- [試用及測試工作簿](docs/DFU_trial.xlsx) · [個人貢獻與查核紀錄](docs/contribution.md)

公開版使用實際操作截圖，原圖、預覽與熱圖均以色塊遮蔽。影片與第五章截圖來自另一次執行，耗時會隨執行環境變動。測試統計以封存紀錄為準。
