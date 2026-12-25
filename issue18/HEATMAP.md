# Issue 18　DFU Lab 熱圖整合與驗收

## 安裝與操作

先停止 Streamlit（Ctrl+C）。備份原本的 app.py、start.bat、requirements.txt 和 test_failure.py。解壓縮後，將包內 issue11 資料夾的內容複製至原有 issue11 目錄，確認 heatmap_support 與 app.py 在同一層。保留原有 core.py、weights、.streamlit 和 .venv。雙擊 start.bat，第一次須連網安裝 matplotlib。若手動啟動，先在原環境執行：

~~~powershell
.\.venv\Scripts\python.exe -m pip install matplotlib==3.10.8
.\.venv\Scripts\python.exe -m streamlit run app.py
~~~

用模型 A 上傳已授權、去識別的 T01.jpg，按「開始分析」。有可顯示的熱區時，左側會出現配色及透明度控制。試著從 Viridis 換到 Inferno，再將透明度從 25% 拉到 100%。此時只看得到底圖。拉回 0% 時高活化區最明顯，低活化區仍保留原圖。熱圖沒有明顯區域時只顯示提示。切換模型或換圖後要重新分析。

## 報告與展示

本系統提供 Viridis、Inferno、Plasma、Turbo 與 Jet 五種色彩映射。使用者可在推論後調整透明度，並搭配相同配色的色階圖例觀察相對活化程度。圖例的 0 至 1 表示正規化後的活化值，與異常分類分數不同。熱圖僅供教學研究，無法界定傷口邊界。

示範講稿：「我先用同一張影像分析一次。現在切換配色，再拉高透明度，就能看清楚原圖。注意上方的分類和分數都沒變，因為這兩個選項只改變熱圖的顯示方式。」

## 來源與驗證

基於 main 3f00ea6。heatmap_support/gradcam.py 和 heatmap_reference.json 直接取自品婕的 final/issue-10-heatmap-viz 分支 f8eccee860d6e0c69ac27511300b28230b9c7900 的 src 與 results/heatmap_viz。採 Abnormal 參考值正規化，使用 adaptive 疊圖，透明度 25% 對應最大 alpha 0.75。後續若更新參考值與模型，請同步核對版本。app.py 僅在目前工作階段暫存數值與熱圖，不主動寫入上傳影像。

2026-12-24 在 Linux CPU 上用原 E3、E4 seed 42 權重及 T01 至 T10 比較原 core.predict 與新版。各 10 筆分類相同，最大分數差 0。這是版本一致性測試，不能解讀為準確率 100%。Streamlit AppTest 驗證設定變更不重跑推論、換模型及移除影像後清除結果、模擬失敗及重試。未在 Windows 上實測新版。原 benchmark.py 和 auto_test.py 仍使用原 core.predict，舊耗時不能代替新版介面測量。

在已備妥原 weights 和 DFU_test/images 的 issue11 目錄可重跑：

~~~powershell
.\.venv\Scripts\python.exe test_heatmap.py
.\.venv\Scripts\python.exe test_failure.py
~~~

## Issue 18 介面驗收

2026-12-24 以 Chromium 158、Streamlit 1.68.0、Python 3.12、PyTorch 2.15.0 CPU 執行。對照組為 main 3f00ea6 的 issue11。先用 A 再用 B，逐張上傳 T01 及 T02，按「開始分析」。核對兩版的分類、分數、耗時和熱圖狀態。比較表位於 docs/issue18/comparison.csv。before 與 after 各四張 PNG，僅公開遮蔽後介面。耗時包含模型載入，會隨環境與啟動順序改變。

影像以前處理後的 224 × 224 RGB 輸入，採雙線性縮放與 ImageNet mean/std。分類分數為 softmax 第 1 索引，閾值固定 0.5。圖層採 E3 layer4[-1] 或 E4 features[-1]。獨立熱圖與疊圖共用相同正規化值，目標均為 Abnormal。依模型讀取驗證集參考值，將 ReLU 活化除以參考值後限制在 0 至 1。全零、常數或最大值不超過 0.1 時顯示提示。有效熱圖採自適應混色，gamma 0.6。色階不代表罹病機率，也不能推定病灶邊界。

整合層以 heatmap_support.predict 呼叫品婕的 explain 取得分數、分類與熱圖。切換配色及透明度時僅呼叫 overlay 與 colorize。圖例顯示未混合原圖的色階。前端用 1 減透明度比例換算最大不透明度。確認權重 SHA-256 與原 sha256.txt 一致，未變更 core.py、分類閾值或原實驗紀錄。

此為介面端獨立測試。#15、#16 的組員確認及組長驗收另行追蹤。若 #19 合併後共用函式或參考值更新，應核對版本並重測。
