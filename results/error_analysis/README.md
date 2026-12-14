# 期末錯誤分析與 Grad-CAM 結果（Issue #10）

負責：陳品婕（B11356051）

本資料夾是 `notebooks/DFU_ErrorAnalysis_GradCAM.ipynb` 於 2026-12-14 在 Google Colab（Tesla T4、PyTorch 2.14.1、scikit-learn 1.6.1）實際執行的輸出。期中 Notebook（`notebooks/DFU_Experiment.ipynb`）未修改。

## 資料來源

- Kaggle「diabetic foot ulcer (DFU)」（laithjj）：https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu
- 授權標示為 Unknown，依期中報告「不重新散布影像」，**本 repo 不含任何資料集影像**。
- 使用 `DFU/Patches` 的 1,055 張影像（Normal 543、Abnormal 512），切分與期中相同：Train 739／Val 155／Test 161（見 `split_assignment.csv`）。

## 如何重現

1. 在 Colab 開啟 `notebooks/DFU_ErrorAnalysis_GradCAM.ipynb`；
2. 「執行階段 → 變更執行階段類型」選 **T4 GPU**；
3. 「執行階段 → 全部執行」（約 5–10 分鐘）。資料集由 kagglehub 自動下載；第一格會安裝 scikit-learn 1.6.1，以重現期中切分；
4. 確認 Step 5「重現核對」全部 ✔，Step 7 顯示「與期中一致 True」；
5. 最後一格會下載 `error_analysis_日期.zip`，內容應與本資料夾相同（另含權重與案例影像；案例影像請勿上傳）。

本次執行的重現核對：切分、E3 與 E4（seed 42）測試結果皆與期中一致（`reproduction_check.csv`）。

## 檔案說明

| 檔案 | 內容 |
|---|---|
| `metrics_with_ci.csv` | E3、E4 在閾值 0.5 與高敏感度閾值下的混淆矩陣、PPV、Sensitivity、Specificity、NPV、F1、AUC（含 Wilson 95% 信賴區間） |
| `confusion_matrices_final.png` | 上表的混淆矩陣圖 |
| `test_cases_all.csv` | 161 張測試影像的檔名、標籤、P(Abnormal)、兩種閾值下的判定、近似重複群組、MD5、影像特徵 |
| `error_cases_fp_fn.csv` | 任一閾值下的 FP／FN 案例 |
| `missing_case_types.csv` | 閾值 0.5 下不存在的案例類型（兩模型皆無 FN） |
| `gradcam_cases.csv` | Grad-CAM 案例的分數與熱圖分布統計（中央／外框熱度比例、高熱區面積） |
| `gradcam_summary_by_type.csv` | 依案例類型彙整的熱圖統計 |
| `features_by_outcome_E3_seed42.png` | E3 各類案例的影像特徵分布（統計圖，不含影像） |
| `model_card.json` | 模型介面：類別順序、前處理、閾值、測試指標 |
| `reproduction_check.csv` | 與期中 seed 42 結果的比對 |
| `split_assignment.csv` | 每張影像屬於 train／val／test |

Grad-CAM 程式：`src/gradcam.py`（與 Notebook 內嵌的版本相同）。

## 不在 GitHub 上的檔案

依組長指示：

- **模型權重**（`weights/E3_seed42.pt`、`weights/E4_seed42.pt`）：放在組內雲端的「模型權重」資料夾（連結請洽組長）。
- **Grad-CAM 分析結果**（本資料夾的 CSV、混淆矩陣、model_card）：另外備份於組內雲端的「Grad-CAM 分析」資料夾。
- **含資料集影像的檔案**（`cases/` 的 84 張案例圖、`gradcam_overview_E3_seed42.png`、`gradcam_overview_E4_seed42.png`）：資料集授權不明，**只保留在負責人本機，不上傳 GitHub 或雲端**。執行 Notebook 即可重新產生。

## 注意

- Grad-CAM 熱區只代表模型判斷時依賴的區域，**不代表已驗證的病灶位置**；資料集沒有病灶標註。
- 結果僅供學術研究，不作為臨床診斷依據。
- 本研究指標不可與使用其他資料集或任務的研究直接比較或排名。
