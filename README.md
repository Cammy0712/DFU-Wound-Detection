# DFU-Wound-Detection

## 專題介紹
本專題以糖尿病足潰瘍（Diabetic Foot Ulcer, DFU）影像為研究對象，使用機器學習與深度學習技術進行 Normal / Abnormal 二元分類，並比較不同模型架構、遷移學習及資料增強策略的影響。

> 本研究目前進行影像分類，不包含潰瘍位置偵測或影像分割。

## 研究目標
- 建立糖尿病足潰瘍影像二元分類流程。
- 比較傳統機器學習與深度學習模型的分類效能。
- 分析預訓練及資料增強對模型表現的影響。
- 透過資料品質檢查、群組分割及錯誤案例分析評估研究限制。

## 資料集
- 來源：[Kaggle Diabetic Foot Ulcer Dataset](https://www.kaggle.com/datasets/laithjj/diabetic-foot-ulcer-dfu)
- 類別：Normal / Abnormal
- 目前納入分析影像：1,055 張（Normal 543、Abnormal 512）

## 實驗設計
| 實驗 | 模型 | 設定 |
| --- | --- | --- |
| E0 | Random Forest | 色彩統計特徵 |
| E1 | ResNet-18 | 預訓練＋資料增強 |
| E2 | ResNet-18 | 隨機初始化＋資料增強 |
| E3 | ResNet-18 | 預訓練、無資料增強 |
| E4 | EfficientNet-B0 | 預訓練＋資料增強 |

## 期末補充實驗：五折群組交叉驗證

使用 1,055 張影像、677 個近似重複影像群組，以 StratifiedGroupKFold 建立五折外層測試切分，並於每折訓練資料中另切驗證集。E1 與 E4 使用相同切分，每折重新訓練（15 epochs、batch size 32），依驗證集 Macro-F1 選擇最佳 epoch，以固定閾值 0.5 評估。各折訓練、驗證、測試群組無重疊。

| 模型 | Accuracy | Sensitivity | Specificity | F1 | AUC |
| --- | --- | --- | --- | --- | --- |
| E1 ResNet-18 | 0.9867 ± 0.0043 | 0.9883 ± 0.0126 | 0.9847 ± 0.0168 | 0.9864 ± 0.0038 | 0.9996 ± 0.0003 |
| E4 EfficientNet-B0 | 0.9914 ± 0.0062 | 0.9903 ± 0.0118 | 0.9920 ± 0.0133 | 0.9913 ± 0.0063 | 0.9998 ± 0.0003 |

數值為五折平均 ± 樣本標準差；F1 以 Abnormal 為正類。E4 平均準確率較 E1 高約 0.47 個百分點，尚不能宣稱統計顯著優勢。此為近似重複影像群組層級驗證，非病人層級或外部驗證。

固定切分重跑結果為 738/156/161，與期中 739/155/161 不同，不能視為完全重現；保留原期中與組員實驗成果，另列五折結果。資料集授權未確認，不重新散布原始影像或含原始影像的案例圖。

## 期末補充實驗：AZH 外部皮膚區塊測試

資料來源：[AZH wound_classification](https://github.com/uwm-bigdata/wound_classification)，參考 Rostami 等人 (2021), DOI: [10.1016/j.compbiomed.2021.104536](https://doi.org/10.1016/j.compbiomed.2021.104536)。使用實際下載的 ROI.zip 中 D（糖尿病傷口）154 張、N（正常皮膚）100 張，排除其他傷口及背景類別。另一份 wound_localization 資料僅有通用 wound 標籤，未納入。以原始 1,055 張內部影像進行抗旋轉／翻轉 dHash 跨資料集篩查（最小漢明距離 ≤ 4），47 張正常皮膚影像被標記疑似重疊而排除，保留 207 張（D 154、N 53）。疑似相似並不等於確認重複，因此同時報告全候選與篩查後結果。

沿用本次固定切分重跑由驗證集選定的 E4 EfficientNet-B0（seed 42）權重、RGB 224×224、ImageNet 正規化與固定閾值 0.5，不以外部資料調整或重新訓練模型；非五折模型集成，亦非思宇的 E3 seed 43 權重。

| 外部測試範圍 | n | Accuracy | Sensitivity | Specificity | F1 | AUC | TN/FP/FN/TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 全部候選 | 254 | 0.9921 | 0.9870 | 1.0000 | 0.9935 | 0.9999 | 100/0/2/152 |
| 排除疑似重疊 | 207 | 0.9903 | 0.9870 | 1.0000 | 0.9935 | 0.9998 | 53/0/2/152 |

限制：此為探索性跨資料集皮膚區塊二元分類，D/N 標籤不保證每張影像皆來自足部，亦缺乏病人 ID，無法證明病人層級獨立或完全排除近似重複。47 張被排除的正常皮膚可能包含 dHash 誤判；特異度 1.000 僅代表該樣本觀察結果。未完成整足照片二元驗證或臨床驗證。原始影像及權重未公開；資料完整授權尚未確認。

- [實驗 Notebook](notebooks/DFU_GroupKFold_Final.ipynb)
- [外部測試摘要 CSV](results/external_validation/external_validation_summary.csv)
- [逐張預測與重疊篩查 CSV](results/external_validation/external_predictions.csv)
- [模型卡](results/external_validation/model_card.json)

## 期末組員成果與系統整合

- **固定切分重跑（陳思宇）**：[可重現性檢查](results/fixed_split_siyu/final_reproducibility_check.csv)、[各種子 AUC 等指標的群組 bootstrap CI](results/fixed_split_siyu/final_bootstrap_ci_by_run.csv)、[配對差異](results/fixed_split_siyu/final_paired_differences.csv)。25 項指標中 1 項超過原設定差異門檻（E1 Specificity +0.008）；36 組配對比較中 35 組的記錄區間包含 0。保留此組員成果，不與惠心的固定切分重跑、五折或 AZH 結果混用。
- **Grad-CAM 與錯誤分析（陳品婕）**：[Notebook](notebooks/DFU_ErrorAnalysis_GradCAM.ipynb)、[Grad-CAM 函式](src/gradcam.py)、[統計與重現說明](results/error_analysis/README.md)。採期中一致的 739/155/161 切分、E3/E4 seed 42；結果來自 PR #13。
- **DFU Lab 系統（張鉯喬）**：[程式](issue11/app.py)、[核心推論](issue11/core.py)、[依賴](issue11/requirements.txt)、[PR #14 與附件](https://github.com/Cammy0712/DFU-Wound-Detection/pull/14)。介面支援 E3 與 E4 的 seed 42 權重及 Grad-CAM；權重需由組內取得，放在 `issue11/weights/`，並以 [SHA-256 清單](issue11/sha256.txt)核對來源。不可直接替換成惠心本次重跑權重，因訓練切分及 checkpoint 欄位可能不同。系統的測試紀錄、展示影片與操作說明請參閱 PR #14 所列歷史版本附件。
- 系統啟動（於專案根目錄）：`cd issue11` → `python -m pip install -r requirements.txt` → `streamlit run app.py`。需符合原組員依賴版本及權重規格。合併後尚待組長在實機驗收；目前不可宣稱本次已重新測試或完成臨床系統介接。

## 研究流程
資料蒐集與標籤確認 → 資料品質與偏誤診斷 → 近似重複影像分組 → 資料集切分 → 影像前處理 → 模型實驗 → 效能評估 → 結果分析。

## 專案檔案
- `notebooks/`：Colab 實驗程式。
- `docs/`：研究報告與架構圖（逐步整理中）。
- `README.md`：專題介紹與研究進度。

## 組員分工
| 成員 | 負責工作 |
| --- | --- |
| 鄭惠心（組長） | 研究架構、GitHub 管理、各章節內容銜接、報告與簡報整合 |
| 張佩芩 | 第一章：緒論 |
| 陳品婕 | 第二章：核心技術與相關研究 |
| 張鉯喬 | 第二章：現有方案與研究缺口 |
| 陳思宇 | 第三章：模型設計與實驗方法 |
| 朱育宏 | 第三章：資料集與前處理 |

## 工作進度
透過 [GitHub Issues](https://github.com/Cammy0712/DFU-Wound-Detection/issues) 追蹤各組員任務，並使用 GitHub Projects 管理 Todo、In Progress、Done 狀態。

## 研究狀態
期末補充 E1、E4 五折群組交叉驗證與 AZH 外部皮膚區塊探索性測試已完成；Grad-CAM 與 DFU Lab 原型程式已合併，期末報告及實機驗收持續整理。

## 注意事項
本專題為學術研究用途，模型結果不應直接作為臨床診斷依據。
