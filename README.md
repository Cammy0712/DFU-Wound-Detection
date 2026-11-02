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
期中 Proposal 準備中。研究架構與第三章 3.1 初稿已建立，其餘章節持續整理。

## 注意事項
本專題為學術研究用途，模型結果不應直接作為臨床診斷依據。
