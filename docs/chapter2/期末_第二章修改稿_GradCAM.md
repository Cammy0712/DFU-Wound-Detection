# 期末第貳章修改稿：核心技術補充 Grad-CAM 與比較表更新

負責：陳品婕（B11356051）｜對應 Issue #10｜底稿：`docs/第六組_期中報告_v10.docx` 第貳章

> 本檔為修改內容草稿，貼回 Word 時依老師範本格式調整。期中原檔不覆蓋。
> 文獻數量與年份要求須與張鉯喬核對（見文末「待確認」）。

---

## 一、理論基礎與核心技術：新增（五）

**（五）可解釋性方法：Grad-CAM**

卷積神經網路的判斷過程不易直接理解，在醫療情境中，使用者需要知道模型「看哪裡」才做出判斷。Grad-CAM（Gradient-weighted Class Activation Mapping）以目標類別分數對最後一個卷積層特徵圖的梯度，計算各通道的權重，再將特徵圖加權相加並經 ReLU，得到與輸入影像對應的粗略熱圖（Selvaraju et al., 2017）。此方法不需修改網路結構或重新訓練，可直接套用於 ResNet-18 與 EfficientNet-B0。

但熱圖只代表模型判斷時依賴的區域，並不等於病灶位置。Adebayo et al. (2018) 指出，部分顯著圖方法即使模型參數被隨機化，產生的圖仍與原本相似，顯示熱圖可能反映影像本身的邊緣與紋理，而非模型學到的知識；Saporta et al. (2022) 在胸部 X 光的評估中也發現，顯著圖與專家標註病灶的重疊程度仍明顯不及放射科醫師。本研究的 Patches 資料沒有病灶位置標註，因此僅以 Grad-CAM 輔助錯誤分析，觀察模型是否關注背景、邊緣或非病灶紋理，不將熱區解讀為已驗證的潰瘍位置。

---

## 表 2-1 相關研究比較：「本研究」列更新

| 欄位 | 期中 | 期末（建議） |
|---|---|---|
| 方法 | Random Forest, ResNet-18, EfficientNet-B0；群組切分；二元分類 | 同期中，另加 Grad-CAM 可解釋性與錯誤案例分析 |
| 評估指標 | Accuracy, Precision, Recall, Specificity, F1, AUC | 同期中，另加 Wilson 95% 信賴區間與高敏感度操作點 |
| 主要結果 | 測試集 F1：CNN 0.973 至 0.983、Random Forest 0.951（3 個種子平均，初步結果） | **數值不變**（期中三種子結果）；錯誤分析結果見第肆章，填入前以 `outputs/error_analysis/` 實際輸出為準 |
| 限制 | 單一資料來源、測試集小；不做定位、分割或分級 | 同期中；另註明「Grad-CAM 熱區無病灶標註可驗證」 |

註：表 2-1 的各研究使用不同資料集與任務（分類、偵測、分割、分級），指標不可直接比較或排名；表下文字請保留此說明。

---

## 表 2-2 現有解決方案功能比較：「本專題」欄更新

| 功能項目 | 期中 | 期末 |
|---|---|---|
| AI 判斷結果可解釋性 | △（規劃中） | ◐（部分支援） |

建議用 ◐ 而不是 ●：本專題已提供 Grad-CAM 熱圖，但沒有病灶標註可驗證熱區正確性，也沒有臨床人員評估。若組長希望標 ●，表下註解需寫清楚「熱圖未經病灶位置驗證」。

表 2-2 後的文字建議改為：

> 由表 2-2 可知，既有方案各自聚焦於可解釋性、缺血與感染辨識或嚴重程度分級。本研究不追求功能涵蓋，而是定位於二元分類的評估可信度：以群組切分降低近似重複影像的影響，並在相同條件下比較模型與訓練策略；期末加入 Grad-CAM，用於檢視模型判斷依據與錯誤案例，但因缺乏病灶標註，熱圖僅作輔助說明。

---

## 參考文獻（新增，APA 7）

- Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity checks for saliency maps. In *Advances in Neural Information Processing Systems 31* (pp. 9505–9515).
- Saporta, A., Gui, X., Agrawal, A., Pareek, A., Truong, S. Q. H., Nguyen, C. D. T., Ngo, V.-D., Seekins, J., Blankenberg, F. G., Ng, A. Y., Lungren, M. P., & Rajpurkar, P. (2022). Benchmarking saliency methods for chest X-ray interpretation. *Nature Machine Intelligence, 4*(10), 867–878. https://doi.org/10.1038/s42256-022-00536-x
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. In *Proceedings of the IEEE International Conference on Computer Vision* (pp. 618–626). https://doi.org/10.1109/ICCV.2017.74

> 以上三篇由 AI 協助草擬，**交件前須由負責組員對照原文核對**作者、頁碼與 DOI，並記入 AI 使用與人工查核紀錄。

---

## 待確認

1. 張鉯喬：老師對文獻數量與年份（例如近五年篇數）的要求；新增 3 篇中 Selvaraju (2017)、Adebayo (2018) 較舊，若年份不符，可只保留 Selvaraju 作為方法出處。
2. 組長：表 2-2 本專題可解釋性用 ◐ 或 ●。
3. 表 2-1 本研究列的結果欄是否改用期末數字：若期末重跑結果與期中一致，維持期中三種子平均即可。
