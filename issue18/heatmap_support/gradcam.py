"""DFU 二元分類模型的 Grad-CAM 工具（可供介面 / 原型系統重複使用）。

模型介面（與 notebooks/DFU_Experiment.ipynb 相同）
-------------------------------------------------
- 架構：'resnet18'（E1–E3）或 'effb0'（E4），torchvision 實作，最後一層改為 2 類輸出。
- 類別順序：index 0 = Normal（正常皮膚），index 1 = Abnormal（潰瘍，正類）。
- 前處理：轉 RGB → 以雙線性插值縮放至 224×224 → ToTensor → ImageNet 平均數 / 標準差標準化。
- 輸出：softmax 後取 index 1 為 P(Abnormal)。預設閾值 0.5；高敏感度閾值請使用
  錯誤分析 notebook 從「驗證集」求得的值（存於 outputs/error_analysis/model_card.json）。

依賴套件：torch、torchvision、numpy、Pillow、matplotlib（只用於色彩對照表）。

使用範例
--------
    from gradcam import load_model, explain
    model = load_model('effb0', 'E4_seed42.pt')
    r = explain(model, 'some_image.jpg')
    r['prob_abnormal'], r['heatmap'], r['overlay']   # float, (224,224) float 0~1, (224,224,3) uint8

熱圖呈現（期末改善版，預設即為 IMPROVED）
-----------------------------------------
    import json
    refs = json.load(open('results/heatmap_viz/heatmap_reference.json'))['ref']
    cname = 'Abnormal'                                 # 要解釋的類別
    r = explain(model, 'img.jpg', target_class=1, ref=refs['E4'][cname],
                cmap='viridis', alpha=0.75)            # 介面：色彩映射選單 → cmap；透明度滑桿 → alpha
    r = explain(model, 'img.jpg', **LEGACY)            # 舊版外觀（jet、逐張 min-max、固定 α=0.4）
    bar = legend('viridis', 'Grad-CAM', '低', '高')     # 色階圖例（uint8 影像）
    cam_quant(r['heatmap'])                            # 高活化區域比例、中心 / 邊緣平均熱度

- norm='reference'：cam = clip(raw / ref, 0, 1)，ref 取自驗證集（同模型、同類別），
  不同影像的顏色深淺可互相比較；模型證據弱時熱圖會變淡，不會被硬拉到滿色。
  沒給 ref 時自動改用 norm='max'（raw / 單張最大值）。
- alpha_mode='adaptive'：熱度越高越不透明，低熱度區域保留原圖。
- 建議提供給使用者的色彩映射：viridis（預設）、inferno、turbo；jet 僅供對照舊版。

重要提醒：Grad-CAM 熱區只代表「模型做出此判斷時依賴的區域」，不是經過驗證的病灶位置，
不可作為潰瘍定位或臨床診斷依據。
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLASS_NAMES = ['Normal', 'Abnormal']          # index 0, index 1（正類）

_to_tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def build_model(arch: str, pretrained: bool = False) -> nn.Module:
    """建立與訓練時相同結構的模型（2 類輸出）。"""
    if arch == 'resnet18':
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif arch == 'effb0':
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    else:
        raise ValueError(f"未知架構: {arch}（只支援 'resnet18'、'effb0'）")
    return m


def load_model(arch: str, weights_path: str, device: str | torch.device = 'cpu') -> nn.Module:
    """載入錯誤分析 notebook 儲存的 state_dict，回傳 eval 模式模型。"""
    m = build_model(arch, pretrained=False)
    state = torch.load(weights_path, map_location=device)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    m.load_state_dict(state)
    return m.to(device).eval()


def default_target_layer(model: nn.Module) -> nn.Module:
    """最後一個卷積區塊（輸出 7×7 特徵圖）。"""
    if hasattr(model, 'layer4'):                 # ResNet
        return model.layer4[-1]
    if hasattr(model, 'features'):               # EfficientNet
        return model.features[-1]
    raise ValueError('無法自動判斷 target layer，請自行指定 target_layer')


def preprocess(image) -> tuple[np.ndarray, torch.Tensor]:
    """接受檔案路徑、PIL.Image 或 uint8 numpy 陣列；回傳 (224×224×3 uint8 影像, 1×3×224×224 tensor)。"""
    if isinstance(image, str):
        with Image.open(image) as im:
            image = im.convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    elif isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8)).convert('RGB')
        if image.size != (IMG_SIZE, IMG_SIZE):
            image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    else:
        image = image.convert('RGB')
        if image.size != (IMG_SIZE, IMG_SIZE):
            image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb = np.asarray(image, dtype=np.uint8)
    return rgb, _to_tensor(image).unsqueeze(0)


class GradCAM:
    """Grad-CAM（Selvaraju et al., 2017）。以 forward / backward hook 取特徵圖與梯度。

    用 with 敘述或在用完後呼叫 remove()，以移除 hook。
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None):
        self.model = model.eval()
        self.target_layer = target_layer or default_target_layer(model)
        self._acts = self._grads = None
        self._h = [self.target_layer.register_forward_hook(self._save_acts),
                   self.target_layer.register_full_backward_hook(self._save_grads)]

    def _save_acts(self, _m, _i, out):
        self._acts = out.detach()

    def _save_grads(self, _m, _gi, gout):
        self._grads = gout[0].detach()

    def remove(self):
        for h in self._h:
            h.remove()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def __call__(self, x: torch.Tensor, target_class: int | None = 1, norm: str = 'minmax',
                 ref: float | None = None):
        """x: 1×3×H×W（已標準化）。target_class=None 表示用模型預測類別。

        norm：熱圖正規化方式，見 normalize_cam()；預設 'minmax' 與舊版相同。
        回傳 (cam: H×W float32，0~1, probs: 長度 2 的 numpy 陣列)。
        未正規化的原始熱圖存在 self.last_raw（ReLU 後、放大至輸入尺寸）。
        """
        dev = next(self.model.parameters()).device
        x = x.to(dev).requires_grad_(True)
        with torch.enable_grad():
            logits = self.model(x)
            probs = F.softmax(logits, 1)[0].detach().cpu().numpy()
            cls = int(logits.argmax(1)) if target_class is None else int(target_class)
            self.model.zero_grad(set_to_none=True)
            logits[0, cls].backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)          # 每個通道的平均梯度
        cam = F.relu((weights * self._acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
        self.last_raw = cam.cpu().numpy().astype(np.float32)
        return normalize_cam(self.last_raw, norm, ref), probs


def normalize_cam(raw: np.ndarray, method: str = 'minmax', ref: float | None = None,
                  q: float = 99.0) -> np.ndarray:
    """把原始 Grad-CAM（≥0）轉成 0~1，供上色與量化使用。

    - 'minmax'    ：(raw - min) / (max - min)。舊版做法；每張圖都被拉到 0~1，
                    即使模型幾乎沒有證據，最高點也一定是最紅，不同影像之間不可比較。
    - 'max'       ：raw / max。保留 0 的意義（沒有貢獻 = 0），只把最高點設為 1；
                    適合看「單張圖內」的相對分布。
    - 'percentile'：raw / 第 q 百分位數後截斷在 1；避免單一極端像素主導色階。
    - 'reference' ：raw / ref 後截斷在 1；ref 為同一模型在「驗證集」上求得的參考值
                    （見 heatmap_reference.json），讓不同影像的熱度可以互相比較。
    """
    raw = np.maximum(raw.astype(np.float32), 0)
    if method == 'minmax':
        lo, hi = float(raw.min()), float(raw.max())
        out = (raw - lo) / (hi - lo) if hi > lo else np.zeros_like(raw)
    elif method == 'max':
        hi = float(raw.max())
        out = raw / hi if hi > 0 else np.zeros_like(raw)
    elif method == 'percentile':
        hi = float(np.percentile(raw, q))
        out = np.clip(raw / hi, 0, 1) if hi > 0 else np.zeros_like(raw)
    elif method == 'reference':
        if not ref or ref <= 0:
            raise ValueError("norm='reference' 需要提供 ref（驗證集求得的參考值）")
        out = np.clip(raw / ref, 0, 1)
    else:
        raise ValueError(f'未知的正規化方式：{method}')
    return out.astype(np.float32)


RECOMMENDED_CMAP = 'viridis'   # 感知均勻、灰階亮度單調、色覺差異者可辨；藍綠色調與皮膚／創面的紅黃色區隔明顯。舊版為 'jet'


def colorize(cam: np.ndarray, cmap: str = 'jet') -> np.ndarray:
    """0~1 熱圖 → uint8 RGB 色彩圖。"""
    import matplotlib
    return (matplotlib.colormaps[cmap](np.clip(cam, 0, 1))[..., :3] * 255).astype(np.uint8)


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4, cmap: str = 'jet',
            mode: str = 'uniform', min_show: float = 0.0, gamma: float = 1.0) -> np.ndarray:
    """將熱圖疊在原圖上，回傳 uint8 RGB。

    - mode='uniform' ：整張圖同一個透明度 alpha（舊版做法；低熱度處也會被染成藍色）。
    - mode='adaptive'：每個像素的不透明度 = alpha × ((cam − min_show)/(1 − min_show))^gamma，
                       熱度 ≤ min_show 完全透明並平滑過渡（不會出現硬邊），
                       低熱度區域保留原圖，只在模型依賴的區域上色。
    """
    heat = colorize(cam, cmap).astype(np.float32)
    if mode == 'uniform':
        a = np.full(cam.shape, alpha, dtype=np.float32)
    elif mode == 'adaptive':
        t = np.clip((cam - min_show) / max(1e-6, 1 - min_show), 0, 1)
        a = alpha * np.power(t, gamma)
    else:
        raise ValueError(f'未知的透明度模式：{mode}')
    a = a[..., None]
    return (rgb.astype(np.float32) * (1 - a) + heat * a).clip(0, 255).astype(np.uint8)


def legend(cmap: str = RECOMMENDED_CMAP, title: str = 'Grad-CAM', low: str = 'Low', high: str = 'High',
           note: str = '', width_px: int = 120, height_px: int = 420, font: str | None = None) -> np.ndarray:
    """產生直式色階圖例（uint8 RGB），可放在熱圖旁邊。中文標籤請指定 font（例如 'Microsoft JhengHei'）。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if font:
        plt.rcParams['font.family'] = font
    dpi = 100
    fig = plt.figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi)
    ax = fig.add_axes([0.35, 0.12, 0.22, 0.76])
    grad = np.linspace(1, 0, 256)[:, None]
    ax.imshow(grad, aspect='auto', cmap=cmap, extent=[0, 1, 0, 1])
    ax.set_xticks([]); ax.set_yticks([0, 0.5, 1]); ax.set_yticklabels(['0', '0.5', '1'], fontsize=8)
    ax.yaxis.tick_right()
    fig.text(0.46, 0.94, title, ha='center', fontsize=9, fontweight='bold')
    fig.text(0.46, 0.90, high, ha='center', fontsize=8)
    fig.text(0.46, 0.07, low, ha='center', fontsize=8)
    if note:
        fig.text(0.46, 0.01, note, ha='center', fontsize=6.5)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


# 改善後的預設視覺化設定（2026-12 期末後依老師建議調整）；舊版為 cmap='jet', norm='minmax', alpha_mode='uniform'
IMPROVED = dict(cmap=RECOMMENDED_CMAP, norm='reference', alpha=0.75, alpha_mode='adaptive', min_show=0.1, gamma=0.6)
LEGACY = dict(cmap='jet', norm='minmax', alpha=0.4, alpha_mode='uniform', min_show=0.0, gamma=1.0)


def explain(model: nn.Module, image, target_class: int | None = 1, threshold: float = 0.5,
            target_layer: nn.Module | None = None, alpha: float = 0.75, cmap: str = RECOMMENDED_CMAP,
            norm: str = 'reference', ref: float | None = None, alpha_mode: str = 'adaptive',
            min_show: float = 0.1, gamma: float = 0.6) -> dict:
    """單張影像的預測 + Grad-CAM，供介面直接呼叫。

    target_class=1 表示解釋「為什麼像潰瘍」（預設，對正常影像也能看出模型關注哪裡）；
    target_class=None 表示解釋模型預測的那一類。
    norm='reference' 需要 ref（heatmap_reference.json 內對應模型與目標類別的值）；
    若沒有 ref，會自動改用 'max' 並在回傳的 norm 欄位註明。
    要重現舊版外觀：explain(..., **LEGACY)。
    """
    if norm == 'reference' and not ref:
        norm = 'max'
    rgb, x = preprocess(image)
    with GradCAM(model, target_layer) as gc:
        cam, probs = gc(x, target_class, norm=norm, ref=ref)
        raw = gc.last_raw
    p = float(probs[1])
    return dict(prob_abnormal=p, pred_label=CLASS_NAMES[int(p >= threshold)], threshold=threshold,
                target_class=CLASS_NAMES[target_class] if target_class is not None else 'predicted',
                image=rgb, heatmap=cam, heatmap_raw=raw, norm=norm, cmap=cmap,
                heatmap_rgb=colorize(cam, cmap),
                overlay=overlay(rgb, cam, alpha, cmap, alpha_mode, min_show, gamma),
                note='熱區為模型判斷依據之視覺化，不代表已驗證的病灶位置。')


def cam_stats(cam: np.ndarray, top_q: float = 0.8) -> dict:
    """描述熱圖分布的簡單量化指標（供錯誤分析用）。

    - center_mass：熱度落在中央 50%×50% 區域的比例（patch 若置中拍攝，病灶常在中央）
    - border_mass：熱度落在外圍 10% 邊框的比例（偏高可能代表關注背景或邊緣）
    - hot_area：正規化熱度 ≥ top_q 之像素面積比例（越小越集中）
    - peak_rc：最大值所在 (row, col)，以 0~1 相對座標表示
    """
    h, w = cam.shape
    if cam.max() <= 0:                           # 沒有任何正向貢獻（熱圖全為 0）
        return dict(center_mass=np.nan, border_mass=np.nan, hot_area=0.0, peak_r=np.nan, peak_c=np.nan)
    tot = cam.sum() + 1e-8
    c0, c1 = h // 4, 3 * h // 4
    b = max(1, int(round(h * 0.1)))
    border = np.ones_like(cam, dtype=bool)
    border[b:h - b, b:w - b] = False
    pr, pc = np.unravel_index(int(cam.argmax()), cam.shape)
    return dict(center_mass=float(cam[c0:c1, c0:c1].sum() / tot),
                border_mass=float(cam[border].sum() / tot),
                hot_area=float((cam >= top_q).mean()),
                peak_r=float(pr / (h - 1)), peak_c=float(pc / (w - 1)))


def cam_quant(cam: np.ndarray) -> dict:
    """熱圖量化指標（輸入請用 norm='max' 的熱圖，使不同影像的比例可比較）。

    - hot50 / hot70：熱度 ≥ 0.5、≥ 0.7 的像素比例（高活化區域比例，越小越集中）
    - center_mean ：中央 50%×50% 區域的平均熱度
    - edge_mean   ：外圍 10% 邊框的平均熱度
    - ce_ratio    ：center_mean / edge_mean（> 1 表示中央活化較強）
    """
    h, w = cam.shape
    if cam.max() <= 0:
        return dict(hot50=0.0, hot70=0.0, center_mean=0.0, edge_mean=0.0, ce_ratio=np.nan)
    c0, c1 = h // 4, 3 * h // 4
    b = max(1, int(round(h * 0.1)))
    border = np.ones_like(cam, dtype=bool)
    border[b:h - b, b:w - b] = False
    cm, em = float(cam[c0:c1, c0:c1].mean()), float(cam[border].mean())
    return dict(hot50=float((cam >= 0.5).mean()), hot70=float((cam >= 0.7).mean()),
                center_mean=cm, edge_mean=em, ce_ratio=cm / em if em > 0 else np.nan)
