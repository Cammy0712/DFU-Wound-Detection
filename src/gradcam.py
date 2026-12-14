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

    def __call__(self, x: torch.Tensor, target_class: int | None = 1):
        """x: 1×3×H×W（已標準化）。target_class=None 表示用模型預測類別。

        回傳 (cam: H×W float32，0~1, probs: 長度 2 的 numpy 陣列)。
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
        cam = cam.cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min()) if cam.max() > cam.min() else np.zeros_like(cam)
        return cam.astype(np.float32), probs


def colorize(cam: np.ndarray, cmap: str = 'jet') -> np.ndarray:
    """0~1 熱圖 → uint8 RGB 色彩圖。"""
    import matplotlib
    return (matplotlib.colormaps[cmap](cam)[..., :3] * 255).astype(np.uint8)


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """將熱圖以 alpha 疊在原圖上，回傳 uint8 RGB。"""
    return (rgb.astype(np.float32) * (1 - alpha) + colorize(cam).astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)


def explain(model: nn.Module, image, target_class: int | None = 1, threshold: float = 0.5,
            target_layer: nn.Module | None = None, alpha: float = 0.4) -> dict:
    """單張影像的預測 + Grad-CAM，供介面直接呼叫。

    target_class=1 表示解釋「為什麼像潰瘍」（預設，對正常影像也能看出模型關注哪裡）；
    target_class=None 表示解釋模型預測的那一類。
    """
    rgb, x = preprocess(image)
    with GradCAM(model, target_layer) as gc:
        cam, probs = gc(x, target_class)
    p = float(probs[1])
    return dict(prob_abnormal=p, pred_label=CLASS_NAMES[int(p >= threshold)], threshold=threshold,
                target_class=CLASS_NAMES[target_class] if target_class is not None else 'predicted',
                image=rgb, heatmap=cam, heatmap_rgb=colorize(cam), overlay=overlay(rgb, cam, alpha),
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
