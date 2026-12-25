"""Display adapter for the team's Grad-CAM implementation."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
from .gradcam import explain, overlay, colorize, IMPROVED

PALETTES = {"viridis": "Viridis（紫綠黃）", "inferno": "Inferno（黑紅黃）",
            "plasma": "Plasma（紫紅黃）", "turbo": "Turbo（藍綠黃紅）", "jet": "Jet（藍綠紅）"}


def predict(image, model, tag):
    refs = json.loads(Path(__file__).with_name("heatmap_reference.json").read_text(encoding="utf8"))
    result = explain(model, image, target_class=1, ref=refs["ref"][tag]["Abnormal"], **IMPROVED)
    cam = result["heatmap"]
    if not np.isfinite(cam).all() or not np.isfinite(result["prob_abnormal"]):
        raise ValueError("Invalid model output")
    if np.ptp(cam) == 0 or cam.max() <= IMPROVED["min_show"]:
        cam = None
    return result["pred_label"], result["prob_abnormal"], cam


def render(image, cam, palette, transparency):
    base = np.asarray(image.resize((224, 224), Image.Resampling.BILINEAR))
    blend = overlay(base, cam, alpha=1 - transparency / 100, cmap=palette,
                    mode=IMPROVED["alpha_mode"], min_show=IMPROVED["min_show"],
                    gamma=IMPROVED["gamma"])
    ramp = np.linspace(0, 1, 480)[None, :].repeat(16, axis=0)
    return Image.fromarray(blend), Image.fromarray(colorize(ramp, palette))
