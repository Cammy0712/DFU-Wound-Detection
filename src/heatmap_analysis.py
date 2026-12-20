"""Grad-CAM 熱圖視覺化改善與量化分析（期末後追加，依老師建議）。

用法：
    python src/heatmap_analysis.py --data <資料根目錄，內含 DFU/Patches> \
        --split results/error_analysis/split_assignment.csv \
        --weights <權重資料夾，內含 E3_seed42.pt、E4_seed42.pt> \
        --cases results/error_analysis/test_cases_all.csv \
        --out results/heatmap_viz --local-out <只留本機的資料夾>

輸出
- results/heatmap_viz/（可上傳，不含影像）：
    heatmap_reference.json   各模型、各目標類別的參考值（驗證集求得，供 norm='reference'）
    heatmap_quant_per_image.csv、heatmap_quant_summary.csv、heatmap_quant_tests.csv
    heatmap_quant_boxplot.png、legend_inferno.png
    prob_check.csv           本機重算的 P(Abnormal) 與 Colab 結果比對
- <local-out>/（含資料集原圖，授權不明，只留本機或組內雲端）：
    before_after_E3.png、before_after_E4.png、colormap_compare.png、
    normalization_compare.png、alpha_compare.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gradcam as G  # noqa: E402

MODELS = {'E3': ('resnet18', 'E3_seed42.pt', 'E3 ResNet-18'),
          'E4': ('effb0', 'E4_seed42.pt', 'E4 EfficientNet-B0')}
REF_Q = 95  # 參考值 = 驗證集該類影像「單張熱圖最大值」的第 95 百分位數


def run_cams(model, files, data_root):
    """回傳每張影像的 P(Abnormal) 與兩個目標類別的原始熱圖。"""
    out = []
    with G.GradCAM(model) as gc:
        for f in files:
            rgb, x = G.preprocess(os.path.join(data_root, f))
            _, probs = gc(x, 1)
            raw1 = gc.last_raw.copy()
            gc(x, 0)
            raw0 = gc.last_raw.copy()
            out.append(dict(file=f, rgb=rgb, p=float(probs[1]), raw={1: raw1, 0: raw0}))
    return out


def iqr_str(v):
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return ''
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return f'{med:.3f} [{q1:.3f}, {q3:.3f}]'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--cases', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--local-out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.local_out, exist_ok=True)
    torch.set_grad_enabled(True)

    split = pd.read_csv(a.split)
    val = split[split.split == 'val'].reset_index(drop=True)
    test = split[split.split == 'test'].reset_index(drop=True)
    colab = pd.read_csv(a.cases)

    refs, rows, checks, store = {}, [], [], {}
    for key, (arch, wfile, label) in MODELS.items():
        model = G.load_model(arch, os.path.join(a.weights, wfile))
        # ---- 參考值：只用驗證集，避免看測試集調參 ----
        vres = run_cams(model, val.file, a.data)
        refs[key] = {}
        for tgt, cname in ((1, 'Abnormal'), (0, 'Normal')):
            peaks = [r['raw'][tgt].max() for r, y in zip(vres, val.label) if y == tgt]
            refs[key][cname] = float(np.percentile(peaks, REF_Q))
        # ---- 測試集 ----
        tres = run_cams(model, test.file, a.data)
        cc = colab[colab.model == f'{key}_seed42'].set_index(['file', 'label'])
        thr_hr = float(cc.thr_HR.iloc[0])
        for r, y in zip(tres, test.label):
            fname = os.path.basename(r['file'])
            pc = float(cc.loc[(fname, int(y)), 'p_abnormal'])
            checks.append(dict(model=key, file=fname, p_local=r['p'], p_colab=pc, abs_diff=abs(r['p'] - pc)))
            pred05, predhr = int(r['p'] >= 0.5), int(r['p'] >= thr_hr)
            out05 = {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(y, pred05)]
            outhr = {(1, 1): 'TP', (0, 0): 'TN', (0, 1): 'FP', (1, 0): 'FN'}[(y, predhr)]
            tgt = 0 if out05 == 'TN' else 1          # 與錯誤分析相同：TN 解釋 Normal，其餘解釋 Abnormal
            raw = r['raw'][tgt]
            cname = 'Abnormal' if tgt == 1 else 'Normal'
            q = G.cam_quant(G.normalize_cam(raw, 'max'))
            rows.append(dict(model=key, file=fname, label=int(y), p_abnormal=round(r['p'], 4),
                             outcome_05=out05, outcome_HR=outhr, cam_target=cname,
                             peak_strength=float(raw.max() / refs[key][cname]), **q))
            store[(key, fname, int(y))] = r

    # ---- 輸出：參考值與機率比對 ----
    json.dump(dict(method=f'驗證集該類影像單張熱圖最大值的第 {REF_Q} 百分位數；norm="reference" 時 cam = clip(raw / ref, 0, 1)',
                   target_layer=dict(E3='layer4[-1]', E4='features[-1]'), ref=refs),
              open(os.path.join(a.out, 'heatmap_reference.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    chk = pd.DataFrame(checks)
    chk.to_csv(os.path.join(a.out, 'prob_check.csv'), index=False, encoding='utf-8-sig')
    print('P(Abnormal) 本機 vs Colab 最大差異：', chk.groupby('model').abs_diff.max().round(5).to_dict())

    df = pd.DataFrame(rows)
    df.round(4).to_csv(os.path.join(a.out, 'heatmap_quant_per_image.csv'), index=False, encoding='utf-8-sig')

    # ---- 量化摘要：閾值 0.5 的 TP/TN/FP，加上高敏感度閾值的 FN ----
    metrics = ['hot50', 'hot70', 'center_mean', 'edge_mean', 'ce_ratio', 'peak_strength']
    summ = []
    for key in MODELS:
        d = df[df.model == key]
        groups = [('TP', d[d.outcome_05 == 'TP']), ('TN', d[d.outcome_05 == 'TN']),
                  ('FP', d[d.outcome_05 == 'FP']), ('FN（HR）', d[d.outcome_HR == 'FN'])]
        for g, gd in groups:
            summ.append(dict(model=key, group=g, n=len(gd), **{m: iqr_str(gd[m]) for m in metrics}))
    pd.DataFrame(summ).to_csv(os.path.join(a.out, 'heatmap_quant_summary.csv'), index=False, encoding='utf-8-sig')

    from scipy.stats import mannwhitneyu
    tests = []
    for key in MODELS:
        d = df[df.model == key]
        for m in metrics:
            x, y = d[d.outcome_05 == 'TP'][m].dropna(), d[d.outcome_05 == 'TN'][m].dropna()
            u, pv = mannwhitneyu(x, y)
            tests.append(dict(model=key, metric=m, comparison='TP vs TN', n1=len(x), n2=len(y),
                              median_TP=round(x.median(), 4), median_TN=round(y.median(), 4), p_value=pv))
    pd.DataFrame(tests).to_csv(os.path.join(a.out, 'heatmap_quant_tests.csv'), index=False, encoding='utf-8-sig')

    # ---- 圖：量化箱形圖（不含影像，可公開） ----
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = 'Microsoft JhengHei'
    fig, axs = plt.subplots(2, 3, figsize=(12, 7))
    show = [('hot50', '高活化區域比例（熱度 ≧ 0.5）'), ('ce_ratio', '中央／邊緣平均熱度比'), ('peak_strength', '熱度強度（峰值／參考值）')]
    for i, key in enumerate(MODELS):
        d = df[df.model == key]
        grp = [('TP', d[d.outcome_05 == 'TP']), ('TN', d[d.outcome_05 == 'TN']),
               ('FP', d[d.outcome_05 == 'FP']), ('FN\n(HR)', d[d.outcome_HR == 'FN'])]
        for j, (m, t) in enumerate(show):
            ax = axs[i, j]
            data = [g[m].dropna().values for _, g in grp]
            ax.boxplot(data, widths=0.55, showfliers=False)
            for k, v in enumerate(data, 1):
                ax.scatter(np.random.default_rng(0).normal(k, 0.06, len(v)), v, s=10, alpha=0.55, color='#9A7D0A', zorder=3)
            ax.set_xticks(range(1, 5), [f'{n}\nn={len(v)}' for (n, _), v in zip(grp, data)], fontsize=8)
            ax.set_title(f'{MODELS[key][2]}：{t}', fontsize=9.5)
            if m == 'ce_ratio':
                ax.set_yscale('log'); ax.axhline(1, color='gray', lw=0.8, ls='--')
    fig.suptitle('Grad-CAM 熱圖量化（測試集 161 張；TN 以 Normal 為目標，其餘以 Abnormal 為目標）', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(a.out, 'heatmap_quant_boxplot.png'), dpi=200)
    plt.close(fig)

    lg = G.legend(G.RECOMMENDED_CMAP, 'Grad-CAM', '低', '高', '相對驗證集參考值', width_px=170, height_px=520, font='Microsoft JhengHei')
    plt.imsave(os.path.join(a.out, f'legend_{G.RECOMMENDED_CMAP}.png'), lg)

    # ---- 圖：改善前後比較（含原圖，只留本機） ----
    def cams_for(key, fname, tgt, label):
        r = store[(key, fname, label)]
        return r, r['raw'][tgt]

    def legacy(rgb, raw):
        return G.overlay(rgb, G.normalize_cam(raw, 'minmax'), 0.4, 'jet', 'uniform')

    def improved(rgb, raw, ref):
        P = G.IMPROVED
        return G.overlay(rgb, G.normalize_cam(raw, 'reference', ref), P['alpha'], P['cmap'], P['alpha_mode'],
                         P['min_show'], P['gamma'])

    GRAY = np.full((G.IMG_SIZE, G.IMG_SIZE, 3), 200, np.uint8)   # 不含原圖版本的底色

    def before_after(key, cases, fn, public=False):
        """public=True：不放原圖、熱圖疊在灰色底上（可公開）；False：疊在原圖上（只留本機）。"""
        ncol = 2 if public else 3
        fig = plt.figure(figsize=(3.2 * ncol, 2.75 * len(cases)))
        gs = fig.add_gridspec(len(cases), ncol + 1, width_ratios=[1] * ncol + [0.07], wspace=0.08, hspace=0.35)
        for i, (fname, tag) in enumerate(cases):
            tgt = 0 if tag.startswith('TN') else 1
            cname = 'Abnormal' if tgt else 'Normal'
            r, raw = cams_for(key, fname, tgt, 0 if tag[:2] in ('TN', 'FP') else 1)
            base = GRAY if public else r['rgb']
            panels = [(legacy(base, raw), '改善前：jet、逐張 min-max、α=0.4'),
                      (improved(base, raw, refs[key][cname]), f'改善後：{G.RECOMMENDED_CMAP}、參考值正規化、自適應透明度')]
            if not public:
                panels.insert(0, (r['rgb'], '原圖'))
            for j, (img, t) in enumerate(panels):
                ax = fig.add_subplot(gs[i, j]); ax.imshow(img); ax.axis('off')
                ax.set_title(t.replace('：', '\n') if public else t, fontsize=8)
            fig.text(0.01, 1 - (i + 0.5) / len(cases),
                     f'{tag}\n{fname}\nP={r["p"]:.3f}\n目標：{cname}\n熱度強度={raw.max() / refs[key][cname]:.2f}', fontsize=8.5, va='center')
        cax = fig.add_subplot(gs[len(cases) // 2 - 1:len(cases) // 2 + 1, ncol])
        sm = matplotlib.cm.ScalarMappable(cmap=G.RECOMMENDED_CMAP, norm=matplotlib.colors.Normalize(0, 1))
        cb = fig.colorbar(sm, cax=cax); cb.set_ticks([0, 0.5, 1])
        cb.set_label('改善後熱度（相對驗證集參考值）\n0＝無貢獻　1＝達參考值以上', fontsize=8)
        fig.suptitle(f'{MODELS[key][2]}：Grad-CAM 熱圖改善前後比較' + ('（僅熱圖，灰底）' if public else ''), fontsize=11)
        fig.subplots_adjust(left=0.17 if public else 0.12, right=0.86 if public else 0.88, top=0.93, bottom=0.02)
        fig.savefig(os.path.join(a.out if public else a.local_out, fn), dpi=180)
        plt.close(fig)

    CASES = {'E3': [('427.jpg', 'TP'), ('118.jpg', 'FP'), ('416.jpg', 'FN（HR）'), ('208.jpg', 'TN')],
             'E4': [('420.jpg', 'TP'), ('118.jpg', 'FP'), ('214.jpg', 'FN（HR）'), ('8.jpg', 'TN')]}
    for key, cs in CASES.items():
        before_after(key, cs, f'before_after_{key}.png')                          # 含原圖：只留本機
        before_after(key, cs, f'before_after_{key}_heatmap_only.png', public=True)  # 不含原圖：可公開

    # 色彩映射比較
    r, raw = cams_for('E3', '118.jpg', 1, 0)
    cam = G.normalize_cam(raw, 'reference', refs['E3']['Abnormal'])
    fig, axs = plt.subplots(2, 4, figsize=(10, 5.4))
    for j, cm in enumerate(['jet', 'turbo', 'viridis', 'inferno']):
        axs[0, j].imshow(G.overlay(r['rgb'], cam, 0.75, cm, 'adaptive', 0.1, 0.6)); axs[0, j].axis('off'); axs[0, j].set_title(cm, fontsize=10)
        col = G.colorize(np.linspace(0, 1, 256)[None, :].repeat(18, 0), cm)
        gray = (col.astype(float) @ [0.299, 0.587, 0.114]).astype(np.uint8)
        axs[1, j].imshow(np.vstack([col, np.repeat(gray[..., None], 3, 2)]), aspect='auto', extent=[0, 256, 36, 0])
        axs[1, j].set_ylim(36, 0); axs[1, j].set_xticks([]); axs[1, j].set_yticks([9, 27], ['彩色', '灰階'], fontsize=8)
    fig.suptitle('色彩映射比較（E3，118.jpg 偽陽性；下排：色階及其灰階亮度，亮度應單調遞增）', fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(a.local_out, 'colormap_compare.png'), dpi=180)
    plt.close(fig)

    # 正規化比較（同以 Abnormal 為目標，顯示不同信心的影像）
    tn = df[(df.model == 'E3') & (df.outcome_05 == 'TN')].file.tolist()
    weak = sorted(((store[('E3', f, 0)]['raw'][1].max() / refs['E3']['Abnormal'], f) for f in tn))
    weak = [f for v, f in weak if 0.15 <= v <= 0.5]
    cases = [('427.jpg', 'TP'), ('416.jpg', 'FN（HR）'), ('355.jpg', 'FP'), (weak[len(weak) // 2] if weak else '208.jpg', 'TN')]
    fig, axs = plt.subplots(len(cases), 3, figsize=(8.2, 2.7 * len(cases)))
    for i, (fname, tag) in enumerate(cases):
        r, raw = cams_for('E3', fname, 1, 0 if tag[:2] in ('TN', 'FP') else 1)
        for j, (nm, t) in enumerate([('minmax', '逐張 min-max（舊）'), ('max', '除以單張最大值'), ('reference', '除以驗證集參考值（新）')]):
            cam = G.normalize_cam(raw, nm, refs['E3']['Abnormal'] if nm == 'reference' else None)
            axs[i, j].imshow(G.overlay(r['rgb'], cam, 0.75, G.RECOMMENDED_CMAP, 'adaptive', 0.1, 0.6)); axs[i, j].axis('off')
            axs[i, j].set_title(f'{t}' if i == 0 else '', fontsize=9)
        axs[i, 0].text(-12, 112, f'{tag} {fname}\nP={r["p"]:.3f}\n峰值/參考值={raw.max() / refs["E3"]["Abnormal"]:.2f}',
                       fontsize=8, ha='right', va='center')
    fig.suptitle('正規化方式比較（E3，目標類別皆為 Abnormal）', fontsize=11)
    fig.subplots_adjust(left=0.2, right=0.99, top=0.93, bottom=0.01, wspace=0.05, hspace=0.12)
    fig.savefig(os.path.join(a.local_out, 'normalization_compare.png'), dpi=180)
    plt.close(fig)

    # 透明度比較
    r, raw = cams_for('E3', '427.jpg', 1, 1)
    cam = G.normalize_cam(raw, 'reference', refs['E3']['Abnormal'])
    fig, axs = plt.subplots(1, 4, figsize=(10.5, 3.0))
    for ax, (img, t) in zip(axs, [(r['rgb'], '原圖'), (G.overlay(r['rgb'], cam, 0.4, G.RECOMMENDED_CMAP, 'uniform'), '固定 α=0.4'),
                                  (G.overlay(r['rgb'], cam, 0.7, G.RECOMMENDED_CMAP, 'uniform'), '固定 α=0.7'),
                                  (G.overlay(r['rgb'], cam, 0.75, G.RECOMMENDED_CMAP, 'adaptive', 0.1, 0.6), '自適應：熱度越高越不透明')]):
        ax.imshow(img); ax.axis('off'); ax.set_title(t, fontsize=9)
    fig.suptitle('透明度比較（E3，427.jpg 正確案例）', fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(a.local_out, 'alpha_compare.png'), dpi=180)
    plt.close(fig)
    print('refs', json.dumps(refs))
    print(pd.DataFrame(summ).to_string())


if __name__ == '__main__':
    main()
