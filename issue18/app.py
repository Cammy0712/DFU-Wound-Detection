"""DFU local research interface. Keep this file beside core.py."""
from time import perf_counter
import streamlit as st
from core import WEIGHT, decode, load
from heatmap_support import predict, PALETTES, render, colorize
from hashlib import sha256

import base64
import re

def html(block):
    # Render only the static inline artwork defined below.
    def icon(match):
        svg=match.group().replace('<svg ', '<svg xmlns="http://www.w3.org/2000/svg" ',1).replace('currentColor','#007e75')
        data=base64.b64encode(svg.encode()).decode()
        return f'<img alt="" src="data:image/svg+xml;base64,{data}">'
    st.html(re.sub(r'<svg .*?</svg>',icon,block,flags=re.S))

st.set_page_config(page_title="DFU Lab · 足部影像分類", layout="wide",initial_sidebar_state="collapsed")
html("""
<style>
.stApp{background:#f1f6f8;color:#142e42;font-family:"Segoe UI","Microsoft JhengHei",sans-serif}
[data-testid="stHeader"]{background:transparent;height:0}
[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none}
.stMainBlockContainer{max-width:1210px;padding:1.6rem 2.4rem 2rem}
.brand,.line,.notice,.facts,.paneltitle,.piclabel{display:flex;align-items:center}
.brand{justify-content:space-between;padding-bottom:20px;border-bottom:1px solid #d7e4e9}
.line{gap:12px}.logotype{font-size:23px;letter-spacing:-.6px;color:#122f45;font-weight:750}
.logotype b{color:#00796e}.sectionname{font-size:14px;color:#4c6678;border-left:1px solid #c5d6dc;padding-left:14px}
.intro{padding:10px 0 6px}.intro h1{padding:0!important;margin:0!important;font-size:clamp(26px,3vw,34px);font-weight:750;letter-spacing:.02em;color:#102d43}
.brand img{width:39px;height:39px}.paneltitle img{width:22px;height:22px}.notice img{width:18px;height:18px}.notice{gap:7px;color:#516c7a;font-size:14px;margin-top:8px;line-height:1.65}
.notice img{flex-shrink:0}
.st-key-settings,.st-key-view{background:#fff;border:1px solid #dbe6ea;border-radius:20px;box-shadow:0 5px 16px #15344f05;padding:24px 26px}
.paneltitle{font-size:20px;font-weight:700;gap:10px;color:#142f44;padding-bottom:14px;border-bottom:1px solid #e6eef1}
.paneltitle img{color:#007e75}
.st-key-settings [data-testid="stWidgetLabel"] p{font-size:15px;font-weight:650;color:#203c50}
.st-key-settings [role=radiogroup]{gap:7px;flex-direction:column;align-items:stretch!important;width:100%}
.st-key-settings [role=radiogroup] label{margin:0;padding:10px 12px;border:1px solid #dae5ea;border-radius:10px;width:100%!important;max-width:none!important;background:white}
.st-key-settings [role=radiogroup] label:has(input:checked){background:#ebf9f6;border-color:#27a895;color:#06695f}
.st-key-settings [role=radiogroup] p{font-size:15px;font-weight:550}
[data-testid="stFileUploaderDropzone"]{background:#f6fafb!important;border:1.5px dashed #a5bdc7!important;border-radius:12px!important;min-height:92px;justify-content:center!important;flex-wrap:wrap}
[data-testid="stFileUploaderDropzone"] button{background:white!important;color:#12675f!important;border-color:#a8cec8!important}
[data-testid="stFileUploaderDropzoneInstructions"]{color:#526c7b}
.st-key-settings button[kind=primary]{border:0;border-radius:11px;min-height:48px;background:#00796d;color:white;box-shadow:0 3px 7px #00796d1a}
.st-key-settings button[kind=primary]:hover{background:#00665d}
.st-key-settings button[kind=primary] p{font-size:16px;font-weight:650}
.helper{font-size:13px;color:#557080;line-height:1.65;text-align:center}
.wait{text-align:center;padding:29px 0 32px}.wait img{width:min(276px,80%);display:block;margin:auto}
.wait strong{display:block;font-size:21px;color:#244559;margin:11px 0 7px}
.wait p{font-size:14px;color:#597280;margin:0;line-height:1.75}
.piclabel{font-size:14px;color:#345264;font-weight:650;gap:7px}.piclabel:before{content:"";height:15px;width:4px;border-radius:2px;background:#009182}
.st-key-view [data-testid=stImage] img{border-radius:12px;max-height:310px;object-fit:contain;background:#eff5f6}
.facts{gap:18px;flex-wrap:wrap;padding:14px 17px;border-radius:12px;background:#f2f7f9}
.facts>div{flex:1;white-space:nowrap}.facts small{display:block;font-size:13px;color:#536e7e}.facts b{color:#15374e;font-size:20px;font-variant-numeric:tabular-nums}
.nocam{background:#f1f6f8;padding:25px 14px;text-align:center;border-radius:12px;line-height:1.8;color:#486778;font-size:14px}
.st-key-view h3{font-size:24px;padding:0!important;color:#17354a}
.foot{font-size:13px;line-height:1.7;color:#516a7a;margin-top:6px}
@media(max-width:760px){.stMainBlockContainer{padding:15px}.sectionname{display:none}.st-key-settings,.st-key-view{padding:18px}.wait{padding:6px 0}.wait img{max-width:165px}}
</style>
<div class="brand"><div class="line">
<svg width="39" height="39" viewBox="0 0 40 40"><rect width="40" height="40" rx="12" fill="#007c70"/><path d="M9 16V10H15 M25 10H31V16 M9 24V30H15 M25 30H31V24 M14 20H26 M20 14V26" fill="none" stroke="white" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>
<span class="logotype">DFU <b>Lab</b></span><span class="sectionname">足部影像研究室</span></div>
</div>
<div class="intro"><h1>足部影像分類</h1>
<div class="notice"><svg width="18" height="18" viewBox="0 0 24 24"><path d="M12 2L3 6V11Q3 18 12 22Q21 18 21 11V6Z M8 12L11 15L16 9" fill="none" stroke="#387b79" stroke-width="2"/></svg>
僅供教學研究，不作為臨床診斷依據。請使用已授權、去識別的局部影像與匿名檔名。</div></div>
""")

def heading(title, path):
    html(f'<div class="paneltitle"><svg viewBox="0 0 24 24" width="23" height="23"><path d="{path}" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" stroke-width="1.8" fill="none"/></svg>{title}</div>')

def picture(title, image):
    html(f'<div class="piclabel">{title}</div>')
    st.image(image,width="stretch")

def empty_view():
    html("""
    <div class="wait">
    <svg viewBox="0 0 260 202" aria-hidden="true">
    <circle cx="130" cy="101" r="98" fill="#f1faf8"/>
    <circle cx="130" cy="101" r="79" fill="none" stroke="#addcd4" stroke-dasharray="2 6"/>
    <path d="M50 57V42Q50 32 60 32H76 M184 32H200Q210 32 210 42V57 M50 145V160Q50 170 60 170H76 M184 170H200Q210 170 210 160V145" stroke="#329c91" stroke-width="3" fill="none" stroke-linecap="round"/>
    <g transform="rotate(12 130 100)" stroke="#138c80" stroke-width="2">
    <g fill="#a5ded4"><ellipse cx="104" cy="46" rx="12" ry="16"/><ellipse cx="128" cy="39" rx="8" ry="11"/><ellipse cx="146" cy="44" rx="7" ry="10"/><ellipse cx="160" cy="54" rx="6" ry="8"/><ellipse cx="171" cy="67" rx="5" ry="7"/></g>
    <path d="M107 69C119 58 141 55 155 69C176 89 150 115 150 141C150 164 139 177 123 174C98 169 109 143 113 129C119 107 82 95 107 69Z" fill="#b4e7dc"/>
    <path d="M111 74Q133 52 151 77M124 124Q129 108 117 96M119 157Q130 170 140 151" stroke="#68c4b6" fill="none" stroke-linecap="round"/>
    </g>
    <path d="M65 98H195" stroke="#008e80" stroke-width="2"/><circle cx="65" cy="98" r="3" fill="#008e80"/><circle cx="195" cy="98" r="3" fill="#008e80"/>
    </svg>
    <strong>等待上傳影像</strong><p>選擇圖片後，這裡會顯示原圖。<br>按下「開始分析」即可查看分類結果與熱圖。</p></div>""")

left,right=st.columns([.39,.61],gap="medium")
with left,st.container(key="settings"):
    heading("分析設定","M3 6H9 M13 6H21 M3 18H13 M17 18H21 M9 4H13V8H9Z M13 16H17V20H13Z M3 12H5 M9 12H21 M5 10H9V14H5Z")
    html('<div style="font-size:15px;line-height:1.75;color:#28495b">兩個 AI 都會判斷足部影像是正常或異常。<br><b>第一次使用，直接用模型 A 即可。</b></div>')
    choices={"E3":"模型 A（預設）","E4":"模型 B（比較用）"}
    tag=st.radio("選擇分析模型",list(choices),format_func=choices.get,label_visibility="collapsed")
    with st.expander("如何比較兩個模型？"):
        st.write("先用模型 A 分析，記下分類與異常分數。保留同一張圖片，切換模型 B，再按一次「開始分析」。")
        st.write("兩個模型學習影像特徵的方式不同，分數與熱圖可能不同。分數較高不代表模型比較準。")
        st.caption("模型 A ＝ E3 · ResNet-18　｜　模型 B ＝ E4 · EfficientNet-B0")
    weight=WEIGHT.with_name(tag+"_seed42.pt")
    f=st.file_uploader("上傳影像",type=["jpg","jpeg","png"],max_upload_size=5)
    im=None
    if f is not None:
        try:
            im=decode(f.getvalue(),f.name)
        except ValueError as e:
            st.error(str(e))
    if not weight.is_file():
        st.warning(f"缺少 {weight.name}，目前僅能預覽。")
    run=st.button("開始分析",icon=":material/frame_inspect:",type="primary",width="stretch")
    html('<div class="helper">'+('按檔名旁的 × 移除圖片，再換下一張。' if f is not None else '支援 JPG、JPEG、PNG，單張上限 5 MB。')+'</div>')

with right,st.container(key="view"):
    heading("影像與結果","M3 8V4H8 M16 4H21V8 M3 16V20H8 M16 20H21V16 M3 12H8L10 9L14 15L16 12H21")
    # Keep only the current session's numerical result, never the uploaded photo.
    identity = (tag, sha256(f.getvalue()).digest(), weight.stat().st_mtime_ns) if im is not None and weight.is_file() else None
    saved = st.session_state.get("analysis")
    if run or identity is None or not saved or saved[0] != identity:
        st.session_state.pop("analysis", None)
        result = None
    else:
        _, result, elapsed = saved
    if run:
        if im is None:
            st.error("請先上傳有效影像。")
        elif not weight.is_file():
            st.error("缺少模型權重，未產生結果。")
        else:
            try:
                with st.spinner("正在載入模型並計算熱圖，首次分析可能較久…"):
                    t=perf_counter()
                    result=predict(im,load(weight,tag),tag)
                    elapsed=perf_counter()-t
                    st.session_state.analysis = (identity, result, elapsed)
            except Exception:
                st.error("分析失敗。請確認權重版本及環境，未產生結果。")
    if result is not None:
        label,p,cam=result
        st.subheader(choices[tag][:4]+"　"+label,anchor=False)
        word,color=("異常","#ae480f") if label=="Abnormal" else ("正常","#007568")
        html(f'<div class="facts"><div><small>分類結果</small><b style="color:{color}">{word}</b></div><div><small>異常分數</small><b>{p:.6f}</b></div><div><small>分析時間（含載入）</small><b>{elapsed:.3f} 秒</b></div></div>')
        if cam is not None:
            with left:
                with st.container(border=True):
                    st.markdown("**熱圖顯示設定**")
                    palette = st.selectbox("色彩映射", list(PALETTES), format_func=PALETTES.get)
                    transparency = st.slider("熱圖透明度", 0, 100, 25, 5, format="%d%%")
                    st.caption("數值越高，原圖越清楚。調整顯示不影響分類與分數。")
            blended, legend = render(im, cam, palette, transparency)
        a,b=st.columns(2)
        with a:picture("原始影像",im)
        with b:
            if cam is not None:
                picture("Grad-CAM 疊圖", blended)
                st.image(legend, width="stretch", output_format="PNG")
                html('<div style="display:flex;justify-content:space-between;font-size:13px"><span>0　低</span><span>相對活化程度</span><span>高　1</span></div>')
            else:
                html('<div class="piclabel">Grad-CAM 熱圖</div><div class="nocam">目前沒有可顯示的熱區。<br>分類已完成。</div>')
        if cam is not None:
            with st.expander("查看獨立熱圖（不含原圖）"):
                st.image(colorize(cam, palette), width=224, output_format="PNG")
                st.caption("透明度只影響疊圖。各模型採用不同參考值，不宜直接比較顏色深淺。")
            st.caption("疊圖完全透明，目前只顯示原圖。熱圖無法界定傷口邊界。" if transparency == 100 else "色階越接近 1，該區域對異常分類的貢獻越高。熱圖無法界定傷口邊界。")
    elif im is not None:
        st.image(im,width=300,caption="原圖預覽")
        st.caption("按「開始分析」查看結果。切換模型時可沿用同一張圖片。")
    elif not run and f is None:
        empty_view()
    else:
        st.caption("請選擇完整的 JPG、JPEG 或 PNG 圖片。")
html('<div class="foot">異常分數 ≥ 0.5 判為 Abnormal（異常），低於 0.5 判為 Normal（正常）。分數不代表準確率。<br>本系統於本機執行分析，不主動儲存上傳的影像。</div>')
