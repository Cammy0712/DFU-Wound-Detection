"""Run from issue11 with local weights and T01..T10."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from streamlit.testing.v1 import AppTest
import core
import heatmap_support as hm

torch.set_num_threads(2)
root = Path(__file__).resolve().parent
folder = root / 'DFU_test/images'
for tag in ['E3','E4']:
    m = core.load(core.WEIGHT.with_name(tag+'_seed42.pt'),tag)
    delta = []
    for i in range(1,11):
        path = folder / f'T{i:02d}.jpg'
        im = core.decode(path.read_bytes(), path.name)
        old = core.predict(im,m)
        label,score,cam = hm.predict(im,m,tag)
        assert label == old[0]
        delta.append(abs(old[1]-score))
        if i == 1:
            assert cam is not None
            colors = set()
            for cmap in hm.PALETTES:
                full,bar = hm.render(im,cam,cmap,0)
                colors.add(full.tobytes())
                clear,_ = hm.render(im,cam,cmap,100)
                assert np.array_equal(clear,im.resize((224,224),core.Image.Resampling.BILINEAR))
            assert len(colors)==len(hm.PALETTES)
    assert max(delta)<1e-6
    print(tag,'10/10 matched original classification. Max score change:',max(delta))

sample = BytesIO((folder/'T01.jpg').read_bytes())
sample.name='T01.jpg'
app=AppTest.from_file(str(root/'app.py'),default_timeout=90)
with patch('streamlit.file_uploader',return_value=sample) as upload, patch.object(hm,'predict',wraps=hm.predict) as run:
    app.run()
    app.button[0].click().run()
    assert not app.exception and app.slider[0].value==25
    first=app.session_state.analysis[1][0:2]
    app.slider[0].set_value(100).run()
    app.selectbox[0].select('inferno').run()
    app.slider[0].set_value(0).run()
    assert not app.exception and run.call_count==1 and first==app.session_state.analysis[1][0:2]
    app.radio[0].set_value('E4').run()
    assert not app.subheader and 'analysis' not in app.session_state
    app.button[0].click().run()
    assert app.slider and run.call_count==2
    upload.return_value=None
    app.run()
    assert not app.subheader and 'analysis' not in app.session_state and not app.exception
print('PASS: palettes, opacity, session reuse, model change, removal')
