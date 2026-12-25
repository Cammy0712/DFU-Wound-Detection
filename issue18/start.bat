@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto failed
)
if not exist ".venv\dfu_ready" (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto failed
  echo installed > ".venv\dfu_ready"
)
if not exist ".venv\dfu_heatmap_ready" (
  ".venv\Scripts\python.exe" -m pip install matplotlib==3.10.8 || goto failed
  echo installed > ".venv\dfu_heatmap_ready"
)
set OMP_NUM_THREADS=2
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless false --server.address 127.0.0.1 --server.port 8501
:failed
pause
