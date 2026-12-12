# Rebuilds everything that the nightly wipe of C: deletes. Run once per day:
#     powershell -ExecutionPolicy Bypass -File F:\seminar\setup_env.ps1
# Afterwards, in each new shell:   . F:\seminar\env.ps1   (PATH + PY variable)
# Portable tools live on F:\seminar\tools (survive the wipe): uv (Python + packages), MinGit, gh.
$ErrorActionPreference = 'Stop'
$tools = 'F:\seminar\tools'
$env:UV_PYTHON_INSTALL_DIR = 'C:\sb_py'        # Python 3.11 itself (C:, rebuilt daily)
$env:UV_CACHE_DIR          = 'C:\sb_uvcache'
$venv = 'C:\sb_env'                              # the virtual environment (C:, rebuilt daily)
$uv = "$tools\uv\uv.exe"

& $uv python install 3.11
if (-not (Test-Path "$venv\Scripts\python.exe")) { & $uv venv --python 3.11 $venv }
$py = "$venv\Scripts\python.exe"

# Torch CPU build (no GPU on this PC). Versions pinned as in yolov12/requirements_win.txt.
& $uv pip install --python $py torch==2.2.2 torchvision==0.17.2 --index-url https://download.pytorch.org/whl/cpu
# yolov12/requirements_win.txt (without gradio / onnx* / onnxruntime-gpu: only used for export and web demo)
& $uv pip install --python $py numpy==1.26.4 opencv-python==4.9.0.80 timm==1.0.14 albumentations==2.0.4 `
    pycocotools==2.0.7 PyYAML==6.0.1 scipy==1.13.0 psutil==5.9.8 py-cpuinfo==9.0.0 huggingface-hub==0.23.2 safetensors==0.4.3
# BoT-SORT/requirements.txt + README extras (cython_bbox, faiss-cpu, seaborn)
& $uv pip install --python $py loguru scikit-image scikit-learn tqdm Pillow thop ninja tabulate lap motmetrics filterpy `
    h5py matplotlib prettytable easydict yacs termcolor gdown faiss-cpu==1.8.0 seaborn pandas cython tensorboard numpy==1.26.4
& $uv pip install --python $py cython_bbox imageio-ffmpeg numpy==1.26.4
& $py -c "import torch, cv2, cython_bbox, lap, faiss, tensorboard; print('env OK  torch', torch.__version__, 'threads', torch.get_num_threads())"
# the tracker itself imports (BoT-SORT always imports fast_reid, even without --with-reid)
Push-Location F:\seminar\code\BoT-SORT; & $py -c "import sys; sys.path.append('.'); import tracker.mc_bot_sort; print('tracker import OK')"; Pop-Location
