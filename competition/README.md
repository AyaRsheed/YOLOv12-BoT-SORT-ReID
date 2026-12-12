# Seminar: Strong Baseline multi-UAV tracking, run on a CPU lab PC

Seminar on multi-object tracking in video (UAV / drone tracking), Sapir College.

## The paper
*Strong Baseline: Multi-UAV Tracking via YOLOv12 with BoT-SORT-ReID*, Yu-Hsi Chen, CVPR Workshops 2025
(original code: https://github.com/wish44165/YOLOv12-BoT-SORT-ReID; this repo is a fork of it).

The method is tracking-by-detection:
1. **YOLOv12n** detects the drones in every frame. The paper runs it at an input size of 1600 px, because the
   drones are only about 5 px wide.
2. **BoT-SORT** links the detections into tracks. It uses a Kalman filter for motion, camera-motion compensation,
   IoU matching and an optional **ReID** appearance model (SBS-S50).
3. In frame 1, the given ground-truth boxes are used as the starting tracks.

## My experiment
**One change: ReID on vs off.** Everything else stays the same: same weights (`MOT_yolov12n.pt`), 1600 px,
track buffer 60, agnostic NMS, FP32.

My prediction (written before the run): without ReID, AssA drops more than DetA, because ReID only helps to keep
IDs, not to find drones. So DetA stays about the same, AssA and HOTA drop a little, and ID switches go up.

**Result** (TrackEval, training sequences BB1_01 + C_06, first 100 frames each):

| | HOTA | DetA | AssA | MOTA | IDF1 | IDSW |
|---|---|---|---|---|---|---|
| ReID on (paper) | 80.82 | 78.52 | 83.70 | 97.52 | 98.60 | 4 |
| ReID off | 80.73 | 78.43 | 83.61 | 97.32 | 98.50 | 8 |

ReID made almost no difference here: HOTA, DetA and AssA each changed by 0.09 points, and ID switches went
from 4 to 8. The bigger problem is finding the drones (DetA < AssA). Image size and track buffer
(640/30 → 1600/60) changed MOTA from 65.7 to 97.1. On this CPU, ReID makes tracking about 12× slower.

Full tables, the competition submission and the conclusions: **[results.md](results.md)**.

## Folder contents
| Path | Content |
|---|---|
| `results.md` | all results and conclusions |
| `results/*.csv` | the metric tables (TrackEval ReID ablation; py-motmetrics 300 / 750 frames) |
| `media/` | videos (H.264) and images for the slides |
| `scripts/` | the scripts that produced these results (see below) |

Not in git: datasets, weights, submission zip.

## How to run on the lab PC
Windows PowerShell, CPU only. C: is wiped every night; F: (`F:\seminar`) survives. Paths:
- Repo code: `F:\seminar\code\BoT-SORT`.
- Detector weights: `yolov12\weights\v1\MOT_yolov12n.pt`.
- ReID model: `logs\sbs_S50\model_0016.pth`.
- Seminar scripts: `F:\seminar\code\seminar_tools`.
- `setup_env.ps1` / `env.ps1`: `F:\seminar\`. Copies of both are in `scripts/`.

**1. Setup** (once per day, because the nightly wipe deletes the environment on C:)
```powershell
# only the first time: portable uv (installs Python + packages) into F:\seminar\tools
curl.exe -L -o $env:TEMP\uv.zip https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip
Expand-Archive $env:TEMP\uv.zip F:\seminar\tools\uv -Force
# every day: Python 3.11 + torch 2.2.2 (CPU) + packages -> C:\sb_env (pins numpy==1.26.4, faiss-cpu==1.8.0)
powershell -ExecutionPolicy Bypass -File F:\seminar\setup_env.ps1
# in every new PowerShell: PATH + the $PY variable (= C:\sb_env\Scripts\python.exe)
. F:\seminar\env.ps1
```

**2. Run on one test video** (here C_10). `predict_track3.py` expects `<folder>\Test_imgs\<seq>\*.jpg` and
`<folder>\TestLabels_FirstFrameOnly\<seq>.txt`.
```powershell
New-Item -ItemType Directory -Force C:\bsb_data\test, C:\bsb_one\Test_imgs | Out-Null
curl.exe -L -o C:\bsb_data\Test.zip https://zenodo.org/api/records/16299533/files/Test.zip/content   # 3.6 GB
tar.exe -xf C:\bsb_data\Test.zip -C C:\bsb_data\test TestImages/C_10 TestLabels_FirstFrameOnly
Move-Item C:\bsb_data\test\TestImages\C_10 C:\bsb_one\Test_imgs\
Move-Item C:\bsb_data\test\TestLabels_FirstFrameOnly C:\bsb_one\
cd F:\seminar\code\BoT-SORT
# paper method (1600 px + ReID): about 12.5 s per frame on this CPU -> about 2.5 h for 750 frames
& $PY tools/predict_track3.py --weights ./yolov12/weights/v1/MOT_yolov12n.pt --source C:/bsb_one/ `
    --img-size 1600 --track_buffer 60 --device cpu --agnostic-nms --hide-labels-name --nosave `
    --project C:/bsb_work/runs --save_path_answer C:/bsb_work/out_reid `
    --with-reid --fast-reid-config logs/sbs_S50/config.yaml --fast-reid-weights logs/sbs_S50/model_0016.pth
# experiment = the same command without the three ReID arguments (about 1 s per frame); write it to another folder:
& $PY tools/predict_track3.py --weights ./yolov12/weights/v1/MOT_yolov12n.pt --source C:/bsb_one/ `
    --img-size 1600 --track_buffer 60 --device cpu --agnostic-nms --hide-labels-name --nosave `
    --project C:/bsb_work/runs --save_path_answer C:/bsb_work/out_noreid
```
The result is `C:\bsb_work\out_reid\C_10.txt`, in the submission format. The whole test set at 640 px without
ReID (the Codabench submission) is `scripts/run_test_c640.ps1` followed by `scripts/make_submission_zip.ps1`.

**3. Evaluate.** The test labels are hidden, so evaluation uses the training sequences with ground truth in
`F:\seminar\code\data\MOT\track3_eval` (first 100 frames of BB1_01, C_06, T_04 + `gt\`).
```powershell
# a) reproduce the ReID on/off table from the saved results (takes seconds)
cd F:\seminar\code\seminar_tools
& $PY eval_trackeval.py --gt ..\data\MOT\track3_eval\gt --max-frame 100 --work C:\bsb_work\te `
    --res A_ReID=..\BoT-SORT\submit\track3_eval\exp100_A_reid B_noReID=..\BoT-SORT\submit\track3_eval\exp100_B_noreid `
    --seqs BB1_01 C_06
# b) or track them again first (no ReID: about 5 min for 3 x 100 frames), then evaluate
cd F:\seminar\code\BoT-SORT
& $PY tools/predict_track3.py --weights ./yolov12/weights/v1/MOT_yolov12n.pt --source ../data/MOT/track3_eval/first100/ `
    --img-size 1600 --track_buffer 60 --device cpu --agnostic-nms --hide-labels-name --nosave `
    --project C:/bsb_work/runs --save_path_answer C:/bsb_work/check_noreid
cd F:\seminar\code\seminar_tools
& $PY eval_trackeval.py --gt ..\data\MOT\track3_eval\gt --max-frame 100 --work C:\bsb_work\te2 `
    --res noReID=C:\bsb_work\check_noreid --seqs BB1_01 C_06 T_04
```
`eval_trackeval.py` prints HOTA, DetA, AssA, MOTA, IDF1, IDSW, FP and FN per sequence and overall
(`--csv file.csv` saves the table).

Measured speed on this PC: about 0.12 s per frame (640 px, no ReID), about 1.0 s per frame (1600 px, no ReID),
about 12.5 s per frame (1600 px + ReID).

### Scripts (`scripts/`)
| Script | What it did |
|---|---|
| `setup_env.ps1`, `env.ps1` | rebuild the Python environment on C: after the nightly wipe; set PATH and `$PY` |
| `run_reid_ablation100.ps1` | the ReID on/off runs (first 100 frames) |
| `eval_trackeval.py` | TrackEval evaluation (HOTA, DetA, AssA, MOTA, IDF1) |
| `eval_mot.py` | py-motmetrics evaluation (300 / 750 frames) and per-frame event files |
| `run_test_c640.ps1` | Codabench test-set run (640 px, no ReID, resumable) |
| `make_submission_zip.ps1` | checks the 98 result files and builds the flat submission zip |
| `render.py`, `make_full_video.py`, `make_hook.py`, `find_hook_segment.py`, `make_teaser.py`, `make_slide.py`, `make_pipeline_imgs.py` | videos and images in `media/` |

Submission format (one `<seq>.txt` per sequence at the zip root): `frame,id,x,y,w,h,1,1,1`, with frame numbers
starting at 1 and x,y the top-left corner in pixels.
