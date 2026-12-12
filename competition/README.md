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

## How to run it on the lab PC (Windows, CPU only, C: wiped every night)
The repo code lives in `BoT-SORT/`. Weights: `BoT-SORT/yolov12/weights/v1/MOT_yolov12n.pt` and the ReID model
`BoT-SORT/logs/sbs_S50/model_0016.pth`, which `predict_track3.py` downloads from Hugging Face.

1. Make a Python 3.11 environment and install the packages from the paper's README. On this PC, `numpy==1.26.4`
   is needed (torch 2.2.2 fails with NumPy 2), plus `faiss-cpu==1.8.0`, `cython_bbox` and the CPU build of
   torch 2.2.2.
2. The paper's command on CPU, from `BoT-SORT/`. The input folder must contain `Test_imgs/<seq>/*.jpg` and
   `TestLabels_FirstFrameOnly/<seq>.txt`:
   ```
   python tools/predict_track3.py --weights ./yolov12/weights/v1/MOT_yolov12n.pt --source <folder>/ \
       --img-size 1600 --track_buffer 60 --device cpu --agnostic-nms --hide-labels-name --nosave \
       --save_path_answer <out> --with-reid --fast-reid-config logs/sbs_S50/config.yaml \
       --fast-reid-weights logs/sbs_S50/model_0016.pth
   ```
   The experiment is the same command without the last three ReID arguments.
3. Measured speed on this PC: about 0.12 s per frame (640 px, no ReID), about 1.0 s per frame (1600 px, no ReID),
   about 12.5 s per frame (1600 px + ReID).

### Scripts (`scripts/`)
| Script | What it did |
|---|---|
| `run_reid_ablation100.ps1` | the ReID on/off runs (first 100 frames) |
| `eval_trackeval.py` | TrackEval evaluation (HOTA, DetA, AssA, MOTA, IDF1) |
| `eval_mot.py` | py-motmetrics evaluation (300 / 750 frames) and per-frame event files |
| `run_test_c640.ps1` | Codabench test-set run (640 px, no ReID, resumable) |
| `make_submission_zip.ps1` | checks the 98 result files and builds the flat submission zip |
| `render.py`, `make_full_video.py`, `make_hook.py`, `find_hook_segment.py`, `make_teaser.py`, `make_slide.py`, `make_pipeline_imgs.py` | videos and images in `media/` |

Submission format (one `<seq>.txt` per sequence at the zip root): `frame,id,x,y,w,h,1,1,1`, with frame numbers
starting at 1 and x,y the top-left corner in pixels.
