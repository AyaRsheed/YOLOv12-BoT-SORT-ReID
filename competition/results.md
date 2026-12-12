# Results – Strong Baseline (YOLOv12 + BoT-SORT-ReID), ReID on/off

Paper: *Strong Baseline: Multi-UAV Tracking via YOLOv12 with BoT-SORT-ReID*, Yu-Hsi Chen, CVPRW 2025.
All numbers below come from runs that already existed on the lab PC (CPU only, no GPU). Nothing here is estimated
unless it says "estimate".

## 1. Experiment: turn off ReID (one change only)

Setup, identical for both versions: `MOT_yolov12n.pt`, `--img-size 1600`, `--track_buffer 60`, `--agnostic-nms`,
FP32 on CPU, frame 1 seeded with the ground-truth boxes (as in `predict_track3.py`).
Only difference: `--with-reid` (SBS-S50 ReID model) on / off.
Data: training sequences **BB1_01** and **C_06**, **first 100 frames** each (the third planned sequence, T_04, was
stopped because ReID on CPU is too slow: ~12.5 s per frame).
Evaluation: TrackEval (HOTA; CLEAR and Identity at IoU 0.5). Source: `results/metrics_reid_ablation_first100_trackeval.csv`.

| Version | Sequence | HOTA | DetA | AssA | MOTA | IDF1 | IDSW | FP | FN | GT boxes |
|---|---|---|---|---|---|---|---|---|---|---|
| **ReID on (paper)** | BB1_01 | 69.04 | 67.97 | 70.26 | 92.00 | 95.42 | 4 | 43 | 73 | 1500 |
| | C_06 | 85.29 | 84.31 | 86.44 | 99.89 | 99.94 | 0 | 4 | 0 | 3500 |
| | **overall** | **80.82** | **78.52** | **83.70** | **97.52** | **98.60** | **4** | 47 | 73 | 5000 |
| **ReID off** | BB1_01 | 68.71 | 67.64 | 69.95 | 91.33 | 95.07 | 8 | 43 | 79 | 1500 |
| | C_06 | 85.29 | 84.31 | 86.44 | 99.89 | 99.94 | 0 | 4 | 0 | 3500 |
| | **overall** | **80.73** | **78.43** | **83.61** | **97.32** | **98.50** | **8** | 47 | 79 | 5000 |
| **Difference (off − on)** | overall | −0.09 | −0.09 | −0.09 | −0.20 | −0.10 | +4 | 0 | +6 | |

On C_06 the two versions give identical results; the whole difference comes from BB1_01.

### Counts (a) / (b) / (c)
**Not computed.** The planned 10-sequence local check (7 crowded and 3 sparse sequences) with the counts
(a) trackers ending on background, (b) two trackers on one drone and (c) late drones never tracked was stopped
before it ran, so no numbers exist for them.

## 2. Earlier comparison: simple settings vs paper settings (both without ReID)

Training sequences BB1_01, C_06, T_04, all 750 frames, evaluated with py-motmetrics at IoU 0.5
(`results/metrics_full750.csv`).
- A_simple = `--img-size 640`, `--track_buffer 30`.
- B_noReID = `--img-size 1600`, `--track_buffer 60` (paper settings without ReID).

Both use the same weights, no ReID and no agnostic NMS, so **two settings change at once** (image size and buffer).

| Version | MOTA | IDF1 | IDSW | FP | FN | Recall | Precision | MT / ML (of 85) |
|---|---|---|---|---|---|---|---|---|
| A_simple (640, buffer 30) | 65.7 | 53.3 | 462 | 1364 | 19806 | 68.6 | 96.9 | 36 / 1 |
| B_noReID (1600, buffer 60) | 97.1 | 87.4 | 97 | 656 | 1068 | 98.3 | 99.0 | 84 / 0 |

The same comparison on the first 300 frames is in `results/metrics_first300.csv`. The conclusion is the same:
MOTA 68.1 vs 97.4.

## 3. Competition submission (Codabench, Beyond Strong Baseline LTS-P, competition 17900)

| Submission | Settings | Content | Codabench score |
|---|---|---|---|
| `LTS-P_c640_noreid.zip` (on the lab PC: `F:\seminar\code\BoT-SORT\submit\`, not in git) | MOT_yolov12n, 640 px, **no ReID**, buffer 60, agnostic NMS | 98 sequence files, 74,511 frames, 1,315,078 boxes | **not known yet** (HOTA / MOTA / IDF1) |
| full paper method (1600 px + ReID) | – | **not made** | – |

Why there is no submission with the full paper method: measured CPU speeds on this PC are
- 640 px without ReID: about 0.12 s per frame (the whole test set took about 2.5 h),
- 1600 px without ReID: about 1.0 s per frame,
- 1600 px with ReID: about 12.5 s per frame.

At 12.5 s per frame, the 74,511 test frames would take about 11 days (estimate). So the submission uses 640 px
and no ReID. That makes it two changes away from the paper, and it is **not** the clean one-change experiment
(that is section 1).

## 4. Media (`media/`)

| File | What it shows |
|---|---|
| `hook_StrongBaseline.mp4` | opening clip, side by side on C_06: A_simple (left) vs paper settings without ReID (right), with live counters for tracked drones and ID switches |
| `full_A_simple_{BB1_01,C_06,T_04}.mp4` | A_simple settings, whole sequence |
| `ablation_B_noReID_{BB1_01,C_06,T_04}.mp4` | paper settings without ReID, whole sequence |
| `slides_C06_tracked.png`, `C06_00083_tracked_raw.jpg` | tracked frame of C_06 |
| `pipeline/step1_frame … step5_tracks.png` | pipeline figure: frame → detection → Kalman → ReID → tracks |
| `slide_preview.png`, `slide2_preview.png` | slide previews |

All videos are H.264 and play in PowerPoint.

## 5. Four sentences for the slides

1. **DetA or AssA?** The main problem is **DetA**, i.e. finding the drones. In both versions DetA (78.5) is lower
   than AssA (83.7). The hard sequence BB1_01 has DetA 68. In the 750-frame runs, missed and false boxes
   (FN 1068 + FP 656) far outnumber ID switches (97).
2. **Was my prediction right?** Partly. As predicted, DetA stayed about the same and ID switches went up (4 → 8).
   But AssA did **not** drop more than DetA: HOTA, DetA and AssA each dropped by only 0.09 points. In C_06 nothing
   changed at all. Motion matching (Kalman filter + IoU) already links almost every drone. ReID only mattered at
   a few moments in BB1_01. With drones only about 5 px wide, the crops hold little appearance information.
3. **What the paper could not show:** on a CPU, ReID makes tracking about 12× slower (12.5 vs 1.0 s per frame)
   for about 0.1 HOTA on our clips. Image resolution and track buffer (640/30 → 1600/60) changed MOTA from
   65.7 to 97.1. Resolution, not ReID, is what makes this baseline strong on tiny drones.
4. **What to test next:** repeat the ReID on/off test on more and longer sequences (e.g. 7 crowded + 3 sparse,
   all 750 frames, on a GPU). 2 sequences × 100 frames is too little to tell a 0.1-point difference from noise.
   Also test 640 vs 1600 alone, because our Codabench submission is at 640 px.

## 6. Limitations
- The ReID ablation covers only 2 sequences × 100 frames (CPU time).
- Training sequences are used for the local check, because test labels are hidden. The model may have seen
  these sequences during training, so the absolute numbers are probably optimistic.
- Section 2 changes two settings at once.
