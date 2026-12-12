"""Real images for the "how does it work" slide, all from MultiUAV train sequence C_06.

  step1_frame.png   raw thermal frame (image 00083.jpg), swarm crop
  step2_detect.png  same crop, YOLOv12n detections (MOT_yolov12n.pt, imgsz 1600, conf 0.09, iou 0.7) -- boxes only, no IDs
  step3_kalman.png  drone GT-ID 17: BoT-SORT's own KalmanFilter fed with its positions (frames 156..186);
                    trail = filtered positions, dashed box + arrow = KF prediction 30 frames (1 s) ahead
  step4_reid.png    the same drone cropped from its GT box at 6 different times (like Fig. 2 of the paper)
  step5_tracks.png  same crop as 1-2, output of the full YOLOv12n + BoT-SORT-ReID run (track IDs)

Run from F:\\seminar\\code\\BoT-SORT:
  python ..\\seminar_tools\\make_pipeline_imgs.py --imgs <C_06 dir> --gt <C_06.txt> --tracked <tracked 00083.jpg> --out <dir>
"""
import argparse, os, sys
import cv2
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--imgs", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--tracked", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--weights", default="./yolov12/weights/v1/MOT_yolov12n.pt")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# same import dance as tools/predict_track3.py (local yolov12 copy of ultralytics)
sys.path.append(".")
sys.path.insert(0, os.path.abspath("yolov12"))
from ultralytics.nn.modules import block_v1 as block   # these weights need block_v1 (predict_track3 falls back to it)
sys.modules["ultralytics.nn.modules.block"] = block
from yolov12.models.experimental import attempt_load
from yolov12.utils.datasets import LoadImages
from yolov12.utils.general import scale_coords
from ultralytics.utils.ops import non_max_suppression
from tracker.kalman_filter import KalmanFilter

FRAME = 83                       # image index (00083.jpg) == GT frame 84
CY0, CY1, CX0, CX1 = 120, 360, 165, 549   # swarm crop, 384x240 (1.6:1) -- same as slide 1
UP = 3
HOT = (28, 159, 255)             # BGR amber
OUT_W, OUT_H = 1152, 720


def crop_up(img):
    return cv2.resize(img[CY0:CY1, CX0:CX1], (OUT_W, OUT_H), interpolation=cv2.INTER_CUBIC)


def save(name, img):
    cv2.imwrite(os.path.join(a.out, name), img)
    print("wrote", name)


src = os.path.join(a.imgs, f"{FRAME:05d}.jpg")
im0 = cv2.imread(src)

# ---- 1. raw frame ----
save("step1_frame.png", crop_up(im0))

# ---- 2. YOLOv12n detections only ----
model = attempt_load([a.weights], map_location="cpu").eval()
stride = int(model.stride.max())
ds = LoadImages(src, img_size=1600, stride=stride)
_, img, im0s, _ = next(iter(ds))
x = torch.from_numpy(img).float().unsqueeze(0) / 255.0
with torch.no_grad():
    pred = model(x)[0]
det = non_max_suppression(pred, 0.09, 0.7, agnostic=True)[0]
det[:, :4] = scale_coords(x.shape[2:], det[:, :4], im0s.shape).round()
print(f"YOLOv12n: {len(det)} detections on frame {FRAME}")
v = crop_up(im0)
for x1, y1, x2, y2, conf, cls in det.tolist():
    p1 = (int((x1 - CX0) * UP) - 3, int((y1 - CY0) * UP) - 3)
    p2 = (int((x2 - CX0) * UP) + 3, int((y2 - CY0) * UP) + 3)
    cv2.rectangle(v, p1, p2, HOT, 2, cv2.LINE_AA)
save("step2_detect.png", v)

# ---- GT for drone 17 ----
gt = {}
for line in open(a.gt):
    p = line.split(",")
    if int(p[1]) == 17:
        xx, yy, ww, hh = map(float, p[2:6])
        gt[int(p[0])] = (xx + ww / 2, yy + hh / 2, ww, hh)   # GT frame f == image f-1

# ---- 3. Kalman: feed frames 156..186, then predict 30 steps ahead ----
kf = KalmanFilter()
F0, F1, AHEAD = 156, 186, 30
mean, cov = kf.initiate(np.array(gt[F0]))
trail = [mean[:2].copy()]
for f in range(F0 + 1, F1 + 1):
    mean, cov = kf.predict(mean, cov)
    mean, cov = kf.update(mean, cov, np.array(gt[f]))
    trail.append(mean[:2].copy())
cur = mean.copy()
fut, fcov = mean.copy(), cov.copy()
for _ in range(AHEAD):
    fut, fcov = kf.predict(fut, fcov)
print(f"Kalman: now ({cur[0]:.1f},{cur[1]:.1f})  +{AHEAD} frames -> ({fut[0]:.1f},{fut[1]:.1f}); "
      f"actual GT at +{AHEAD}: {gt.get(F1 + AHEAD, (None, None))[:2]}")
# zoomed crop (1.6:1) centred between the trail start and the prediction
cxm = (trail[0][0] + fut[0]) / 2
cym = (trail[0][1] + fut[1]) / 2
ZW, ZH = 40, 25
Z = OUT_W / ZW                                     # 28.8x
fr = cv2.imread(os.path.join(a.imgs, f"{F1 - 1:05d}.jpg"))
M = np.float32([[Z, 0, OUT_W / 2 - Z * cxm], [0, Z, OUT_H / 2 - Z * cym]])
k = cv2.warpAffine(fr, M, (OUT_W, OUT_H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
k = cv2.addWeighted(k, 0.85, np.zeros_like(k), 0.15, 0)


def S(px, py):
    return int(OUT_W / 2 + Z * (px - cxm)), int(OUT_H / 2 + Z * (py - cym))


for n, (tx, ty) in enumerate(trail[:-1]):
    cv2.circle(k, S(tx, ty), 5, (235, 235, 235), -1, cv2.LINE_AA)
w2, h2 = cur[2] / 2, cur[3] / 2
cv2.rectangle(k, S(cur[0] - w2, cur[1] - h2), S(cur[0] + w2, cur[1] + h2), (255, 255, 255), 4, cv2.LINE_AA)
# dashed predicted box
p1, p2 = S(fut[0] - w2, fut[1] - h2), S(fut[0] + w2, fut[1] + h2)
for (ax, ay), (bx, by) in [((p1[0], p1[1]), (p2[0], p1[1])), ((p2[0], p1[1]), (p2[0], p2[1])),
                           ((p2[0], p2[1]), (p1[0], p2[1])), ((p1[0], p2[1]), (p1[0], p1[1]))]:
    L = int(np.hypot(bx - ax, by - ay))
    for s0 in range(0, L, 24):
        s1 = min(s0 + 13, L)
        cv2.line(k, (int(ax + (bx - ax) * s0 / L), int(ay + (by - ay) * s0 / L)),
                 (int(ax + (bx - ax) * s1 / L), int(ay + (by - ay) * s1 / L)), HOT, 5, cv2.LINE_AA)
cv2.arrowedLine(k, S(cur[0], cur[1]), S(fut[0], fut[1]), HOT, 7, cv2.LINE_AA, tipLength=0.25)
save("step3_kalman.png", k)

# ---- 4. ReID: same drone at 6 different times ----
frames = [1, 150, 300, 450, 600, 750]
frames = [f if f in gt else min(gt, key=lambda g: abs(g - f)) for f in frames]
CELL, PAD = 300, 24
canvas = np.full((OUT_H, OUT_W, 3), (22, 20, 18), np.uint8)
gx = (OUT_W - 3 * CELL - 2 * PAD) // 2
gy = (OUT_H - 2 * CELL - PAD) // 2
for n, f in enumerate(frames):
    im = cv2.imread(os.path.join(a.imgs, f"{f - 1:05d}.jpg"))
    cx_, cy_, ww, hh = gt[f]
    half = 7                                        # 14x14 px patch around the box (box is ~5x5)
    patch = im[int(round(cy_)) - half:int(round(cy_)) + half, int(round(cx_)) - half:int(round(cx_)) + half]
    patch = cv2.resize(patch, (CELL, CELL), interpolation=cv2.INTER_NEAREST)
    r, c = divmod(n, 3)
    X, Y = gx + c * (CELL + PAD), gy + r * (CELL + PAD)
    canvas[Y:Y + CELL, X:X + CELL] = patch
    cv2.rectangle(canvas, (X, Y), (X + CELL - 1, Y + CELL - 1), HOT, 3)
print("ReID crops of GT id 17 at GT frames", frames)
save("step4_reid.png", canvas)

# ---- 5. full tracker output (IDs) ----
save("step5_tracks.png", crop_up(cv2.imread(a.tracked)))
