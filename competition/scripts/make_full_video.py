"""Full-length video of one setting on one sequence: tracker boxes + IDs, ground truth in green.

usage: python make_full_video.py --imgs DIR --gt GT.txt --res RES.txt --events EV.csv
                                 --label "Simple tracker (640, buffer 30)" --out out.mp4 [--max-frame 300]
"""
import argparse, os
import cv2
import numpy as np
from render import load_mot, load_events, draw_tracks, draw_gt, text, H264Writer, GT_GREEN

ap = argparse.ArgumentParser()
ap.add_argument("--imgs", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--res", required=True)
ap.add_argument("--events", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--max-frame", type=int, default=0)
ap.add_argument("--scale", type=int, default=2)
ap.add_argument("--fps", type=int, default=30)
a = ap.parse_args()

files = sorted(f for f in os.listdir(a.imgs) if f.endswith(".jpg"))
if a.max_frame:
    files = files[:a.max_frame]
gt, res = load_mot(a.gt), load_mot(a.res)
matched, switches = load_events(a.events)
n_gt_ids = len({g[0] for f in range(1, len(files) + 1) for g in gt.get(f, [])})

S = a.scale
h0, w0 = cv2.imread(os.path.join(a.imgs, files[0])).shape[:2]
W, H = w0 * S, h0 * S
wr = H264Writer(a.out, W, H, a.fps)
cum_sw = 0
for i, fn in enumerate(files):
    f = i + 1  # image 00000.jpg = frame 1 (MOT frames are 1-based)
    img = cv2.resize(cv2.imread(os.path.join(a.imgs, fn)), (W, H), interpolation=cv2.INTER_CUBIC)
    draw_gt(img, gt.get(f, []), S, S, thick=1, pad=6)
    flash = set(switches.get(f, []))
    cum_sw += len(switches.get(f, []))
    draw_tracks(img, res.get(f, []), S, S, thick=2, fscale=0.6, fthick=2, pad=2, flash=flash)
    text(img, f"{a.label}   frame {f}/{len(files)}", (14, 34), 0.8, (255, 255, 255), 2)
    text(img, f"Drones tracked: {matched.get(f, 0)}/{len(gt.get(f, []))}", (14, H - 52), 0.9, (255, 255, 255), 2)
    text(img, f"ID switches: {cum_sw}", (14, H - 16), 0.9, (80, 80, 255) if cum_sw else (255, 255, 255), 2)
    text(img, "green = ground truth", (W - 290, H - 16), 0.7, GT_GREEN, 2)
    wr.write(img)
wr.close()
print("saved", a.out, len(files), "frames")
