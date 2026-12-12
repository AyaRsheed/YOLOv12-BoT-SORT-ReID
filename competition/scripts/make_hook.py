"""Side-by-side hook video: Simple tracker (left) vs Strong Baseline (right), same frames, synced.

Each panel = label bar + zoomed crop (where the difference happens) + full-frame overview inset
+ live counters ("Drones tracked", "ID switches"). Counters come from the motmetrics event files,
so they are exactly the evaluation's matches and ID switches.

usage: python make_hook.py --imgs DIR --gt GT.txt --resA A.txt --evA A.csv --resB B.txt --evB B.csv
          --start 1 --end 300 --crop-x 200 --crop-y 150 --zoom 4 --slow 2 --out hook.mp4
"""
import argparse, os
import cv2
import numpy as np
from render import load_mot, load_events, draw_tracks, text, text_size, H264Writer, color_for

ap = argparse.ArgumentParser()
for k in ("imgs", "gt", "resA", "evA", "resB", "evB", "out"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--start", type=int, required=True)   # first MOT frame (1-based)
ap.add_argument("--end", type=int, required=True)     # last MOT frame (inclusive)
ap.add_argument("--crop-x", type=float, required=True)  # crop top-left in original pixels
ap.add_argument("--crop-y", type=float, required=True)
ap.add_argument("--zoom", type=float, default=4.0)
ap.add_argument("--slow", type=int, default=2)        # each source frame shown `slow` times (2 = half speed)
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--caption", default="Can you track a swarm of drones only a few pixels big?")
ap.add_argument("--caption-sec", type=float, default=2.0)
ap.add_argument("--hold-sec", type=float, default=1.0)
a = ap.parse_args()

W, H = 1920, 1080
PW = W // 2                 # panel width
BAR = 70                    # label bar height
VH = H - BAR                # zoom view height
Z = a.zoom
CW, CH = PW / Z, VH / Z     # crop size in original pixels
FLASH = 15                  # a switch ring stays visible for 15 source frames

files = sorted(f for f in os.listdir(a.imgs) if f.endswith(".jpg"))
gt = load_mot(a.gt)
sides = []
for res, ev, label in ((a.resA, a.evA, "Simple tracker"), (a.resB, a.evB, "Strong Baseline")):
    matched, switches = load_events(ev)
    sides.append(dict(res=load_mot(res), matched=matched, switches=switches, label=label, cum=0, flash={}))

h0, w0 = cv2.imread(os.path.join(a.imgs, files[0])).shape[:2]
cx0 = int(np.clip(a.crop_x, 0, w0 - CW)); cy0 = int(np.clip(a.crop_y, 0, h0 - CH))
print(f"crop: x={cx0} y={cy0} w={CW:.0f} h={CH:.0f} (orig px), zoom x{Z}")

# overview inset (full frame, small) in the top-right corner of each zoom view
OW = 270; OH = int(OW * h0 / w0); OM = 16


def panel(img, f, side):
    """Build one 960x1080 panel for MOT frame f."""
    p = np.zeros((H, PW, 3), np.uint8)
    # --- zoomed view
    M = np.float32([[Z, 0, -cx0 * Z], [0, Z, -cy0 * Z]])
    view = cv2.warpAffine(img, M, (PW, VH), flags=cv2.INTER_CUBIC)
    for t in [t for t, v in side["flash"].items() if v <= 0]:
        del side["flash"][t]
    draw_tracks(view, side["res"].get(f, []), Z, Z, cx0, cy0, thick=3, fscale=1.05, fthick=3, pad=7,
                flash=set(side["flash"]))
    # --- overview inset
    ov = cv2.resize(img, (OW, OH), interpolation=cv2.INTER_AREA)
    s = OW / w0
    for tid, x, y, w, h in side["res"].get(f, []):
        cv2.rectangle(ov, (int(x * s) - 1, int(y * s) - 1), (int((x + w) * s) + 1, int((y + h) * s) + 1),
                      color_for(tid), 1)
    cv2.rectangle(ov, (int(cx0 * s), int(cy0 * s)), (int((cx0 + CW) * s), int((cy0 + CH) * s)), (0, 255, 255), 2)
    ox, oy = PW - OW - OM, VH - OH - OM          # bottom-right corner
    view[oy - 3:oy + OH + 3, ox - 3:ox + OW + 3] = (255, 255, 255)
    view[oy:oy + OH, ox:ox + OW] = ov
    # --- counters (top-left, on a dark translucent box)
    n_gt = len(gt.get(f, []))
    l1 = f"Drones tracked: {side['matched'].get(f, 0)}/{n_gt}"
    l2 = f"ID switches: {side['cum']}"
    bw = max(text_size(l1, 1.25, 3)[0], text_size(l2, 1.25, 3)[0]) + 36
    y0 = 14
    roi = view[y0:y0 + 116, 14:14 + bw]
    view[y0:y0 + 116, 14:14 + bw] = (roi * 0.35).astype(np.uint8)
    text(view, l1, (32, y0 + 50), 1.25, (255, 255, 255), 3)
    text(view, l2, (32, y0 + 100), 1.25, (60, 60, 255) if side["cum"] else (255, 255, 255), 3)
    p[BAR:] = view
    # --- label bar
    tw, th = text_size(side["label"], 1.4, 3)
    text(p, side["label"], ((PW - tw) // 2, (BAR + th) // 2), 1.4, (255, 255, 255), 3)
    return p


wr = H264Writer(a.out, W, H, a.fps)
frames_out = 0
first = None
for f in range(a.start, a.end + 1):
    img = cv2.imread(os.path.join(a.imgs, files[f - 1]))  # image index f-1 = MOT frame f
    for sd in sides:
        for k in list(sd["flash"]):
            sd["flash"][k] -= 1
        new = sd["switches"].get(f, []) if f > a.start else []  # counters start at 0 for the segment
        sd["cum"] += len(new)
        for tid in new:
            sd["flash"][tid] = FLASH
    frame = np.hstack([panel(img, f, sides[0]), panel(img, f, sides[1])])
    frame[:, PW - 2:PW + 2] = (255, 255, 255)
    if first is None:
        first = frame.copy()
        # opening caption over the dimmed first frame
        if a.caption and a.caption_sec > 0:
            cap = (first * 0.3).astype(np.uint8)
            words = a.caption.split()
            mid = len(words) // 2 + 1
            lines = [" ".join(words[:mid]), " ".join(words[mid:])]
            for i, ln in enumerate(lines):
                tw, th = text_size(ln, 2.0, 4)
                text(cap, ln, ((W - tw) // 2, H // 2 - 30 + i * 90), 2.0, (255, 255, 255), 4)
            for _ in range(int(a.caption_sec * a.fps)):
                wr.write(cap); frames_out += 1
            for k in range(1, 10):  # short cross-fade into the video
                wr.write(cv2.addWeighted(cap, 1 - k / 10, frame, k / 10, 0)); frames_out += 1
    for _ in range(a.slow):
        wr.write(frame); frames_out += 1
for _ in range(int(a.hold_sec * a.fps)):
    wr.write(frame); frames_out += 1
wr.close()
print(f"saved {a.out}: {frames_out} frames = {frames_out / a.fps:.1f} s")
for sd in sides:
    print(f"  {sd['label']}: ID switches in segment = {sd['cum']}")
