"""15-20 s teaser video (Hebrew, RTL) built from real thermal frames of MultiUAV train sequence C_06.

Scenes (1920x1080 @ 30 fps):
  1. raw swarm footage, no boxes                       "כמה רחפנים אתם רואים?"      4 s
  2. continuous zoom into one tiny drone (GT box ~36 px) "זה רחפן. 36 פיקסלים בלבד."  4 s
  3. same frames replayed with YOLOv12+BoT-SORT-ReID boxes and track IDs             5 s
  4. black screen                                       "איך?"                       3 s
Neighbouring scenes cross-fade (0.6 s); the video fades in from / out to black.

usage: python make_teaser.py --imgs DIR --gt GT.txt --tracks TRACKS.txt --out video.mp4
"""
import argparse, os, subprocess
import cv2
import numpy as np
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont, features
from bidi.algorithm import get_display

ap = argparse.ArgumentParser()
ap.add_argument("--imgs", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--tracks", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--font", default=r"C:\Windows\Fonts\arialbd.ttf")
a = ap.parse_args()

W, H, FPS = 1920, 1080, 30
XF = 0.6                      # cross-fade length (s)
SCENES = [4.0, 4.0, 5.0, 3.0]  # nominal scene lengths (s) -> 16 s total
T_START = np.cumsum([0] + SCENES)

files = sorted(f for f in os.listdir(a.imgs) if f.endswith(".jpg"))
frames = [cv2.imread(os.path.join(a.imgs, f)) for f in files]
SH, SW = frames[0].shape[:2]  # 512 x 640


def load_mot(path):
    d = {}
    for line in open(path):
        p = line.strip().split(",")
        if len(p) < 6:
            continue
        f, i = int(float(p[0])), int(float(p[1]))
        d.setdefault(f, []).append((i, *map(float, p[2:6])))
    return d


gt = load_mot(a.gt)          # GT frame 1 == 00000.jpg
trk = load_mot(a.tracks)
trk_off = min(trk)           # tracker numbering may start at 0 or 1 -> map its first frame to 00000.jpg

# ---- 16:9 crop of the 640x512 frame that keeps the whole swarm (from GT of the frames we use) ----
ys = [y + h / 2 for f in range(1, 151) for (_, x, y, w, h) in gt.get(f, [])]
CROP_H = SW * 9 / 16                                   # 360
cy = float(np.clip(np.median(ys), CROP_H / 2, SH - CROP_H / 2))
BASE = (SW / 2, cy, 1.0)                               # (centre x, centre y, zoom) of the full view
S0 = W / SW                                            # 3.0 source px -> screen px at zoom 1


def view(img, cx, cy, z, nearest=0.0):
    """Render source image so that (cx,cy) is at the screen centre, zoomed by z (sub-pixel smooth)."""
    s = S0 * z
    M = np.float32([[s, 0, W / 2 - s * cx], [0, s, H / 2 - s * cy]])
    lin = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if nearest <= 0:
        return lin
    nn = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(lin, 1 - nearest, nn, nearest, 0)


def ease(t):
    t = float(np.clip(t, 0, 1))
    return t * t * (3 - 2 * t)


# ---- Hebrew text (RTL) ----
RAQM = features.check("raqm")


def rtl(s):
    return s if RAQM else get_display(s, base_dir="R")


def draw_text(img, lines, size, alpha, y_center=None, band=True):
    """lines: list of (logical Hebrew string, alpha multiplier). Centered, white with dark band + shadow."""
    if alpha <= 0:
        return img
    font = ImageFont.truetype(a.font, size)
    kw = dict(direction="rtl", language="he") if RAQM else {}
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).convert("RGBA")
    over = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    lh = int(size * 1.35)
    total = lh * len(lines)
    y0 = (H - total - 70 if y_center is None else int(y_center - total / 2))
    if band:
        d.rectangle([0, y0 - 30, W, y0 + total + 25], fill=(0, 0, 0, int(150 * alpha)))
    for k, (s, am) in enumerate(lines):
        if am <= 0:
            continue
        t = rtl(s)
        bb = d.textbbox((0, 0), t, font=font, **kw)
        x = (W - (bb[2] - bb[0])) / 2 - bb[0]
        y = y0 + k * lh + (lh - (bb[3] - bb[1])) / 2 - bb[1]
        A = int(255 * alpha * am)
        d.text((x + 4, y + 4), t, font=font, fill=(0, 0, 0, A), **kw)
        d.text((x, y), t, font=font, fill=(255, 255, 255, A), **kw)
    pil = Image.alpha_composite(pil, over).convert("RGB")
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def fade_in(t, d=0.5):
    return float(np.clip(t / d, 0, 1))


# ---- scene 1+2 footage: frames 0..59 then 60..119 at half speed (each source frame shown twice) ----
def src_idx_12(t_abs):
    return int(np.clip(t_abs * FPS / 2, 0, 119))


# ---- pick the zoom target: a drone in GT whose box is ~6x6 = 36 px around the end of scene 2 ----
ZOOM_END_F = 120          # GT frame (1-based) shown at the end of scene 2 -> image index 119
cands = []
for (i, x, y, w, h) in gt[ZOOM_END_F]:
    cx, cy_ = x + w / 2, y + h / 2
    others = [np.hypot(cx - (x2 + w2 / 2), cy_ - (y2 + h2 / 2)) for (j, x2, y2, w2, h2) in gt[ZOOM_END_F] if j != i]
    iso = min(others) if others else 99
    present = all(any(r[0] == i for r in gt.get(f, [])) for f in range(61, 121))
    if present:
        cands.append((abs(round(w) * round(h) - 36) + abs(w - h), -iso, i, w, h))
cands.sort()
_, _, TARGET, TW, TH = cands[0]
print(f"zoom target: GT id {TARGET}, box {TW:.1f} x {TH:.1f} = {TW * TH:.0f} px "
      f"(rounded {round(TW)} x {round(TH)} = {round(TW) * round(TH)} px)")

# smoothed target centre per GT frame
tc = {}
for f in range(1, 151):
    for (i, x, y, w, h) in gt.get(f, []):
        if i == TARGET:
            tc[f] = (x + w / 2, y + h / 2)
keys = sorted(tc)
raw = np.array([tc[k] for k in keys])
ker = np.ones(9) / 9
sm = np.stack([np.convolve(np.pad(raw[:, j], 4, mode="edge"), ker, "valid") for j in range(2)], 1)
tcs = {k: sm[n] for n, k in enumerate(keys)}

ZMAX = 300 / (S0 * max(TW, TH))     # drone ends up ~300 px wide on screen


# ---- colours for track IDs (bright, paper-Figure-4 style) ----
def color_for(i):
    hsv = np.uint8([[[(i * 47) % 180, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def scene1(t):  # t in scene time
    img = view(frames[src_idx_12(t)], *BASE)
    return draw_text(img, [("כמה רחפנים אתם רואים?", 1)], 92, fade_in(t - 0.3))


def scene2(t):
    T = SCENES[1]
    move = ease(t / (T - 1.0))                       # zoom during the first 3 s, then hold 1 s
    gi = min(src_idx_12(T_START[1] + min(t, T - 1.0)), 119)    # freeze footage once fully zoomed
    c = tcs[gi + 1]
    cx = BASE[0] + (c[0] - BASE[0]) * move
    cy_ = BASE[1] + (c[1] - BASE[1]) * move
    z = np.exp(np.log(ZMAX) * move)                  # exponential zoom = constant perceived speed
    img = view(frames[gi], cx, cy_, z, nearest=float(np.clip((z - 3) / 5, 0, 1)))
    # thin ring around the drone once we are close
    ra = float(np.clip((t - (T - 1.4)) / 0.4, 0, 1))
    if ra > 0:
        ov = img.copy()
        sx = W / 2 + (tc[gi + 1][0] - cx) * S0 * z
        sy = H / 2 + (tc[gi + 1][1] - cy_) * S0 * z
        cv2.circle(ov, (int(sx), int(sy)), int(0.85 * S0 * z * max(TW, TH)), (40, 60, 255), 6, cv2.LINE_AA)
        img = cv2.addWeighted(img, 1 - ra, ov, ra, 0)
    # the scene-1 caption carries over until the cross-fade, then the new one fades in
    return draw_text(img, [("זה רחפן. 36 פיקסלים בלבד.", 1)], 92, fade_in(t - 1.2))


def scene3(t):
    fi = int(np.clip(t * FPS, 0, len(frames) - 1))   # replay at real speed, frames 0..149
    img = view(frames[fi], *BASE)
    s = S0
    ox, oy = W / 2 - s * BASE[0], H / 2 - s * BASE[1]
    ba = fade_in(t - 0.2, 0.6)                        # boxes pop in
    ov = img.copy()
    for (i, x, y, w, h) in trk.get(fi + trk_off, []):
        col = color_for(i)
        x1, y1 = int(ox + s * x) - 3, int(oy + s * y) - 3
        x2, y2 = int(ox + s * (x + w)) + 3, int(oy + s * (y + h)) + 3
        cv2.rectangle(ov, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)
        lab = str(i)
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(ov, (x1 - 1, y1 - th - 8), (x1 + tw + 5, y1), col, -1)
        cv2.putText(ov, lab, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    img = cv2.addWeighted(img, 1 - ba, ov, ba, 0)
    return draw_text(img, [("...והמחשב עוקב אחרי כולם.", 1), ("כל אחד בשמו.", fade_in(t - 2.0))],
                     80, fade_in(t - 0.5))


def scene4(t):
    img = np.zeros((H, W, 3), np.uint8)
    return draw_text(img, [("איך?", 1)], 260, fade_in(t - 0.4, 0.7), y_center=H / 2, band=False)


SCENE_FN = [scene1, scene2, scene3, scene4]
TOTAL = T_START[-1]


def frame_at(t):
    out = None
    for k, fn in enumerate(SCENE_FN):
        a0, a1 = T_START[k], T_START[k + 1]
        lo = a0 - (XF / 2 if k > 0 else 0)
        hi = a1 + (XF / 2 if k < len(SCENE_FN) - 1 else 0)
        if not (lo <= t < hi):
            continue
        w = 1.0
        if k > 0 and t < a0 + XF / 2:
            w = (t - lo) / XF
        if k < len(SCENE_FN) - 1 and t >= a1 - XF / 2:
            w = (hi - t) / XF
        im = fn(max(t - a0, 0.0)).astype(np.float32)
        out = im * w if out is None else out + im * w
    g = min(fade_in(t, 0.6), fade_in(TOTAL - t, 0.6))   # global fade in / out
    return np.clip(out * g, 0, 255).astype(np.uint8)


cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
       "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
       "-pix_fmt", "yuv420p", "-movflags", "+faststart", a.out]
p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
N = int(round(TOTAL * FPS))
for n in range(N):
    fr = frame_at(n / FPS)
    p.stdin.write(fr.tobytes())
    if n in (int(2.5 * FPS), int(7.5 * FPS), int(10.5 * FPS), int(14.5 * FPS)):
        cv2.imwrite(os.path.splitext(a.out)[0] + f"_preview_{n / FPS:.1f}s.jpg", fr)
p.stdin.close()
p.wait()
print(f"wrote {a.out}: {N} frames, {TOTAL:.1f} s, raqm={RAQM}")
