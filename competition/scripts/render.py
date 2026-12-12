"""Shared drawing / IO helpers for the seminar videos (full-length videos and the hook)."""
import os, subprocess
import numpy as np
import cv2
import pandas as pd
import imageio_ffmpeg

FONT = cv2.FONT_HERSHEY_DUPLEX
GT_GREEN = (0, 220, 0)

# Bright, distinct colours (BGR). Pure greens are left out so tracks never look like ground truth.
PALETTE = [(255, 80, 40), (0, 140, 255), (255, 0, 200), (0, 230, 255), (255, 200, 0), (60, 60, 255),
           (200, 120, 255), (255, 255, 0), (0, 90, 255), (180, 0, 255), (255, 140, 140), (0, 200, 255),
           (140, 80, 255), (255, 60, 140), (80, 180, 255), (230, 230, 230)]


def color_for(tid):
    return PALETTE[(int(tid) * 7) % len(PALETTE)]


def load_mot(path, max_frame=None):
    """MOT txt -> {frame: [(id, x, y, w, h), ...]}"""
    out = {}
    if not os.path.exists(path):
        return out
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    for r in d:
        f = int(r[0])
        if max_frame and f > max_frame:
            continue
        out.setdefault(f, []).append((int(r[1]), *r[2:6]))
    return out


def load_events(csv):
    """motmetrics events -> per-frame matched-GT count and list of track ids that just switched."""
    ev = pd.read_csv(csv)
    matched = ev[ev.Type.isin(["MATCH", "SWITCH"])].groupby("FrameId").size().to_dict()
    sw = ev[ev.Type == "SWITCH"]
    switches = {}
    for f, hid in zip(sw.FrameId, sw.HId):
        switches.setdefault(int(f), []).append(int(float(hid)))
    return matched, switches


def text(img, s, org, scale, color=(255, 255, 255), thick=2, outline=None):
    """Text with a dark outline so it stays readable on any background / projector."""
    outline = outline if outline is not None else thick + 3
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), outline, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def text_size(s, scale, thick):
    return cv2.getTextSize(s, FONT, scale, thick)[0]


def draw_box(img, x, y, w, h, color, thick, pad=0):
    x0, y0 = int(round(x - pad)), int(round(y - pad))
    x1, y1 = int(round(x + w + pad)), int(round(y + h + pad))
    cv2.rectangle(img, (x0, y0), (x1, y1), color, thick, cv2.LINE_AA)
    return x0, y0, x1, y1


def draw_tracks(img, tracks, sx, sy, ox=0, oy=0, thick=3, fscale=0.9, fthick=2, pad=4, flash=()):
    """Draw track boxes + big ID numbers. (sx, sy, ox, oy) map original pixel coords to img coords.
    `flash` = track ids whose ID just switched -> drawn with a red pulse ring."""
    H, W = img.shape[:2]
    for tid, x, y, w, h in tracks:
        X, Y, Wd, Hd = (x - ox) * sx, (y - oy) * sy, w * sx, h * sy
        if X + Wd < -20 or Y + Hd < -20 or X > W + 20 or Y > H + 20:
            continue
        c = color_for(tid)
        x0, y0, x1, y1 = draw_box(img, X, Y, Wd, Hd, c, thick, pad)
        if tid in flash:
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            r = int(max(x1 - x0, y1 - y0) * 0.9) + 12
            cv2.circle(img, (cx, cy), r, (0, 0, 255), thick + 2, cv2.LINE_AA)
        s = str(tid)
        tw, th = text_size(s, fscale, fthick)
        tx = min(max(x0, 2), W - tw - 2)
        ty = y0 - 6 if y0 - 6 - th > 0 else y1 + th + 6
        text(img, s, (tx, ty), fscale, c, fthick)


def draw_gt(img, gts, sx, sy, ox=0, oy=0, thick=2, pad=7):
    for gid, x, y, w, h in gts:
        draw_box(img, (x - ox) * sx, (y - oy) * sy, w * sx, h * sy, GT_GREEN, thick, pad)


class H264Writer:
    """Pipe BGR frames into ffmpeg -> H.264 mp4 (plays in PowerPoint / browsers, unlike OpenCV's mp4v)."""

    def __init__(self, path, w, h, fps):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.w, self.h = w, h

    def write(self, frame):
        assert frame.shape[:2] == (self.h, self.w), frame.shape
        self.p.stdin.write(np.ascontiguousarray(frame).tobytes())

    def close(self):
        self.p.stdin.close()
        self.p.wait()
