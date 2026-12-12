"""Find where Simple (A) and Strong Baseline (B) differ most, using the motmetrics event files.

For every sequence: per-frame A errors (misses + 10*ID switches) minus B errors, then the best
time window (sliding) and the best crop (where A's errors cluster, in GT pixel coordinates).

usage: python find_hook_segment.py --gt GT_DIR --ev EVENTS_DIR --A NAME_A --B NAME_B --seqs C_06 T_04
                                   [--win 150 300] [--crop-w 240 --crop-h 254]
"""
import argparse, os
import numpy as np
import pandas as pd
from render import load_mot

ap = argparse.ArgumentParser()
ap.add_argument("--gt", required=True)
ap.add_argument("--ev", required=True)
ap.add_argument("--A", required=True)
ap.add_argument("--B", required=True)
ap.add_argument("--seqs", nargs="+", required=True)
ap.add_argument("--win", nargs="+", type=int, default=[150, 225, 300])
ap.add_argument("--crop-w", type=float, default=240)
ap.add_argument("--crop-h", type=float, default=254)
ap.add_argument("--sw-weight", type=float, default=10)
a = ap.parse_args()


def err_points(ev, gt):
    """(frame, x, y, weight) for every miss / switch, located at the GT box centre."""
    pts = []
    for f, t, oid in zip(ev.FrameId, ev.Type, ev.OId):
        if t not in ("MISS", "SWITCH") or pd.isna(oid):
            continue
        for gid, x, y, w, h in gt.get(int(f), []):
            if gid == int(oid):
                pts.append((int(f), x + w / 2, y + h / 2, a.sw_weight if t == "SWITCH" else 1.0))
                break
    return np.array(pts).reshape(-1, 4)


for s in a.seqs:
    gt = load_mot(os.path.join(a.gt, s + ".txt"))
    evA = pd.read_csv(os.path.join(a.ev, f"{a.A}__{s}.csv"))
    evB = pd.read_csv(os.path.join(a.ev, f"{a.B}__{s}.csv"))
    nF = int(max(evA.FrameId.max(), evB.FrameId.max()))
    pA, pB = err_points(evA, gt), err_points(evB, gt)
    per = np.zeros(nF + 2)
    for P, sign in ((pA, 1), (pB, -1)):
        for f, _, _, w in P:
            per[int(f)] += sign * w
    print(f"\n=== {s}: A misses={int((evA.Type=='MISS').sum())} sw={int((evA.Type=='SWITCH').sum())} | "
          f"B misses={int((evB.Type=='MISS').sum())} sw={int((evB.Type=='SWITCH').sum())}")
    for L in a.win:
        if L > nF:
            continue
        cs = np.convolve(per[1:nF + 1], np.ones(L), "valid")
        st = int(np.argmax(cs)) + 1
        en = st + L - 1
        # best crop: grid search over top-left corners
        best = None
        for cx in np.arange(0, 640 - a.crop_w + 1, 16):
            for cy in np.arange(0, 512 - a.crop_h + 1, 16):
                def score(P):
                    m = (P[:, 0] >= st) & (P[:, 0] <= en) & (P[:, 1] >= cx) & (P[:, 1] < cx + a.crop_w) & \
                        (P[:, 2] >= cy) & (P[:, 2] < cy + a.crop_h)
                    return P[m, 3].sum(), int((P[m, 3] == a.sw_weight).sum())
                sa, swa = score(pA); sb, swb = score(pB)
                sc = sa - sb
                if best is None or sc > best[0]:
                    best = (sc, cx, cy, sa, sb, swa, swb)
        ngt = np.mean([len(gt.get(f, [])) for f in range(st, en + 1)])
        print(f"  window {L:3d}: frames {st}-{en}  diff={cs[st-1]:.0f}  avgGT={ngt:.1f}  "
              f"crop x={best[1]:.0f} y={best[2]:.0f}  (A err {best[3]:.0f}, sw {best[5]} | B err {best[4]:.0f}, sw {best[6]})")
