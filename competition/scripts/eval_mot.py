"""Evaluate tracker outputs against ground truth with py-motmetrics (CLEAR-MOT + IDF1).

Same matching rule as the repo's tools/mota.py: a prediction matches a GT box when IoU >= 0.5.

usage:
  python eval_mot.py --gt GT_DIR --res NAME=RESULT_DIR [NAME=RESULT_DIR ...]
                     [--max-frame 300] [--seqs C_06 T_04] [--events-out DIR] [--csv out.csv]

--events-out writes, per setting and sequence, a CSV of per-frame matching events
(MATCH / SWITCH / MISS / FP with GT id and track id). The video scripts read these
so the on-screen counters are exactly the metric's ID switches, not a re-implementation.
"""
import argparse, os
import numpy as np
import pandas as pd
import motmetrics as mm

mm.lap.default_solver = "lap"


def load(path, max_frame):
    d = np.loadtxt(path, delimiter=",", ndmin=2)
    if max_frame:
        d = d[d[:, 0] <= max_frame]
    out = {}
    for row in d:
        out.setdefault(int(row[0]), []).append((int(row[1]), row[2:6]))
    return out


def evaluate(gt_file, res_file, max_frame):
    gt, res = load(gt_file, max_frame), load(res_file, max_frame)
    acc = mm.MOTAccumulator(auto_id=False)
    frames = sorted(gt) if not max_frame else [f for f in sorted(gt) if f <= max_frame]
    for f in frames:
        g = gt.get(f, []); r = res.get(f, [])
        gids = [x[0] for x in g]; rids = [x[0] for x in r]
        gb = np.array([x[1] for x in g]).reshape(-1, 4); rb = np.array([x[1] for x in r]).reshape(-1, 4)
        dist = mm.distances.iou_matrix(gb, rb, max_iou=0.5)  # 1-IoU, NaN when IoU < 0.5
        acc.update(gids, rids, dist, frameid=f)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--res", nargs="+", required=True)
    ap.add_argument("--seqs", nargs="*")
    ap.add_argument("--max-frame", type=int, default=0)
    ap.add_argument("--events-out")
    ap.add_argument("--csv")
    a = ap.parse_args()

    mh = mm.metrics.create()
    metrics = ["mota", "idf1", "num_switches", "num_false_positives", "num_misses",
               "recall", "precision", "num_objects", "num_unique_objects", "mostly_tracked", "mostly_lost"]
    rows = []
    for spec in a.res:
        name, rdir = spec.split("=", 1)
        seqs = a.seqs or sorted(os.path.splitext(f)[0] for f in os.listdir(rdir) if f.endswith(".txt"))
        accs = []
        for s in seqs:
            acc = evaluate(os.path.join(a.gt, s + ".txt"), os.path.join(rdir, s + ".txt"), a.max_frame)
            accs.append(acc)
            if a.events_out:
                os.makedirs(a.events_out, exist_ok=True)
                acc.mot_events.reset_index().to_csv(os.path.join(a.events_out, f"{name}__{s}.csv"), index=False)
        summ = mh.compute_many(accs, names=seqs, metrics=metrics, generate_overall=True)
        summ.insert(0, "setting", name)
        rows.append(summ)
    df = pd.concat(rows)
    df.index.name = "sequence"
    show = df.copy()
    for c in ("mota", "idf1", "recall", "precision"):
        show[c] = (100 * show[c]).round(1)
    show = show.rename(columns={"mota": "MOTA%", "idf1": "IDF1%", "num_switches": "IDSW",
                                "num_false_positives": "FP", "num_misses": "FN", "recall": "Rcll%",
                                "precision": "Prcn%", "num_objects": "GT_boxes", "num_unique_objects": "GT_ids",
                                "mostly_tracked": "MT", "mostly_lost": "ML"})
    pd.set_option("display.width", 200)
    print(show.to_string())
    if a.csv:
        show.to_csv(a.csv)


if __name__ == "__main__":
    main()
