"""Evaluate tracker outputs with TrackEval (HOTA, CLEAR-MOT, Identity) on the first N frames.

TrackEval wants the MOTChallenge folder layout, so this script builds it in --work:
  work/gt/MultiUAV-first<N>/<seq>/gt/gt.txt + seqinfo.ini   (GT cut to frames 1..N)
  work/trackers/MultiUAV-first<N>/<name>/data/<seq>.txt     (results cut to frames 1..N)
then runs the official MotChallenge2DBox evaluator (IoU threshold 0.5 for CLEAR/ID; HOTA averages alpha 0.05..0.95).

usage:
  python eval_trackeval.py --gt GT_DIR --max-frame 100 --work WORK_DIR \
         --res A=RESULT_DIR_A B=RESULT_DIR_B [--seqs C_06 T_04] [--csv out.csv]
"""
import argparse, os, sys
import numpy as np
import pandas as pd

# This TrackEval checkout still uses np.float / np.int / np.bool (removed in NumPy >= 1.24).
# They were plain aliases of the builtins, so restoring them changes no numbers.
for _n, _t in (("float", float), ("int", int), ("bool", bool)):
    if not hasattr(np, _n):
        setattr(np, _n, _t)

sys.path.insert(0, r"F:\seminar\code\TrackEval")
import trackeval  # noqa: E402


def cut(src, dst, max_frame):
    d = np.loadtxt(src, delimiter=",", ndmin=2)
    d = d[d[:, 0] <= max_frame]
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.savetxt(dst, d, delimiter=",", fmt="%g")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--res", nargs="+", required=True)
    ap.add_argument("--seqs", nargs="*", default=["BB1_01", "C_06", "T_04"])
    ap.add_argument("--max-frame", type=int, required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--csv")
    a = ap.parse_args()

    bench = f"MultiUAV-first{a.max_frame}"
    gt_root, tr_root = os.path.join(a.work, "gt"), os.path.join(a.work, "trackers")
    for s in a.seqs:
        cut(os.path.join(a.gt, s + ".txt"), os.path.join(gt_root, bench, s, "gt", "gt.txt"), a.max_frame)
        with open(os.path.join(gt_root, bench, s, "seqinfo.ini"), "w") as f:
            f.write(f"[Sequence]\nname={s}\nseqLength={a.max_frame}\n")
    names = []
    for spec in a.res:
        name, rdir = spec.split("=", 1)
        names.append(name)
        for s in a.seqs:
            cut(os.path.join(rdir, s + ".txt"), os.path.join(tr_root, bench, name, "data", s + ".txt"), a.max_frame)

    ds_cfg = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    # SKIP_SPLIT_FOL: use the folders as given (no BENCHMARK-SPLIT subfolder).
    # DO_PREPROC off: MOT17 distractor-class filtering is for pedestrians; our GT is one class, all visible.
    ds_cfg.update(GT_FOLDER=os.path.join(gt_root, bench), TRACKERS_FOLDER=os.path.join(tr_root, bench),
                  SKIP_SPLIT_FOL=True, TRACKERS_TO_EVAL=names, SEQ_INFO={s: a.max_frame for s in a.seqs},
                  DO_PREPROC=False, PRINT_CONFIG=False)
    ev_cfg = trackeval.Evaluator.get_default_eval_config()
    ev_cfg.update(USE_PARALLEL=False, PRINT_CONFIG=False, PRINT_RESULTS=False, OUTPUT_SUMMARY=False,
                  OUTPUT_DETAILED=False, PLOT_CURVES=False, TIME_PROGRESS=False)
    evaluator = trackeval.Evaluator(ev_cfg)
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"THRESHOLD": 0.5, "PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"THRESHOLD": 0.5, "PRINT_CONFIG": False})]
    res, _ = evaluator.evaluate([trackeval.datasets.MotChallenge2DBox(ds_cfg)], metrics)

    rows = []
    for name in names:
        per = res["MotChallenge2DBox"][name]
        for seq in a.seqs + ["COMBINED_SEQ"]:
            r = per[seq]["pedestrian"]
            rows.append({"setting": name, "sequence": "OVERALL" if seq == "COMBINED_SEQ" else seq,
                         "HOTA": 100 * float(np.mean(r["HOTA"]["HOTA"])),
                         "DetA": 100 * float(np.mean(r["HOTA"]["DetA"])),
                         "AssA": 100 * float(np.mean(r["HOTA"]["AssA"])),
                         "MOTA": 100 * float(r["CLEAR"]["MOTA"]),
                         "IDF1": 100 * float(r["Identity"]["IDF1"]),
                         "IDSW": int(r["CLEAR"]["IDSW"]),
                         "FP": int(r["CLEAR"]["CLR_FP"]), "FN": int(r["CLEAR"]["CLR_FN"]),
                         "GT_dets": int(r["CLEAR"]["CLR_TP"] + r["CLEAR"]["CLR_FN"])})
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(df.round(2).to_string(index=False))
    if a.csv:
        df.round(2).to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
