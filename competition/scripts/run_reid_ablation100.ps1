# ReID ablation on the first 100 frames of BB1_01, C_06, T_04.
# A = paper's final setup (run_track3.sh): MOT_yolov12n.pt, img 1600, track_buffer 60, agnostic NMS, ReID SBS-S50
# B = identical, only --with-reid removed.
# Only deviation from the paper's script: --device cpu (this machine has no GPU).
Set-Location F:\seminar\code\BoT-SORT
$py  = "$env:USERPROFILE\venvs\sb\Scripts\python.exe"
$src = "../data/MOT/track3_eval/first100/"
$log = "submit\track3_eval\logs"
New-Item -ItemType Directory -Force $log | Out-Null
$prog = "$log\progress100.txt"
$common = @("tools/predict_track3.py", "--weights", "./yolov12/weights/v1/MOT_yolov12n.pt", "--source", $src,
            "--img-size", "1600", "--track_buffer", "60", "--device", "cpu", "--agnostic-nms",
            "--hide-labels-name", "--nosave")
$runs = [ordered]@{
    "exp100_B_noreid" = @()
    "exp100_A_reid"   = @("--with-reid", "--fast-reid-config", "logs/sbs_S50/config.yaml",
                          "--fast-reid-weights", "logs/sbs_S50/model_0016.pth")
}
foreach ($name in $runs.Keys) {
    $t = Get-Date; "[$($t.ToString('HH:mm:ss'))] START $name" | Add-Content $prog
    & $py @common @($runs[$name]) --project "runs/track3_eval/$name" --save_path_answer "./submit/track3_eval/$name" *> "$log\$name.log"
    $m = [math]::Round(((Get-Date) - $t).TotalMinutes, 1)
    "[$((Get-Date).ToString('HH:mm:ss'))] END $name exit=$LASTEXITCODE  $m min" | Add-Content $prog
}
"ALL DONE" | Add-Content $prog
