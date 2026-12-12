# Codabench "Beyond Strong Baseline (LTS-P)" first submission: option (c).
# Settings = paper's run_track3.sh (MOT_yolov12n.pt, track_buffer 60, agnostic NMS)
# with two CPU-driven changes: --img-size 640 (instead of 1600) and no --with-reid.
# Test frames are 640x512, so 640 is the native resolution (1600 upsamples 2.5x).
#
# Resumable: sequences that already have a result .txt are skipped. Re-run this script
# after an interruption and it continues where it stopped.
$ErrorActionPreference = 'Stop'
$py      = "$env:USERPROFILE\venvs\sb\Scripts\python.exe"
$test    = 'C:\uav_test\MultiUAV_Test'          # Test_imgs\<seq>\*.jpg + TestLabels_FirstFrameOnly\<seq>.txt
$out     = 'C:\uav_test\results\c640_noreid'    # one <seq>.txt per sequence
$src     = 'C:\uav_test\run_src'                # per-run source: junctions to the sequences still to do
$log     = 'C:\uav_test\results\logs'
New-Item -ItemType Directory -Force $out, $log | Out-Null
$prog = "$log\progress.txt"

# Only the sequences that do not have a result yet. A partial file cannot exist:
# predict_track3.py writes each <seq>.txt in one go after the sequence finishes.
$todo = Get-ChildItem "$test\Test_imgs" -Directory | Where-Object { -not (Test-Path "$out\$($_.Name).txt") }
"[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] START  todo=$($todo.Count) sequences" | Add-Content $prog
if ($todo.Count -eq 0) { "nothing to do" | Add-Content $prog; exit 0 }

if (Test-Path $src) { cmd /c rmdir /s /q $src }   # removes junctions only, never their targets
New-Item -ItemType Directory -Force "$src\Test_imgs" | Out-Null
cmd /c mklink /J "$src\TestLabels_FirstFrameOnly" "$test\TestLabels_FirstFrameOnly" | Out-Null
foreach ($d in $todo) { cmd /c mklink /J "$src\Test_imgs\$($d.Name)" $d.FullName | Out-Null }

Set-Location F:\seminar\code\BoT-SORT
$t = Get-Date
& $py tools/predict_track3.py --weights ./yolov12/weights/v1/MOT_yolov12n.pt --source "$src/" `
    --img-size 640 --track_buffer 60 --device cpu --agnostic-nms --hide-labels-name --nosave `
    --project C:/uav_test/results/runs --save_path_answer $out *>> "$log\run.log"
$code = $LASTEXITCODE
$done = (Get-ChildItem $out -Filter *.txt).Count
"[$(Get-Date -f 'yyyy-MM-dd HH:mm:ss')] END exit=$code  $([math]::Round(((Get-Date)-$t).TotalMinutes,1)) min  results=$done/98" | Add-Content $prog
