# Builds the Codabench submission zip from the run_test_c640.ps1 results.
# Zip layout: the 98 <seq>.txt files directly at the zip root (no folder inside).
# Line format (from predict_track3.py): frame,id,x,y,w,h,1,1,1  (frame 1-based, x,y = top-left, pixels)
param(
    [string]$Results = 'C:\uav_test\results\c640_noreid',
    [string]$Images  = 'C:\uav_test\MultiUAV_Test\Test_imgs',
    [string]$Zip     = 'F:\seminar\code\BoT-SORT\submit\LTS-P_c640_noreid.zip'
)
$ErrorActionPreference = 'Stop'
$seqs = Get-ChildItem $Images -Directory | Sort-Object Name
$bad = @()
foreach ($s in $seqs) {
    $f = Join-Path $Results "$($s.Name).txt"
    if (-not (Test-Path $f)) { $bad += "$($s.Name): result missing"; continue }
    $nFrames = (Get-ChildItem $s.FullName -Filter *.jpg).Count
    $lines = Get-Content $f
    $i = 0
    foreach ($l in $lines) {
        $i++; $v = $l -split ','
        if ($v.Count -ne 9) { $bad += "$($s.Name) line ${i}: $($v.Count) fields"; break }
        $fr = [int]$v[0]
        if ($fr -lt 1 -or $fr -gt $nFrames) { $bad += "$($s.Name) line ${i}: frame $fr outside 1..$nFrames"; break }
    }
    $nOut = ($lines | ForEach-Object { ($_ -split ',')[0] } | Sort-Object -Unique).Count
    "{0,-12} frames={1,4}  frames_with_boxes={2,4}  boxes={3,6}" -f $s.Name, $nFrames, $nOut, $lines.Count
}
if ($bad) { "PROBLEMS:"; $bad; throw "validation failed - zip not built" }

if (Test-Path $Zip) { Remove-Item $Zip }
$files = $seqs | ForEach-Object { Join-Path $Results "$($_.Name).txt" }
Compress-Archive -Path $files -DestinationPath $Zip    # files land at the zip root
Add-Type -AssemblyName System.IO.Compression.FileSystem
$a = [IO.Compression.ZipFile]::OpenRead($Zip); $n = $a.Entries.Count; $nested = ($a.Entries | Where-Object FullName -match '[/\\]').Count; $a.Dispose()
"ZIP: $Zip  entries=$n  nested=$nested  size=$([math]::Round((Get-Item $Zip).Length/1MB,2)) MB"
