# Runs the whole study, one job at a time (resumable: finished seeds are skipped).
# CPU threads are capped inside the package (GNNSPAM_THREADS, default 8).
$ErrorActionPreference = "Stop"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
Set-Location $PSScriptRoot

& $py scripts\00_download.py
& $py scripts\01_prepare.py

foreach ($s in 0..4) { & $py scripts\02_run_seed.py --dataset enron --seed $s }
foreach ($s in 0..4) { & $py scripts\02_run_seed.py --dataset spamassassin --seed $s }
foreach ($r in 0.01, 0.2) { foreach ($s in 0..2) {
    & $py scripts\02_run_seed.py --dataset enron --seed $s --rate $r --no-attack } }

& $py scripts\03_experiments.py --dataset enron
& $py scripts\03_experiments.py --dataset spamassassin
& $py scripts\04_make_report.py
