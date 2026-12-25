# Generalization study (see HYPOTHESES.md): one GPU job at a time, finished runs are skipped.
$ErrorActionPreference = "Continue"
$py = "$PSScriptRoot\.venv\Scripts\python.exe"
Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force logs | Out-Null
function Run($log, [string[]]$a) { & $py scripts\02_run_seed.py @a --no-gt *>> "logs\$log.log" }

# main runs, both attack directions
foreach ($d in "ephishllm", "ceas08") { foreach ($s in 0..4) { Run "gen_$d" "--dataset",$d,"--seed",$s,"--reverse" } }
# Enron and SpamAssassin with the November splits (no spam carriers, so no reverse attack)
foreach ($d in "spamassassin", "enron") { foreach ($s in 0..4) { Run "gen_$d" "--dataset",$d,"--seed",$s } }
foreach ($r in 0.01, 0.2) { foreach ($s in 0..2) { Run "gen_labels" "--dataset","enron","--seed",$s,"--rate",$r,"--no-attack" } }
# label-count runs, clean accuracy only
foreach ($r in 0.025, 0.1, 0.2) { foreach ($s in 0..2) { Run "gen_labels" "--dataset","spamassassin","--seed",$s,"--rate",$r,"--no-attack" } }
foreach ($r in 0.01, 0.2) { foreach ($s in 0..2) { Run "gen_labels" "--dataset","ephishllm","--seed",$s,"--rate",$r,"--no-attack" } }
foreach ($s in 0..2) { Run "gen_labels" "--dataset","ceas08","--seed",$s,"--rate","0.01","--no-attack" }
# second encoder
foreach ($d in "ephishllm", "ceas08") { foreach ($s in 0..4) { Run "gen_roberta" "--dataset",$d,"--seed",$s,"--encoder","roberta-base" } }

# analysis: light on the GPU
foreach ($d in "enron", "spamassassin", "ceas08", "ephishllm") { & $py scripts\05_generalize.py --dataset $d }
foreach ($d in "enron", "spamassassin") { & $py scripts\03_experiments.py --dataset $d --out-tag _current }
foreach ($d in "ephishllm", "ceas08") { & $py scripts\05_generalize.py --dataset $d --encoder roberta-base }
& $py scripts\06_labels.py
& $py scripts\07_verdicts.py
