# Data Sensitivity of GNN-Transformer Text Classifiers, and a Bounded Design

Everything (environment, caches, data, results) lives in this folder.

```
configs/            dataset settings (seeds, label rates, k, attack budget)
src/gnnspam/        library: data, encoder, graph, aggregators, attack, law, certify, models
scripts/            00 download · 01 prepare · 02 run one seed (GPU) · 03 experiments · 04 report
tests/              unit tests (aggregators, law vs brute force, certificate soundness)
artifacts/          cached encoder outputs, graphs and injected mails per seed
results/            CSV results, tables.md, GPU time log
figures/            PNG figures
```

## Reproduce

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
.\run_all.ps1
```

`run_all.ps1` runs one job at a time and skips seeds that are already finished.

## Resource limits

* CPU threads are capped at 8 (set `GNNSPAM_THREADS` to change) and every process runs at
  below-normal priority; similarity search and aggregation run on the GPU.
* GPU: `distilroberta-base`, fp16, 256 tokens. Time spent on the GPU is logged to
  `results/gpu_time_log.jsonl`.

## Generalization to CEAS-08 and E-PhishLLM

`HYPOTHESES.md` holds the predictions and success criteria, written before the runs.
`run_generalize.ps1` runs everything after `00_download.py` and `01_prepare.py`:

* `05_generalize.py`: law, order and bound per corpus and encoder, in both attack directions
* `06_labels.py`: labeled neighbours against all neighbours, by number of labels
* `07_verdicts.py`: scores the hypotheses, writes `results/gen_verdicts.md`
