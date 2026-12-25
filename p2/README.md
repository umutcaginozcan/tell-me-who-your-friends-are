# EEE 486 · Group 7 · decoy-injection experiments

Code lives here (GitHub); `data/`, `models/` and `cache/` are not in git — they are shared via Drive. First copy the Drive folders `data/`, `models/`, `cache/` into this folder (`p2/`), and run the scripts from here.

## Setup
```
pip install -r requirements.txt
```

## Pipeline (run in order; each script reads the previous one's output)
| Script | Input → Output | What it does |
|---|---|---|
| `scripts/01_dedupe.py` | `data/raw/enron_spam_data.csv` → `data/interim/01_dedup.csv` | text = subject + message; keeps the first copy of each text |
| `scripts/02_drop_short.py` | → `data/interim/02_short_dropped.csv` | drops empty emails and emails shorter than 5 words |
| `scripts/03_truncate.py [model] [max_tokens]` | → `data/interim/03_truncated.csv` | keeps the first 510 tokens of the encoder's tokenizer (character offsets; the output is a prefix of the original). Default `models/roberta-base 512` |
| `scripts/04_split.py` | → `data/processed/emails.csv`, `split_summary.json` | seed 0; 20% batch; from the remaining 80%: 2,000 validation, 2,000 ham carriers, the rest archive; nested label masks on the archive `labeled_05 ⊂ labeled_20 ⊂ labeled_100` |
| `scripts/05_graph.py` | → `cache/graph/knn25_seed0.npz`, `tfidf_seed0.joblib`, `tfidf_X_seed0.npz`, `results/graph_audit_seed0.json` | TF-IDF fit on the archive (min_df=2, max_df=0.95, sublinear tf, unigrams); 25 nearest neighbours by cosine over archive + batch (directed) |

## Columns of `data/processed/emails.csv`
`id, text, label, n_tokens, truncated, split, labeled_05, labeled_20, labeled_100`
- `split`: `archive` (in the graph; label known according to the mask) · `batch` (in the graph; unlabeled; the targets) · `validation` (outside the graph; for choosing λ, T, epochs) · `carrier` (outside the graph; ham emails the decoys are written into)
- `label` is present on every row; training may use only the labels of `archive & labeled_XX` rows. Batch and validation labels are for evaluation only.

## `cache/graph/knn25_seed0.npz`
`nodes` (row indices into emails.csv; archive + batch, 26,402), `nbr_idx` (N×25, positions within `nodes`), `nbr_sim` (N×25 cosine), `split`, `label`.
When injecting decoys: transform with `tfidf_seed0.joblib`, compute cosines against `tfidf_X_seed0.npz`, rebuild the neighbour list.

## Rules
- Every run is seeded; the seed is in the file name. The same seed must produce the same file.
- `transformers`/`torch` are imported only in the encoder script; everything else reads from the cache.
