# Tell Me Who Your Friends Are

Counting and bounding mail injection in graph–transformer spam filters.

EEE 486/586 term project, Bilkent University, Fall 2026. Group 7: Umut Çağın Özcan and Berkay Ataman.

This repository holds code only. Data, models and result files are not stored here; the steps below download the data and produce the results.

## What the code does

The filter gives every email two scores and mixes them.

- **Encoder score `p`.** A transformer encoder (DistilRoBERTa or RoBERTa), fine-tuned on the labeled emails, reads the email's own text.
- **Graph score `g`.** The `k` most similar emails vote, where similarity is the cosine of TF-IDF vectors. A labeled neighbour votes its label; an unlabeled neighbour votes its encoder score.

The final score is `s = (1 − λ)·p + λ·g`, and the email is spam if `s ≥ τ`. In the main pipeline the graph side is a one-step vote: there is no trained graph layer, only an aggregation rule (mean, trimmed mean, median and others, and our anchored + capped rule). The attack adds unlabeled emails that become neighbours of a target spam. In the code these injected emails are also called decoys.

There are two pipelines. Each one is run from inside its own folder.

| Folder | Role | Corpora | Encoder |
|---|---|---|---|
| `p1/` | Main results | Enron-Spam, SpamAssassin, CEAS-08, E-PhishLLM | `distilroberta-base`, `roberta-base` |
| `p2/` | Independent re-run of the count law test, and the test with a trained GCN | Enron-Spam | `roberta-base` |

## Pipeline P1 (`p1/`)

Written for Windows PowerShell and an NVIDIA GPU. Libraries: PyTorch, Transformers, scikit-learn, SciPy, NumPy, pandas, PyArrow, Matplotlib, PyYAML, tqdm and pytest (`p1/requirements.txt`).

**1. Environment**

```powershell
cd p1
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

**2. Data.** `scripts\00_download.py` downloads the four corpora into `data/raw/`:

- Enron-Spam: Hugging Face dataset `SetFit/enron_spam`
- SpamAssassin: the public corpus archives at `spamassassin.apache.org/old/publiccorpus/`
- CEAS-08: `CEAS_08.csv` from Zenodo record 8339691
- E-PhishLLM: `ephishLLM.json` from the GitHub repository `pajola/e-phishGen`

**3. Cleaning.** `scripts\01_prepare.py` writes the cleaned corpora to `data/processed/*.parquet`. For CEAS-08 and E-PhishLLM it also removes near-duplicate emails, and for E-PhishLLM the generator placeholders such as `<<link>>`.

**4. Encoder runs (GPU).** One run per corpus and seed:

```powershell
.\.venv\Scripts\python.exe scripts\02_run_seed.py --dataset enron --seed 0
```

It fine-tunes the encoder on the labeled emails, encodes the emails of the graph, writes the injected emails and encodes them. The encoder weights are downloaded from Hugging Face on first use. Outputs are cached in `artifacts/`. Useful options: `--encoder roberta-base`, `--rate` for another label rate, `--reverse` for the ham-to-spam attack, `--no-attack`.

**5. Experiments on the cached outputs.**

| Script | What it does |
|---|---|
| `03_experiments.py --dataset <name>` | Clean accuracy, attack, voting rules, count law, our rule, trained graph models and ablations; writes `results/*.csv` |
| `05_generalize.py --dataset <name>` | Count law, order of the rules and the bound, per corpus and encoder |
| `06_labels.py` | Labeled neighbours against all neighbours, by number of labels |
| `07_verdicts.py` | Scores the hypotheses listed in `HYPOTHESES.md` |
| `04_make_report.py` | Figures and tables from the result files |

**6. Everything in one go.** `.\run_all.ps1` runs steps 2 to 5 for Enron-Spam and SpamAssassin with five seeds. `.\run_generalize.ps1` then runs all four corpora, both attack directions, the second encoder and the hypothesis verdicts. Both skip runs that are already finished.

The settings of each corpus are in `p1/configs/*.yaml` (for example `k = 10`, `λ = 0.7`, `τ = 0.5`, 5% labels, seeds 0 to 4).

## Pipeline P2 (`p2/`)

Written for an Apple-silicon Mac (PyTorch `mps` device; `06_encoder.py --device` changes it). Libraries: PyTorch, Transformers, Tokenizers, scikit-learn, NumPy and pandas (`p2/requirements.txt`).

**1. Environment.** `cd p2`, then `pip install -r requirements.txt`.

**2. Data.** Put the Enron-Spam file `enron_spam_data.csv` (GitHub repository `MWiechmann/enron_spam_data`) at `data/raw/enron_spam_data.csv`.

**3. Model.** Put the Hugging Face `roberta-base` files in `models/roberta-base/`.

**4. Run the scripts in order**, from inside `p2/`:

| Script | What it does |
|---|---|
| `scripts/01_dedupe.py` | Joins subject and message; keeps the first copy of each text |
| `scripts/02_drop_short.py` | Drops empty emails and emails shorter than 5 words |
| `scripts/03_truncate.py` | Keeps the first 510 tokens of each email |
| `scripts/04_split.py` | Seed 0: 20% target batch, 2,000 validation emails, 2,000 ham carriers, the rest is the archive; label masks for 5%, 20% and 100% |
| `scripts/05_graph.py` | TF-IDF on the archive; 25 nearest neighbours by cosine similarity |
| `scripts/06_encoder.py --mask labeled_05` | Fine-tunes `roberta-base` on the labeled emails |
| `scripts/07_filter.py --mask labeled_05` | The vote filter: encoder score mixed with the neighbours' vote |
| `scripts/08_oracle.py` | Count law test with ideal injected votes |
| `scripts/09_decoy.py --phase gen`, then `--phase analyze` | Writes the injected emails as text and measures the flipped decisions |
| `scripts/10_nodup_graph.py` | The same graph without near-duplicate neighbours |
| `scripts/11_gcn.py --seed 0` (also 1 and 2) | Trains a GCN on the same graph |
| `scripts/12_gcn_decoy.py --phase gain`, `decoy`, `g4` | The GCN mixed with the encoder: clean gain, injected emails, count law |
| `scripts/13_fresh_decoys.py`, `14_gcn_fresh.py`, `15_g4_own_oracle.py` | Confirmation run on new targets and new injected emails |
| `scripts/16_paths_train.py --net NN2 --seed 0` (nets `FX`, `XN`, `TXX2`, `NN2`; seeds 0 to 2) | Trains a two-layer graph network on one GRTE-style path (email-email, email-word and word-word graphs) on top of the frozen encoder |
| `scripts/17_paths_attack.py --net NN2 --seed 0` | Injects the written emails into a path model and records the score after each one |
| `scripts/18_paths_clean.py` | Accuracy without attack for every path, against the encoder, Naive Bayes and logistic regression |
| `scripts/19_paths_tables.py` | Builds the result tables of the path experiments |

`p2/README.md` describes the file formats and the first five steps in detail.

## Authors

- `p1/` was written by Berkay Ataman.
- `p2/` was written by Umut Çağın Özcan.

The code was developed in a private repository. This public copy starts from a single commit, so its commit history does not show who wrote what.

---

*This README was written with the help of an AI assistant.*
