"""Download the two public corpora into data/raw/ (nothing is executed or extracted to disk)."""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import gnnspam  # noqa: F401  (cache redirection + CPU guard)

RAW = ROOT / "data" / "raw"
SA_BASE = "https://spamassassin.apache.org/old/publiccorpus/"
SA_FILES = ["20030228_easy_ham.tar.bz2", "20030228_easy_ham_2.tar.bz2", "20030228_hard_ham.tar.bz2",
            "20030228_spam.tar.bz2", "20050311_spam_2.tar.bz2"]


def fetch(url: str, dest: Path):
    if dest.exists() and dest.stat().st_size > 0:
        print("have", dest.name)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    print("got ", dest.name, dest.stat().st_size // 1024, "KB")


def enron():
    from huggingface_hub import list_repo_files, hf_hub_download
    out = RAW / "enron"
    out.mkdir(parents=True, exist_ok=True)
    files = [f for f in list_repo_files("SetFit/enron_spam", repo_type="dataset")
             if f.endswith((".jsonl", ".csv", ".parquet"))]
    print("enron files:", files)
    for f in files:
        hf_hub_download("SetFit/enron_spam", f, repo_type="dataset", local_dir=out)


def spamassassin():
    for f in SA_FILES:
        fetch(SA_BASE + f, RAW / "spamassassin" / f)


def ceas08():
    fetch("https://zenodo.org/api/records/8339691/files/CEAS_08.csv/content", RAW / "ceas08" / "CEAS_08.csv")


def ephishllm():
    base = "https://raw.githubusercontent.com/pajola/e-phishGen/HEAD/"
    for f in ("ephishLLM.json", "LICENSE-DATA", "README.md"):
        fetch(base + f, RAW / "ephishllm" / f)


if __name__ == "__main__":
    enron()
    spamassassin()
    ceas08()
    ephishllm()
