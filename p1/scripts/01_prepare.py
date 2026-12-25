"""Clean both corpora into data/processed/*.parquet."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import data

if __name__ == "__main__":
    data.prepare_enron()
    data.prepare_spamassassin()
    data.prepare_ceas08()
    data.prepare_ephishllm()
