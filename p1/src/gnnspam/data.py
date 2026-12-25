"""Corpus loading / cleaning and per-seed splits."""
import email
import email.policy
import html
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import ROOT

RAW = ROOT / "data" / "raw"
PROC = ROOT / "data" / "processed"

_TAG = re.compile(r"<(script|style)[^>]*>.*?</\1>|<[^>]+>", re.S | re.I)
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    text = html.unescape(_TAG.sub(" ", text or ""))
    return _WS.sub(" ", text).strip()


def prepare_enron() -> pd.DataFrame:
    frames = [pd.read_json(p, lines=True) for p in sorted((RAW / "enron").glob("*.jsonl"))]
    df = pd.concat(frames, ignore_index=True)
    n_raw = len(df)
    subj = df["subject"].fillna("").astype(str).map(clean)
    body = df["message"].fillna("").astype(str).map(clean)
    out = pd.DataFrame({"subject": subj, "text": (subj + ". " + body).str.strip(". "),
                        "label": df["label"].astype(int)})
    return _finish(out, n_raw, "enron")


def _payload(msg) -> str:
    parts = []
    for part in msg.walk():
        if part.get_content_maintype() != "text":
            continue
        try:
            raw = part.get_payload(decode=True) or b""
            cs = part.get_content_charset() or "latin-1"
            try:
                parts.append(raw.decode(cs, errors="replace"))
            except LookupError:
                parts.append(raw.decode("latin-1", errors="replace"))
        except Exception:
            continue
    return "\n".join(parts)


def prepare_spamassassin() -> pd.DataFrame:
    """Read messages straight out of the archives (never extracted to disk)."""
    rows = []
    for arc in sorted((RAW / "spamassassin").glob("*.tar.bz2")):
        label = int("spam" in arc.name)
        with tarfile.open(arc, "r:bz2") as tf:
            for m in tf:
                if not m.isfile() or Path(m.name).name == "cmds":
                    continue
                data = tf.extractfile(m).read()
                msg = email.message_from_bytes(data, policy=email.policy.compat32)
                subj = clean(str(msg.get("Subject", "") or ""))
                body = clean(_payload(msg))
                rows.append({"subject": subj, "text": (subj + ". " + body).strip(". "), "label": label})
    df = pd.DataFrame(rows)
    return _finish(df, len(df), "spamassassin")


_NEAR = re.compile(r"https?://\S+|www\.\S+|\d+|[\W_]+")


def near_key(text: pd.Series) -> pd.Series:
    """Text without case, links, digits and punctuation: equal keys = mass-mailed copies of one mail."""
    return text.str.lower().str.replace(_NEAR, " ", regex=True).str.strip()


def prepare_ceas08() -> pd.DataFrame:
    """CEAS 2008 live spam challenge stream, CSV of Champa et al. (Zenodo 8339691)."""
    df = pd.read_csv(RAW / "ceas08" / "CEAS_08.csv")
    n_raw = len(df)
    subj = df["subject"].fillna("").astype(str).map(clean)
    body = df["body"].fillna("").astype(str).map(clean)
    out = pd.DataFrame({"subject": subj, "text": (subj + ". " + body).str.strip(". "),
                        "label": df["label"].astype(int)})
    return _finish(out, n_raw, "ceas08", near=True)


_SLOT = re.compile(r"<<[^<>]*>>|\[[^\[\]]{1,60}\]")      # generator placeholders: <<link>>, [Your Name]


def prepare_ephishllm() -> pd.DataFrame:
    """E-PhishLLM (Pajola et al. 2025), English part. Placeholders are removed: `<<link>>` occurs only
    in phishing, so keeping it would give the label away."""
    df = pd.read_json(RAW / "ephishllm" / "ephishLLM.json")
    df = df[df["Language"] == "en"]
    n_raw = len(df)
    f = lambda s: clean(_SLOT.sub(" ", str(s or "")))
    subj, body = df["Subject"].map(f), df["Body"].map(f)
    out = pd.DataFrame({"subject": subj, "text": (subj + ". " + body).str.strip(". "),
                        "label": df["type"].astype(int)})
    return _finish(out, n_raw, "ephishllm", near=True)


def _finish(df: pd.DataFrame, n_raw: int, name: str, near: bool = False) -> pd.DataFrame:
    df = df[df["text"].str.len() >= 20]
    if near:
        df = df[~near_key(df["text"]).duplicated()]
    df = df.drop_duplicates("text").reset_index(drop=True)
    PROC.mkdir(parents=True, exist_ok=True)
    df.to_parquet(PROC / f"{name}.parquet")
    print(f"{name}: raw={n_raw} kept={len(df)} spam={int(df.label.sum())} ham={int((1 - df.label).sum())}")
    return df


def load(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROC / f"{name}.parquet")


# split codes
CARRIER, TEST, VAL, TRAIN, UNLAB = 0, 1, 2, 3, 4
SPAM_CARRIER = -2       # spam kept out of the experiment, raw material of the reverse attack


def make_split(labels: np.ndarray, seed: int, rate: float, n_carriers: int,
               test_frac: float, val_frac: float, max_docs: int | None = None,
               n_spam_carriers: int = 0) -> np.ndarray:
    """Per-document split code. Carriers / test / val do not depend on `rate`, and the
    labeled sets are nested (1 % subset of 5 % subset of 20 %). -1 = unused (smoke runs)."""
    rng = np.random.default_rng(1000 + seed)
    n = len(labels)
    perm = rng.permutation(n)
    split = np.full(n, -1, dtype=np.int8)
    if max_docs is not None:
        perm = perm[:max_docs]
    ham = perm[labels[perm] == 0]
    # carriers are drawn at random positions of the permutation, so the remaining order stays unbiased
    carriers = rng.choice(ham, size=min(n_carriers, len(ham) // 2), replace=False)
    split[carriers] = CARRIER
    if n_spam_carriers:
        spam = perm[labels[perm] == 1]
        split[rng.choice(spam, size=min(n_spam_carriers, len(spam) // 2), replace=False)] = SPAM_CARRIER
    rest = perm[(split[perm] != CARRIER) & (split[perm] != SPAM_CARRIER)]
    m = len(rest)
    n_test, n_val = int(round(test_frac * m)), int(round(val_frac * m))
    n_train = max(int(round(rate * m)), 16)
    split[rest[:n_test]] = TEST
    split[rest[n_test:n_test + n_val]] = VAL
    split[rest[n_test + n_val:n_test + n_val + n_train]] = TRAIN
    split[rest[n_test + n_val + n_train:]] = UNLAB
    return split
