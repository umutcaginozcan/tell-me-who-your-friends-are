import sys
import pandas as pd

MODEL_NAME = sys.argv[1] if len(sys.argv) > 1 else "models/roberta-base"
MAX_TOKENS = int(sys.argv[2]) if len(sys.argv) > 2 else 512
N_SPECIAL = 2
budget = MAX_TOKENS - N_SPECIAL


def load_encoder(name):
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name, use_fast=True)
        bt = tok.backend_tokenizer
        print(f"tokenizer: HF {name}")
        return lambda texts: [(len(e.ids), e.offsets) for e in bt.encode_batch(texts, add_special_tokens=False)]
    except Exception as err:
        if "roberta" not in name.lower():
            raise SystemExit(f"{name} requires access to the HF hub: {err}")
        from tokenizers import ByteLevelBPETokenizer
        bpe = ByteLevelBPETokenizer("models/gpt2-bpe/encoder.json", "models/gpt2-bpe/vocab.bpe")
        print(f"tokenizer: local GPT-2 BPE (= {name} segmentation), vocab {bpe.get_vocab_size()}")
        return lambda texts: [(len(e.ids), e.offsets) for e in bpe.encode_batch(texts)]


encode = load_encoder(MODEL_NAME)
df = pd.read_csv("data/interim/02_short_dropped.csv", keep_default_na=False)
texts = df["text"].tolist()
n_words_orig = df["text"].str.split().str.len().sum()

n_tokens, out, truncated = [], [], []
for text, (n, offs) in zip(texts, encode(texts)):
    n_tokens.append(n)
    if n > budget:
        end_char = offs[budget - 1][1]
        out.append(text[:end_char].rstrip())
        truncated.append(True)
    else:
        out.append(text)
        truncated.append(False)

df["n_tokens"] = n_tokens
df["truncated"] = truncated
df["text"] = out
df.to_csv("data/interim/03_truncated.csv", index=False)

s = pd.Series(n_tokens)
print(f"model={MODEL_NAME} max_tokens={MAX_TOKENS} budget={budget}")
print(f"tokens/email: median {int(s.median())}, p90 {int(s.quantile(.9))}, max {int(s.max())}; tokens/word ≈ {s.sum()/n_words_orig:.2f}")
print(f"{len(df)} emails => {sum(truncated)} truncated ({100*sum(truncated)/len(df):.1f}%) => {len(df)} remaining")
print("truncated:", df[df.truncated]["label"].value_counts().to_dict())
