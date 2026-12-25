import json
import numpy as np
import pandas as pd

SEED = 0
TEST_FRAC = 0.20
N_VAL = 2000
N_CARRIER = 2000
LABEL_FRACS = {"labeled_05": 0.05, "labeled_20": 0.20, "labeled_100": 1.00}

df = pd.read_csv("data/interim/03_truncated.csv", keep_default_na=False)
rng = np.random.default_rng(SEED)
order = rng.permutation(len(df))
n_batch = int(round(TEST_FRAC * len(df)))
batch_idx = order[:n_batch]
pool_idx = order[n_batch:]

df["split"] = ""
df.loc[batch_idx, "split"] = "batch"

pool = df.loc[pool_idx]
val_idx = pool.index[:N_VAL]
rest = pool.drop(val_idx)
carrier_idx = rest.index[rest["label"].values == "ham"][:N_CARRIER]
archive_idx = rest.drop(carrier_idx).index

df.loc[val_idx, "split"] = "validation"
df.loc[carrier_idx, "split"] = "carrier"
df.loc[archive_idx, "split"] = "archive"

arch_perm = rng.permutation(np.asarray(archive_idx))
for col, frac in LABEL_FRACS.items():
    k = int(round(frac * len(arch_perm)))
    df[col] = False
    df.loc[arch_perm[:k], col] = True

df = df[["id", "text", "label", "n_tokens", "truncated", "split"] + list(LABEL_FRACS)]
df.to_csv("data/processed/emails.csv", index=False)

summary = {
    "seed": SEED, "n_total": int(len(df)),
    "splits": {s: {"n": int((df.split == s).sum()),
                   "ham": int(((df.split == s) & (df.label == "ham")).sum()),
                   "spam": int(((df.split == s) & (df.label == "spam")).sum())} for s in ["archive", "validation", "carrier", "batch"]},
    "archive_labeled": {col: int(df[col].sum()) for col in LABEL_FRACS},
}
json.dump(summary, open("data/processed/split_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
