import pandas as pd

df = pd.read_csv("data/interim/01_dedup.csv", keep_default_na=False)
n0 = len(df)
wc = df["text"].str.split().str.len()
empty = int((wc == 0).sum())
short = int(((wc > 0) & (wc < 5)).sum())
df = df[wc >= 5].reset_index(drop=True)
n1 = len(df)
df.to_csv("data/interim/02_short_dropped.csv", index=False)
print(f"{n0} emails => {empty} empty + {short} short (<5 words) removed => {n1} remaining")
print(df["label"].value_counts().to_dict())
