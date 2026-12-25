import pandas as pd

df = pd.read_csv("data/raw/enron_spam_data.csv")
df = df.rename(columns={"Message ID": "id", "Subject": "subject", "Message": "message",
                        "Spam/Ham": "label", "Date": "date"})
df["subject"] = df["subject"].fillna("")
df["message"] = df["message"].fillna("")
df["text"] = (df["subject"] + " " + df["message"]).str.strip()

n0 = len(df)
dup_mask = df.duplicated("text", keep="first")
n_dup = int(dup_mask.sum())
df = df[~dup_mask].reset_index(drop=True)
n1 = len(df)

df[["id", "subject", "message", "text", "label", "date"]].to_csv("data/interim/01_dedup.csv", index=False)
print(f"{n0} emails => {n_dup} duplicates => {n1} remaining")
print(df["label"].value_counts().to_dict())
