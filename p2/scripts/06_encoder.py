import os
import sys
import json
import time
import math
import random
import argparse
import numpy as np
import pandas as pd
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
import torch
from scipy.optimize import minimize_scalar
from transformers import AutoTokenizer, AutoModelForSequenceClassification

p = argparse.ArgumentParser()
p.add_argument("--mask", default="labeled_05")
p.add_argument("--model", default="models/roberta-base")
p.add_argument("--epochs", type=int, default=3)
p.add_argument("--max_len", type=int, default=512)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--accum", type=int, default=2)
p.add_argument("--eval_batch", type=int, default=32)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--wd", type=float, default=0.01)
p.add_argument("--warmup", type=float, default=0.06)
p.add_argument("--limit", type=int, default=0)
p.add_argument("--device", default="mps")
p.add_argument("--suffix", default="")
p.add_argument("--out_root", default=".")
p.add_argument("--embed", action="store_true")
p.add_argument("--embed_in", default="")
p.add_argument("--embed_out", default="")
p.add_argument("--embed_model", default="")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--skip_save", action="store_true")
args = p.parse_args()
SEED = args.seed
TAG = f"seed{SEED}"

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device(args.device if (args.device != "mps" or torch.backends.mps.is_available()) else "cpu")
name = f"{args.mask}_{TAG}{args.suffix}"
R = args.out_root


def sync():
    if device.type == "mps":
        torch.mps.synchronize()


def free():
    if device.type == "mps":
        torch.mps.synchronize()
        torch.mps.empty_cache()


def mem_gb():
    return torch.mps.driver_allocated_memory() / 2**30 if device.type == "mps" else 0.0


def encode(tok, texts):
    return tok(texts, truncation=True, max_length=args.max_len, add_special_tokens=True)["input_ids"]


def collate(seqs, pad_id):
    L = min(args.max_len, 32 * math.ceil(max(len(s) for s in seqs) / 32))
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
        att[i, :len(s)] = 1
    return ids.to(device), att.to(device)


@torch.no_grad()
def infer(model, ids_list, pad_id, want_vec=True):
    model.eval()
    order = np.argsort([len(s) for s in ids_list])
    logits = np.zeros((len(ids_list), 2), dtype=np.float32)
    vecs = np.zeros((len(ids_list), model.config.hidden_size), dtype=np.float16) if want_vec else None
    tok_budget = args.eval_batch * 512
    i = 0
    nb = 0
    while i < len(order):
        bs = args.eval_batch * 4
        while bs > 1 and len(ids_list[order[min(i + bs, len(order)) - 1]]) * bs > tok_budget:
            bs //= 2
        idx = order[i:i + bs]
        ids, att = collate([ids_list[j] for j in idx], pad_id)
        h = model.roberta(input_ids=ids, attention_mask=att).last_hidden_state
        lg = model.classifier(h)
        logits[idx] = lg.float().cpu().numpy()
        if want_vec:
            vecs[idx] = h[:, 0, :].float().cpu().numpy().astype(np.float16)
        i += bs
        nb += 1
        if nb % 25 == 0:
            free()
    free()
    return logits, vecs


def fit_T(lo, y):
    def nll(logT):
        z = lo / math.exp(logT)
        return float(np.mean(np.logaddexp(0, z) - y * z))
    r = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    return float(math.exp(r.x)), nll(0.0), float(r.fun)


if args.embed:
    mdir = args.embed_model or f"{R}/models/ft/{name}"
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to(device)
    T = float(np.load(f"{R}/cache/enc/{name}.npz")["T"])
    if os.path.exists(args.embed_out):
        print(f"exists: {args.embed_out}")
        sys.exit(0)
    d = pd.read_csv(args.embed_in, keep_default_na=False)
    t0 = time.time()
    lg, vec = infer(model, encode(tok, d["text"].tolist()), tok.pad_token_id)
    sync()
    lo = (lg[:, 1] - lg[:, 0]) / T
    np.savez(args.embed_out, key=d["key"].to_numpy(), logit=lg, logodds=lo.astype(np.float32), vec=vec, T=T)
    print(f"embedded {len(d)} texts in {time.time()-t0:.0f}s -> {args.embed_out}")
    sys.exit(0)

enc_path = f"{R}/cache/enc/{name}.npz"
res_path = f"{R}/results/encoder_{name}.json"
mdir = f"{R}/models/ft/{name}"
if os.path.exists(enc_path) and os.path.exists(res_path) and (args.skip_save or os.path.exists(f"{mdir}/config.json")):
    print(f"exists: {enc_path}")
    sys.exit(0)
for d_ in [f"{R}/cache/enc", f"{R}/results"] + ([] if args.skip_save else [mdir]):
    os.makedirs(d_, exist_ok=True)

df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
y_all = (df["label"].to_numpy() == "spam").astype(np.int64)
tr_rows = df.index[(df.split == "archive") & df[args.mask].astype(bool)].to_numpy()
va_rows = df.index[df.split == "validation"].to_numpy()
if args.limit:
    rng_l = np.random.default_rng(SEED)
    tr_rows = np.sort(rng_l.choice(tr_rows, size=min(args.limit, len(tr_rows)), replace=False))
    va_rows = va_rows[:args.limit]

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
torch.manual_seed(SEED)
for m in model.classifier.modules():
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.normal_(m.weight, mean=0.0, std=model.config.initializer_range)
        torch.nn.init.zeros_(m.bias)
model.to(device)

t_tok = time.time()
all_ids = encode(tok, df["text"].tolist())
t_tok = time.time() - t_tok
tr_ids = [all_ids[r] for r in tr_rows]
va_ids = [all_ids[r] for r in va_rows]
y_tr = y_all[tr_rows]
y_va = y_all[va_rows]

no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
groups = [
    {"params": [p_ for n_, p_ in model.named_parameters() if not any(nd in n_ for nd in no_decay)], "weight_decay": args.wd},
    {"params": [p_ for n_, p_ in model.named_parameters() if any(nd in n_ for nd in no_decay)], "weight_decay": 0.0},
]
opt = torch.optim.AdamW(groups, lr=args.lr)
steps_per_epoch = math.ceil(len(tr_rows) / args.batch)
total = steps_per_epoch * args.epochs
warm = int(round(args.warmup * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
lossf = torch.nn.CrossEntropyLoss()

history, best = [], {"acc": -1.0}
best_state = None
t_train0 = time.time()
step = 0
for ep in range(args.epochs):
    model.train()
    perm = np.random.default_rng(SEED + ep).permutation(len(tr_rows))
    t_ep = time.time()
    run_loss = 0.0
    for b in range(steps_per_epoch):
        idx = perm[b * args.batch:(b + 1) * args.batch]
        opt.zero_grad(set_to_none=True)
        bl = 0.0
        for part in np.array_split(idx, min(args.accum, len(idx))):
            ids, att = collate([tr_ids[j] for j in part], tok.pad_token_id)
            yy = torch.tensor(y_tr[part], device=device)
            out = model(input_ids=ids, attention_mask=att)
            loss = lossf(out.logits, yy) * (len(part) / len(idx))
            loss.backward()
            bl += float(loss.detach())
            del out, loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1
        run_loss += bl
        if b % 20 == 0 or b == steps_per_epoch - 1:
            el = time.time() - t_ep
            print(f"ep {ep} step {b+1}/{steps_per_epoch} loss {run_loss/(b+1):.4f} {el/(b+1):.2f}s/step eta_epoch {el/(b+1)*(steps_per_epoch-b-1)/60:.1f}min mem {mem_gb():.1f}GB", flush=True)
    opt.zero_grad(set_to_none=True)
    free()
    t_ep = time.time() - t_ep
    lg_va, _ = infer(model, va_ids, tok.pad_token_id, want_vec=False)
    lo_va = lg_va[:, 1] - lg_va[:, 0]
    acc = float(((lo_va > 0).astype(int) == y_va).mean())
    nll = float(np.mean(np.logaddexp(0, lo_va) - y_va * lo_va))
    history.append({"epoch": ep + 1, "train_loss": run_loss / steps_per_epoch, "val_acc": acc, "val_nll": nll, "epoch_sec": t_ep, "sec_per_step": t_ep / steps_per_epoch})
    print(json.dumps(history[-1]), flush=True)
    if acc > best["acc"]:
        best = {"acc": acc, "epoch": ep + 1}
        best_state = {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
t_train = time.time() - t_train0

opt.zero_grad(set_to_none=True)
del opt
free()
model.load_state_dict(best_state)
if not args.skip_save:
    model.save_pretrained(mdir)
    tok.save_pretrained(mdir)

t_inf = time.time()
rows = np.arange(len(df)) if not args.limit else np.concatenate([va_rows, df.index[df.split == "batch"].to_numpy()[:args.limit], df.index[df.split == "archive"].to_numpy()[:args.limit], df.index[df.split == "carrier"].to_numpy()[:args.limit]])
lg, vec = infer(model, [all_ids[r] for r in rows], tok.pad_token_id)
sync()
t_inf = time.time() - t_inf
raw = lg[:, 1] - lg[:, 0]
pos = {r: i for i, r in enumerate(rows)}
vi = np.array([pos[r] for r in va_rows])
T, nll_before, nll_after = fit_T(raw[vi].astype(np.float64), y_va)
lo = (raw / T).astype(np.float32)
np.savez(enc_path, row=rows.astype(np.int32), vec=vec, logit=lg, logodds=lo, T=np.float32(T))

spl = df["split"].to_numpy()[rows]
yr = y_all[rows]
lab = df[args.mask].to_numpy().astype(bool)[rows]
pred = (lo > 0).astype(int)


def acc_of(m):
    return float((pred[m] == yr[m]).mean()) if m.sum() else None


res = {
    "mask": args.mask, "seed": SEED, "model": args.model, "max_len": args.max_len, "epochs": args.epochs, "batch": args.batch, "accum": args.accum,
    "lr": args.lr, "wd": args.wd, "warmup": args.warmup, "limit": args.limit, "device": str(device),
    "n_train": int(len(tr_rows)), "n_train_spam": int(y_tr.sum()), "history": history, "best_epoch": best["epoch"],
    "val_acc": acc_of(spl == "validation"), "batch_acc": acc_of(spl == "batch"),
    "archive_unlabeled_acc": acc_of((spl == "archive") & ~lab), "carrier_acc": acc_of(spl == "carrier"),
    "T": T, "val_nll_T1": nll_before, "val_nll_T": nll_after,
    "timings_sec": {"tokenize": t_tok, "train_total": t_train, "inference_all": t_inf, "n_inferred": int(len(rows))},
    "torch": torch.__version__,
}
json.dump(res, open(res_path, "w"), indent=2)
print(json.dumps({k: res[k] for k in ["val_acc", "batch_acc", "archive_unlabeled_acc", "carrier_acc", "T", "best_epoch"]}))
print(f"train {t_train/60:.1f} min, inference {t_inf/60:.1f} min")
