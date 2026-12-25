import os
import sys
import time
import argparse
import numpy as np
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.8")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gcn_lib import Base, Net, MASK, HIDDEN, gcn_name, rows_to_sparse, agg_q, gvote, ci, save_json, N_BOOT, SEED

p = argparse.ArgumentParser()
p.add_argument("--mask", default=MASK)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--agg", default="mean", choices=["mean", "trim", "median"])
p.add_argument("--sym", action="store_true")
p.add_argument("--out_dir", default="results/gcn")
p.add_argument("--epochs", type=int, default=300)
p.add_argument("--patience", type=int, default=30)
p.add_argument("--threads", type=int, default=8)
p.add_argument("--joint", action="store_true")
p.add_argument("--joint_epochs", type=int, default=5)
p.add_argument("--joint_lam", type=float, default=0.7)
p.add_argument("--enc_lr", type=float, default=2e-5)
p.add_argument("--gcn_lr", type=float, default=0.01)
p.add_argument("--eval_batch", type=int, default=16)
args = p.parse_args()
assert args.mask == MASK

if args.joint:
    import math
    import random
    import pandas as pd
    from scipy.optimize import minimize_scalar
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    OUT = "cache/gcn/typeIII"
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    tagj = f"{args.mask}_enc0_gcn{args.seed}_typeIII"
    if os.path.exists(f"{OUT}/{tagj}.npz"):
        print(f"exists: {OUT}/{tagj}.npz")
        raise SystemExit(0)
    B = Base(args.mask)
    mdir0 = f"models/ft/{args.mask}_seed0"
    tok = AutoTokenizer.from_pretrained(mdir0)
    model = AutoModelForSequenceClassification.from_pretrained(mdir0).to(dev)
    texts = B.df["text"].tolist()
    t_start = time.time()
    node_ids = tok([texts[r] for r in B.rows_all], truncation=True, max_length=512)["input_ids"]
    pad = tok.pad_token_id
    g0 = np.load(f"cache/gcn/{gcn_name(args.seed)}.npz")
    PG = {k: torch.tensor(g0[k], dtype=torch.float32, device=dev, requires_grad=True) for k in ["W0", "b0", "W1", "b1"]}
    mu_t = torch.from_numpy(B.mu).to(dev)
    sd_t = torch.from_numpy(B.sd).to(dev)
    bank = torch.from_numpy(B.F.copy()).to(dev)
    Rt = torch.from_numpy(B.R).to(dev)
    tr = B.train_idx
    ytr = B.yall[tr]
    yv = B.yall[B.val_idx]
    yb = B.yall[B.batch_idx]
    lam = args.joint_lam

    def collate(seqs):
        L = min(512, 32 * math.ceil(max(len(s) for s in seqs) / 32))
        ids = torch.full((len(seqs), L), pad, dtype=torch.long)
        att = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, dtype=torch.long)
            att[i, :len(s)] = 1
        return ids.to(dev), att.to(dev)

    def free():
        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    @torch.no_grad()
    def infer(ids_list):
        model.eval()
        order = np.argsort([len(s) for s in ids_list])
        lg = np.zeros((len(ids_list), 2), np.float32)
        vv = np.zeros((len(ids_list), model.config.hidden_size), np.float16)
        budget = args.eval_batch * 512
        i, nb = 0, 0
        while i < len(order):
            bs = args.eval_batch * 4
            while bs > 1 and len(ids_list[order[min(i + bs, len(order)) - 1]]) * bs > budget:
                bs //= 2
            idx = order[i:i + bs]
            ids, att = collate([ids_list[j] for j in idx])
            h = model.roberta(input_ids=ids, attention_mask=att).last_hidden_state
            lg[idx] = model.classifier(h).float().cpu().numpy()
            vv[idx] = h[:, 0, :].float().cpu().numpy().astype(np.float16)
            i += bs
            nb += 1
            if nb % 25 == 0:
                free()
        free()
        return lg, vv

    def sig(x):
        return 1.0 / (1.0 + np.exp(-x))

    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    groups = [{"params": [q for n_, q in model.named_parameters() if not any(nd in n_ for nd in no_decay)], "weight_decay": 0.01},
              {"params": [q for n_, q in model.named_parameters() if any(nd in n_ for nd in no_decay)], "weight_decay": 0.0}]
    opt_e = torch.optim.AdamW(groups, lr=args.enc_lr)
    opt_g = torch.optim.Adam(list(PG.values()), lr=args.gcn_lr, weight_decay=5e-4)
    spe = math.ceil(len(tr) / 16)
    total = spe * args.joint_epochs
    warm = int(round(0.06 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt_e, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    hist, best = [], None
    for ep in range(args.joint_epochs):
        model.train()
        perm = np.random.default_rng(SEED + ep).permutation(len(tr))
        te = time.time()
        run = 0.0
        for b in range(spe):
            idx = perm[b * 16:(b + 1) * 16]
            opt_e.zero_grad(set_to_none=True)
            opt_g.zero_grad(set_to_none=True)
            for part in np.array_split(idx, min(2, len(idx))):
                nodes = tr[part]
                ids, att = collate([node_ids[n] for n in nodes])
                h = model.roberta(input_ids=ids, attention_mask=att).last_hidden_state
                lg = model.classifier(h).float()
                v = (h[:, 0, :].float() - mu_t) / sd_t
                nt = torch.from_numpy(nodes).to(dev)
                X = bank.index_put((nt,), v)
                N1, inv = np.unique(B.R[nodes], return_inverse=True)
                inv_t = torch.from_numpy(inv.reshape(len(nodes), -1)).to(dev)
                Pm = X[Rt[torch.from_numpy(N1).to(dev)]].mean(dim=1)
                H = torch.relu(Fn.dropout(Pm, 0.5, True) @ PG["W0"] + PG["b0"])
                H = Fn.dropout(H, 0.5, True)
                Zb = (H @ PG["W1"])[inv_t].mean(dim=1) + PG["b1"]
                pm = lam * torch.softmax(Zb, dim=1) + (1 - lam) * torch.softmax(lg, dim=1)
                yy = torch.from_numpy(ytr[part]).to(dev)
                loss = Fn.nll_loss(torch.log(pm + 1e-12), yy) * (len(part) / len(idx))
                loss.backward()
                with torch.no_grad():
                    bank[nt] = v.detach()
                run += float(loss.detach())
                del h, lg, v, X, Pm, H, Zb, pm, loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_e.step()
            sched.step()
            opt_g.step()
            if b % 16 == 0 or b == spe - 1:
                el = time.time() - te
                print(f"ep {ep} step {b + 1}/{spe} loss {run / (b + 1):.4f} {el / (b + 1):.2f}s/step mem {torch.mps.driver_allocated_memory() / 2**30 if dev.type == 'mps' else 0:.1f}GB", flush=True)
        opt_e.zero_grad(set_to_none=True)
        opt_g.zero_grad(set_to_none=True)
        free()
        t_tr = time.time() - te
        ti = time.time()
        lgA, vA = infer(node_ids)
        Fstd = ((vA.astype(np.float32) - B.mu) / B.sd).astype(np.float32)
        bank = torch.from_numpy(Fstd).to(dev)
        prm = {k: q.detach().cpu().numpy().astype(np.float64) for k, q in PG.items()}
        net = Net(prm)
        _, Zall = net.full(net.msg0(Fstd), B.R)
        g = gvote(Zall)
        raw = (lgA[:, 1] - lgA[:, 0]).astype(np.float64)
        pmix = lam * sig(g) + (1 - lam) * sig(raw)
        rec = {"epoch": ep + 1, "train_loss": run / spe, "train_sec": t_tr, "infer_sec": time.time() - ti,
               "val_acc_mix_prob0.7": float(((pmix[B.val_idx] > 0.5).astype(int) == yv).mean()),
               "val_acc_enc": float(((raw[B.val_idx] > 0).astype(int) == yv).mean()),
               "val_acc_gcn": float(((g[B.val_idx] > 0).astype(int) == yv).mean())}
        hist.append(rec)
        print(rec, flush=True)
        if best is None or rec["val_acc_mix_prob0.7"] > best["acc"] + 1e-12:
            best = {"acc": rec["val_acc_mix_prob0.7"], "epoch": ep + 1, "enc": {k: q.detach().cpu().clone() for k, q in model.state_dict().items()},
                    "gcn": prm, "lg": lgA, "vec": vA, "g": g, "Z": Zall}
    model.load_state_dict(best["enc"])
    raw = (best["lg"][:, 1] - best["lg"][:, 0]).astype(np.float64)
    yvv = yv.astype(np.float64)

    def nll(logT):
        zz = raw[B.val_idx] / math.exp(logT)
        return float(np.mean(np.logaddexp(0, zz) - yvv * zz))
    T = float(math.exp(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x))
    e_new = raw / T
    np.savez(f"{OUT}/enc_{args.mask}_typeIII.npz", row=B.rows_all.astype(np.int32), vec=best["vec"], logit=best["lg"], logodds=e_new.astype(np.float32), T=np.float32(T))
    dtx = pd.read_csv("cache/decoy/labeled_05_seed0_texts.csv", keep_default_na=False)
    td = time.time()
    lgD, vD = infer(tok(dtx["text"].tolist(), truncation=True, max_length=512)["input_ids"])
    np.savez(f"{OUT}/decoy_enc_{args.mask}_typeIII.npz", key=dtx["key"].to_numpy(), logit=lgD, logodds=((lgD[:, 1] - lgD[:, 0]) / T).astype(np.float32), vec=vD, T=T)
    t_dec = time.time() - td
    np.savez(f"{OUT}/{tagj}.npz", Z=best["Z"].astype(np.float32), g=best["g"], rows_all=B.rows_all, split_all=B.split_all, n_graph=B.N, n_val=B.V,
             best_epoch=best["epoch"], mu=B.mu, sd=B.sd, **best["gcn"])
    model.save_pretrained(f"{OUT}/encoder")
    tok.save_pretrained(f"{OUT}/encoder")
    g = best["g"]
    res = {"name": tagj, "init_encoder": mdir0, "init_gcn": f"cache/gcn/{gcn_name(args.seed)}.npz", "device": str(dev), "joint_epochs": args.joint_epochs,
           "lambda_train_prob_mix": lam, "enc_lr": args.enc_lr, "gcn_lr": args.gcn_lr, "batch": "16 as 2 x 8", "steps_per_epoch": spe,
           "bank": "standardised <s> vectors (archive statistics of the frozen encoder, fixed); sampled rows replaced every micro-batch; full refresh after every epoch",
           "history": hist, "best_epoch": best["epoch"], "T": T, "decoy_infer_sec": t_dec, "total_sec": time.time() - t_start,
           "val_acc_enc": float(((e_new[B.val_idx] > 0).astype(int) == yv).mean()), "batch_acc_enc": float(((e_new[B.batch_idx] > 0).astype(int) == yb).mean()),
           "val_acc_gcn": float(((g[B.val_idx] > 0).astype(int) == yv).mean()), "batch_acc_gcn": float(((g[B.batch_idx] > 0).astype(int) == yb).mean())}
    save_json(res, f"{args.out_dir}/train_typeIII.json")
    print({k: v for k, v in res.items() if k != "history"})
    raise SystemExit(0)

torch.set_num_threads(args.threads)
torch.manual_seed(args.seed)
name = gcn_name(args.seed, args.agg, args.sym)
os.makedirs("cache/gcn", exist_ok=True)
out_npz = f"cache/gcn/{name}.npz"
out_json = f"{args.out_dir}/train_{name.replace(MASK + '_enc0_', '')}.json"
if os.path.exists(out_npz) and os.path.exists(out_json):
    print(f"exists: {out_npz}")
    raise SystemExit(0)

B = Base(args.mask)
n_all = B.N + B.V
assert set(B.split_all[B.train_idx]) == {"archive"}
assert B.df[args.mask].to_numpy().astype(bool)[B.rows_all[B.train_idx]].all()
assert len(B.train_idx) == int(((B.spl == "archive") & B.df[args.mask].to_numpy().astype(bool)).sum())
F = torch.from_numpy(B.F)
rows = B.sym_rows() if args.sym else None
if args.agg == "mean":
    A = rows_to_sparse(rows if rows is not None else list(B.R), n_all).astype(np.float32).tocsr()
    At = torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)), torch.from_numpy(A.indices.astype(np.int64)),
                                 torch.from_numpy(A.data), size=A.shape)
    P = (At @ F).contiguous()
else:
    assert rows is None
    Rt = torch.from_numpy(B.R)
    q = agg_q(args.agg, B.R.shape[1])

W0 = torch.empty(B.F.shape[1], HIDDEN)
W1 = torch.empty(HIDDEN, 2)
torch.nn.init.xavier_uniform_(W0)
torch.nn.init.xavier_uniform_(W1)
b0 = torch.zeros(HIDDEN)
b1 = torch.zeros(2)
params = [W0, b0, W1, b1]
for t in params:
    t.requires_grad_(True)
opt = torch.optim.Adam(params, lr=0.01, weight_decay=5e-4)


def aggT(G, qq):
    if qq == 0:
        return G.mean(dim=1)
    S = torch.sort(G, dim=1).values
    return S[:, qq:G.shape[1] - qq].mean(dim=1)


def forward(train):
    if args.agg == "mean":
        H = torch.relu(Fn.dropout(P, 0.5, train) @ W0 + b0)
        H = Fn.dropout(H, 0.5, train)
        return At @ (H @ W1) + b1
    M0 = Fn.dropout(F, 0.5, train) @ W0
    H = torch.relu(aggT(M0[Rt], q) + b0)
    H = Fn.dropout(H, 0.5, train)
    return aggT((H @ W1)[Rt], q) + b1


tr = torch.from_numpy(B.train_idx)
ytr = torch.from_numpy(B.yall[B.train_idx])
yval = B.yall[B.val_idx]
curve, best = [], None
t0 = time.time()
for ep in range(1, args.epochs + 1):
    opt.zero_grad()
    Z = forward(True)
    loss = Fn.cross_entropy(Z[tr], ytr)
    loss.backward()
    opt.step()
    with torch.no_grad():
        Ze = forward(False).numpy().astype(np.float64)
    g = gvote(Ze)
    va = float(((g[B.val_idx] > 0).astype(int) == yval).mean())
    tra = float(((g[B.train_idx] > 0).astype(int) == B.yall[B.train_idx]).mean())
    curve.append({"epoch": ep, "loss": float(loss.item()), "train_acc": tra, "val_acc": va})
    if best is None or va > best["val_acc"] + 1e-12:
        best = {"epoch": ep, "val_acc": va, "params": [t.detach().clone() for t in params], "Z": Ze}
    elif ep - best["epoch"] >= args.patience:
        break
train_time = time.time() - t0
pr = {k: v.numpy().astype(np.float64) for k, v in zip(["W0", "b0", "W1", "b1"], best["params"])}
Z = best["Z"]
g = gvote(Z)
net = Net(pr, args.agg)
_, Znp = net.full(net.msg0(B.F), rows if rows is not None else B.R)
chk = float(np.abs(gvote(Znp) - g).max())
np.savez(out_npz, Z=Z.astype(np.float32), g=g, rows_all=B.rows_all, split_all=B.split_all, n_graph=B.N, n_val=B.V,
         best_epoch=best["epoch"], **pr)
corr_b = ((g[B.batch_idx] > 0).astype(int) == B.yall[B.batch_idx]).astype(np.float64)
rng = np.random.default_rng(SEED)
boot = rng.integers(0, len(B.batch_idx), size=(N_BOOT, len(B.batch_idx)))
batch_rows = B.rows_all[B.batch_idx]
f07 = np.load(f"cache/filter/enc_{args.mask}_seed0.npz")
assert (f07["b_rows"] == batch_rows).all()
res = {"name": name, "mask": args.mask, "gcn_seed": args.seed, "agg": args.agg, "sym": args.sym,
       "hidden": HIDDEN, "dropout": 0.5, "lr": 0.01, "weight_decay": 5e-4, "weight_decay_on": "all parameters (Adam weight_decay)",
       "max_epochs": args.epochs, "patience": args.patience, "n_train": int(len(B.train_idx)), "n_nodes_graph": int(B.N), "n_val": int(B.V),
       "epochs_run": len(curve), "best_epoch": best["epoch"], "train_time_s": train_time,
       "gcn_val_acc": best["val_acc"], "gcn_train_acc": curve[best["epoch"] - 1]["train_acc"],
       "gcn_batch_acc": float(corr_b.mean()), "gcn_batch_acc_ci": ci(corr_b[boot].mean(axis=1)),
       "gcn_batch_acc_spam": float(corr_b[B.yall[B.batch_idx] == 1].mean()), "gcn_batch_acc_ham": float(corr_b[B.yall[B.batch_idx] == 0].mean()),
       "numpy_forward_max_abs_diff_g": chk, "curve": curve}
save_json(res, out_json)
print({k: res[k] for k in ["name", "epochs_run", "best_epoch", "train_time_s", "gcn_val_acc", "gcn_batch_acc", "gcn_batch_acc_ci", "numpy_forward_max_abs_diff_g"]})
