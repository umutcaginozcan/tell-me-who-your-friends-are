"""Transformer encoder: tokenisation cache, fine-tuning, encoding, GraphTeacher-style fine-tuning."""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .utils import DEVICE

MAX_CHARS = 4000  # emails are truncated to max_len tokens anyway; this bounds tokeniser CPU work


def get_tokenizer(name):
    return AutoTokenizer.from_pretrained(name)


def tokenize(texts, tok, max_len: int):
    """-> (ids [n, max_len] int32 padded, lens [n])"""
    n = len(texts)
    ids = np.full((n, max_len), tok.pad_token_id, dtype=np.int32)
    lens = np.zeros(n, dtype=np.int32)
    B = 2000
    for i in range(0, n, B):
        enc = tok([t[:MAX_CHARS] for t in texts[i:i + B]], truncation=True, max_length=max_len,
                  padding=False, add_special_tokens=True)["input_ids"]
        for j, row in enumerate(enc):
            ids[i + j, :len(row)] = row
            lens[i + j] = len(row)
    return ids, lens


def new_model(name):
    return AutoModelForSequenceClassification.from_pretrained(name, num_labels=2).to(DEVICE)


def _batch(ids, lens, idx, pad_id):
    L = int(lens[idx].max())
    x = torch.from_numpy(ids[idx, :L].astype(np.int64)).to(DEVICE)
    ln = torch.from_numpy(lens[idx].astype(np.int64)).to(DEVICE)
    return x, torch.arange(L, device=DEVICE)[None] < ln[:, None]


def _forward(model, x, mask):
    """-> (logits [b,2], mean-pooled last hidden state [b,d])"""
    out = model(input_ids=x, attention_mask=mask.long(), output_hidden_states=True)
    h = out.hidden_states[-1]
    m = mask.unsqueeze(-1).to(h.dtype)
    emb = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return out.logits, emb


def n_steps_for(n_train: int, bs: int) -> int:
    return int(min(max(4 * n_train / bs, 250), 1000))


def fine_tune(model, ids, lens, y, train_idx, pad_id, cfg, seed, log_every=100):
    rng = np.random.default_rng(seed)
    bs, steps = cfg["train_bs"], n_steps_for(len(train_idx), cfg["train_bs"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    yt = torch.from_numpy(y.astype(np.int64)).to(DEVICE)
    model.train()
    order, pos = rng.permutation(train_idx), 0
    for step in range(steps):
        if pos + bs > len(order):
            order, pos = rng.permutation(train_idx), 0
        b = order[pos:pos + bs]
        pos += bs
        x, mask = _batch(ids, lens, b, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits, _ = _forward(model, x, mask)
        loss = F.cross_entropy(logits.float(), yt[b])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (step + 1) % log_every == 0:
            print(f"  step {step + 1}/{steps} loss {loss.item():.4f}", flush=True)
    return model


@torch.no_grad()
def encode(model, ids, lens, pad_id, bs=128):
    """-> (p_spam [n] float32, emb [n,d] float16). Length-sorted batches."""
    model.eval()
    n = len(lens)
    # longest first: later (smaller) batches reuse cached GPU blocks instead of growing the pool
    order = np.argsort(-lens, kind="stable")
    torch.cuda.empty_cache()
    p = np.zeros(n, dtype=np.float32)
    emb = None
    for i in range(0, n, bs):
        b = order[i:i + bs]
        x, mask = _batch(ids, lens, b, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits, e = _forward(model, x, mask)
        if emb is None:
            emb = np.zeros((n, e.shape[1]), dtype=np.float16)
        p[b] = torch.softmax(logits.float(), -1)[:, 1].cpu().numpy()
        emb[b] = e.float().cpu().numpy().astype(np.float16)
    torch.cuda.empty_cache()
    return p, emb


class BatchGCN(nn.Module):
    """Small 2-layer GCN used as the in-loop graph teacher."""

    def __init__(self, d, h=256):
        super().__init__()
        self.l1, self.l2 = nn.Linear(d, h), nn.Linear(h, 2)

    def forward(self, x, a):
        return a @ self.l2(F.relu(a @ self.l1(x)))


def fine_tune_graph_teacher(model, ids, lens, y, train_idx, nbrs, pad_id, cfg, seed,
                            n_seed=8, n_nb=3, temp=2.0, beta=1.0, log_every=100):
    """GraphTeacher-style fine-tuning (our re-implementation, see report):
    each batch holds labeled seed mails plus sampled neighbours from the *training* graph
    (labeled + unlabeled pool, never test mails). A GCN over the batch graph is trained on the
    labels and teaches the encoder's own head on the unlabeled neighbours. Inference uses the
    encoder alone, one mail at a time.
    nbrs: dict/array  doc index -> array of neighbour doc indices inside the training graph."""
    rng = np.random.default_rng(seed)
    steps = n_steps_for(len(train_idx), cfg["train_bs"])
    gcn = BatchGCN(model.config.hidden_size).to(DEVICE)
    opt = torch.optim.AdamW([{"params": model.parameters(), "lr": cfg["lr"]},
                             {"params": gcn.parameters(), "lr": 1e-3}], weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    model.train()
    for step in range(steps):
        seeds = rng.choice(train_idx, size=min(n_seed, len(train_idx)), replace=False)
        nodes, edges = list(seeds), []
        for si, s in enumerate(seeds):
            cand = nbrs[s]
            if len(cand) == 0:
                continue
            for nb in rng.choice(cand, size=min(n_nb, len(cand)), replace=False):
                edges.append((si, len(nodes)))
                nodes.append(nb)
        nodes = np.asarray(nodes)
        m = len(nodes)
        a = torch.eye(m, device=DEVICE)
        if edges:
            e = torch.tensor(edges, device=DEVICE)
            a[e[:, 0], e[:, 1]] = 1.0
            a[e[:, 1], e[:, 0]] = 1.0
        dinv = a.sum(1).rsqrt()
        a = dinv[:, None] * a * dinv[None]
        x, mask = _batch(ids, lens, nodes, pad_id)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            logits, emb = _forward(model, x, mask)
        logits, emb = logits.float(), emb.float()
        g = gcn(emb, a)
        ys = torch.from_numpy(y[seeds].astype(np.int64)).to(DEVICE)
        ns = len(seeds)
        loss = F.cross_entropy(logits[:ns], ys) + F.cross_entropy(g[:ns], ys)
        ramp = min(1.0, max(0.0, (step / steps - 0.2) / 0.3))
        if m > ns and ramp > 0:
            teacher = F.softmax(g[ns:].detach() / temp, -1)
            loss = loss + beta * ramp * temp * temp * F.kl_div(
                F.log_softmax(logits[ns:] / temp, -1), teacher, reduction="batchmean")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        if (step + 1) % log_every == 0:
            print(f"  [gt] step {step + 1}/{steps} loss {loss.item():.4f}", flush=True)
    return model
