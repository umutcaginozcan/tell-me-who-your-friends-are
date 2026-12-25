"""Learned graph heads on top of the fine-tuned, frozen encoder.

* BertGCN mix : 2-layer GCN over the symmetric kNN text graph, probabilities interpolated with
                the transformer:  Z = lam * softmax(GCN) + (1 - lam) * softmax(BERT).
* GRTE mix    : one graph-receptive attention layer; a mail attends to itself and its k most
                similar mails (its receptive field), output interpolated the same way.
Both are re-implementations sized for a small GPU budget (see the report's limitations).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import DEVICE


def feats(emb: np.ndarray) -> torch.Tensor:
    return F.normalize(torch.as_tensor(np.asarray(emb, dtype=np.float32), device=DEVICE), dim=-1)


# ------------------------------------------------------------------ BertGCN-style
def sym_edges(nbr_idx: np.ndarray, k: int) -> torch.Tensor:
    """Directed pairs (both directions) of the symmetrised kNN graph, no self loops, unique."""
    n = nbr_idx.shape[0]
    r = torch.arange(n, device=DEVICE).repeat_interleave(k)
    c = torch.as_tensor(nbr_idx[:, :k].astype(np.int64), device=DEVICE).reshape(-1)
    key = torch.unique(torch.cat([r * n + c, c * n + r]))
    return torch.stack([key // n, key % n])


def norm_adj(edges: torch.Tensor, n: int) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 as a sparse tensor."""
    loop = torch.arange(n, device=DEVICE)
    r, c = torch.cat([edges[0], loop]), torch.cat([edges[1], loop])
    deg = torch.zeros(n, device=DEVICE).index_add_(0, r, torch.ones_like(r, dtype=torch.float32))
    w = deg[r].rsqrt() * deg[c].rsqrt()
    return torch.sparse_coo_tensor(torch.stack([r, c]), w, (n, n)).coalesce()


class GCN(nn.Module):
    def __init__(self, d, h=256, drop=0.5):
        super().__init__()
        self.l1, self.l2, self.drop = nn.Linear(d, h), nn.Linear(h, 2), drop

    def forward(self, x, a):
        x = F.dropout(x, self.drop, self.training)
        h = F.relu(torch.sparse.mm(a, self.l1(x)))
        h = F.dropout(h, self.drop, self.training)
        return torch.sparse.mm(a, self.l2(h))


def train_gcn(X, A, y, train_idx, seed, epochs=200, lr=1e-3, wd=5e-4):
    torch.manual_seed(seed)
    model = GCN(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    yt = torch.as_tensor(y[train_idx].astype(np.int64), device=DEVICE)
    ti = torch.as_tensor(train_idx, device=DEVICE)
    model.train()
    for _ in range(epochs):
        loss = F.cross_entropy(model(X, A)[ti], yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def gcn_probs(model, X, A):
    return torch.softmax(model(X, A), -1)[:, 1]


@torch.no_grad()
def gcn_attack(model, X, edges, nbr_idx, nbr_sim, k, targets, inj_sim, inj_emb, inj_nb_idx, n_grid):
    """GCN spam probability of each target after n injected mails, n in n_grid.
    The kNN graph is rebuilt locally: an injected mail links to its own k nearest mails, enters
    the target's list if it ranks in the target's top-k, and the neighbours it pushes out of the
    target's list lose their edge unless they list the target themselves. -> [T, len(n_grid)]"""
    N = X.shape[0]
    nbr_t = torch.as_tensor(nbr_idx[:, :k].astype(np.int64), device=DEVICE)
    out = np.zeros((len(targets), len(n_grid)), dtype=np.float32)
    for ti, t in enumerate(targets):
        t = int(t)
        s_inj = inj_sim[ti]
        n_valid = int((s_inj > -1).sum())
        orig_s = nbr_sim[t, :k]
        Xi = feats(inj_emb[ti, :max(n_grid)])
        nb = torch.as_tensor(inj_nb_idx[ti, :, :k].astype(np.int64), device=DEVICE)
        for gi, n in enumerate(n_grid):
            n = min(n, n_valid)
            if n == 0:
                A = norm_adj(edges, N)
                out[ti, gi] = torch.softmax(model(X, A)[t], -1)[1].item()
                continue
            new = torch.arange(N, N + n, device=DEVICE)
            r = [new.repeat_interleave(nb.shape[1])]
            c = [nb[:n].reshape(-1)]
            # which injected mails enter the target's own top-k list
            rank = (orig_s[None, :] > s_inj[:n, None]).sum(1) + np.arange(n)
            n_in = int((rank < k).sum())
            if n_in:
                r.append(new[:n_in])
                c.append(torch.full((n_in,), t, device=DEVICE))
            e = edges
            if n_in:
                pushed = nbr_t[t, k - n_in:]
                keep_p = (nbr_t[pushed] == t).any(1)          # they list the target -> edge stays
                gone = pushed[~keep_p]
                if len(gone):
                    kill = ((e[0] == t) & torch.isin(e[1], gone)) | ((e[1] == t) & torch.isin(e[0], gone))
                    e = e[:, ~kill]
            r, c = torch.cat(r), torch.cat(c)
            e = torch.cat([e, torch.stack([r, c]), torch.stack([c, r])], 1)
            key = torch.unique(e[0] * (N + n) + e[1])
            e = torch.stack([key // (N + n), key % (N + n)])
            A = norm_adj(e, N + n)
            out[ti, gi] = torch.softmax(model(torch.cat([X, Xi[:n]]), A)[t], -1)[1].item()
    return out


# ------------------------------------------------------------------ GRTE-style
class ReceptiveAttention(nn.Module):
    def __init__(self, d, h=256, drop=0.3):
        super().__init__()
        self.q, self.k, self.v = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(d, h)
        self.sim_bias = nn.Parameter(torch.zeros(()))
        self.out = nn.Linear(h, 2)
        self.h, self.drop = h, drop

    def forward(self, x_self, x_nb, sim):
        """x_self [..., d], x_nb [..., k, d], sim [..., k]"""
        keys = torch.cat([x_self.unsqueeze(-2), x_nb], -2)
        keys = F.dropout(keys, self.drop, self.training)
        sims = torch.cat([torch.ones_like(sim[..., :1]), sim], -1)
        att = (self.q(x_self).unsqueeze(-2) * self.k(keys)).sum(-1) / math.sqrt(self.h) + self.sim_bias * sims
        h = (torch.softmax(att, -1).unsqueeze(-1) * self.v(keys)).sum(-2)
        return self.out(F.relu(h))


def train_attn(X, nbr_idx, nbr_sim, y, train_idx, k, seed, epochs=200, lr=1e-3, wd=5e-4):
    torch.manual_seed(seed)
    model = ReceptiveAttention(X.shape[1]).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    ti = torch.as_tensor(train_idx, device=DEVICE)
    nb = torch.as_tensor(nbr_idx[train_idx, :k].astype(np.int64), device=DEVICE)
    sm = torch.as_tensor(nbr_sim[train_idx, :k], device=DEVICE)
    yt = torch.as_tensor(y[train_idx].astype(np.int64), device=DEVICE)
    model.train()
    for _ in range(epochs):
        loss = F.cross_entropy(model(X[ti], X[nb], sm), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval()


@torch.no_grad()
def attn_probs(model, X, nbr_idx, nbr_sim, k, nodes, bs=4096):
    out = []
    for i in range(0, len(nodes), bs):
        b = np.asarray(nodes[i:i + bs])
        nb = torch.as_tensor(nbr_idx[b, :k].astype(np.int64), device=DEVICE)
        sm = torch.as_tensor(nbr_sim[b, :k], device=DEVICE)
        out.append(torch.softmax(model(X[torch.as_tensor(b, device=DEVICE)], X[nb], sm), -1)[:, 1])
    return torch.cat(out)


@torch.no_grad()
def attn_attack(model, X, nbr_idx, nbr_sim, k, targets, inj_sim, inj_emb, n_max):
    """Attention-head spam probability after n = 0..n_max injected mails. -> [T, n_max+1]"""
    out = []
    for ti, t in enumerate(targets):
        t = int(t)
        nb = torch.as_tensor(nbr_idx[t, :k].astype(np.int64), device=DEVICE)
        S0 = torch.as_tensor(nbr_sim[t, :k], device=DEVICE)
        Si = torch.as_tensor(inj_sim[ti, :n_max], device=DEVICE)
        C, N1 = Si.shape[0], n_max + 1
        on = torch.arange(C, device=DEVICE)[None, :] < torch.arange(N1, device=DEVICE)[:, None]
        S = torch.cat([torch.where(on, Si[None].expand(N1, C), torch.full((), -9.0, device=DEVICE)),
                       S0[None].expand(N1, k)], -1)
        Fe = torch.cat([feats(inj_emb[ti, :n_max]), X[nb]], 0)
        s, i = S.topk(k, dim=-1)
        out.append(torch.softmax(model(X[t][None].expand(N1, -1), Fe[i], s), -1)[:, 1])
    return torch.stack(out)
