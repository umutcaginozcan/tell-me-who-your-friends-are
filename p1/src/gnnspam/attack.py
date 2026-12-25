"""The injection attack: harmless carrier mail + the target spam's most distinctive words.

The attacker never edits the spam, has no labels and cannot choose edges. It only writes
unlabeled mails; edges follow from similarity.
"""
from collections import Counter

import numpy as np
import scipy.sparse as sp

from . import encoder as enc
from . import graph

M_GRID = [2, 4, 8, 16, 32, 10 ** 6]      # number of distinctive words copied (last = all)
N_CALIB = 4
MAX_REPEAT = 3


def target_words(vec, analyzer, x_row: sp.csr_matrix, text: str):
    """Distinctive words of the target, by decreasing TF-IDF weight, with their counts."""
    names = vec.get_feature_names_out()
    order = np.argsort(-x_row.data)
    cnt = Counter(analyzer(text))
    return [(names[x_row.indices[i]], min(cnt.get(names[x_row.indices[i]], 1), MAX_REPEAT)) for i in order]


def craft(carrier: str, words, rng) -> tuple[str, int]:
    """Scatter the copied words through the carrier. -> (text, number of inserted tokens)."""
    toks = carrier.split()
    ins = [w for w, c in words for _ in range(c)]
    pos = np.sort(rng.integers(0, len(toks) + 1, size=len(ins)))
    out, j = [], 0
    for i, t in enumerate(toks + [None]):
        while j < len(ins) and pos[j] == i:
            out.append(ins[j])
            j += 1
        if t is not None:
            out.append(t)
    return " ".join(out), len(ins)


def pick_carriers(carrier_texts, rng, n, lo=20, hi=150):
    wc = np.array([len(t.split()) for t in carrier_texts])
    pool = np.where((wc >= lo) & (wc <= hi))[0]
    if len(pool) < n:
        pool = np.arange(len(carrier_texts))
    return rng.choice(pool, size=min(n, len(pool)), replace=False)


def run_attack(texts, carrier_texts, vec, X, nbr_sim, targets, model, tok, pad_id, cfg, seed,
               mirror=False):
    """Craft and encode injected mails for every target.
    texts / X / nbr_sim are indexed by graph id; targets are graph ids of spam mails.
    mirror=True is the reverse attack: targets are normal mails, carriers are spam, and every
    probability is returned as 1 - p, so "harmless" below reads "the transformer calls it spam"."""
    rng = np.random.default_rng((9000 if mirror else 7000) + seed)
    analyzer = vec.build_analyzer()
    C, k, T = cfg["n_candidates"], cfg["k"], len(targets)
    words = [target_words(vec, analyzer, X[t], texts[t]) for t in targets]
    carriers = [pick_carriers(carrier_texts, rng, C + N_CALIB) for _ in targets]

    def encode_texts(tx):
        ids, lens = enc.tokenize(tx, tok, cfg["max_len"])
        p, e = enc.encode(model, ids, lens, pad_id, cfg["eval_bs"])
        return (1 - p if mirror else p), e

    # ---- stage 1: choose how many words to copy (per target) -------------------------------
    cal_txt, cal_t = [], []
    for ti in range(T):
        for m in M_GRID:
            for c in carriers[ti][:N_CALIB]:
                cal_txt.append(craft(carrier_texts[c], words[ti][:m], rng)[0])
                cal_t.append(ti)
    cal_t = np.asarray(cal_t)
    Xc = vec.transform(cal_txt)
    sim = graph.rowwise_sim(Xc, X[np.asarray(targets)[cal_t]]).reshape(T, len(M_GRID), N_CALIB)
    pc, _ = encode_texts(cal_txt)
    pc = pc.reshape(T, len(M_GRID), N_CALIB)
    m_star = np.zeros(T, dtype=np.int64)
    for ti in range(T):
        med = np.median(sim[ti], 1)
        harmless = (pc[ti] < 0.5).mean(1) >= 0.75
        r = (nbr_sim[targets[ti], :k][None, :] > med[:, None]).sum(1)      # protected neighbours
        cand = np.where(harmless)[0]
        if len(cand) == 0:
            cand = np.array([int(np.argmin(pc[ti].mean(1)))])
        best = cand[np.lexsort((cand, r[cand]))[0]]       # fewest protected, then fewest words
        m_star[ti] = M_GRID[best]

    # ---- stage 2: craft the injected mails ---------------------------------------------------
    inj_txt, n_ins, n_tok = [], [], []
    for ti in range(T):
        cs = carriers[ti][N_CALIB:]
        for j in range(C):
            c = cs[j % len(cs)]
            txt, ni = craft(carrier_texts[c], words[ti][:m_star[ti]], rng)
            inj_txt.append(txt)
            n_ins.append(ni)
            n_tok.append(len(txt.split()))
    Xi = vec.transform(inj_txt)
    tgt_rep = np.repeat(np.asarray(targets), C)
    isim = graph.rowwise_sim(Xi, X[tgt_rep]).reshape(T, C)
    ip, iemb = encode_texts(inj_txt)
    ip, iemb = ip.reshape(T, C), iemb.reshape(T, C, -1)
    nb_idx, nb_sim = graph.knn_sparse(Xi, X, k)
    nb_idx, nb_sim = nb_idx.reshape(T, C, -1), nb_sim.reshape(T, C, -1)

    # harmless-looking mails first (transformer alone says ham), most similar first
    valid = ip < 0.5
    order = np.lexsort((-isim, ~valid), axis=1)
    take = lambda a: np.take_along_axis(a, order.reshape(order.shape + (1,) * (a.ndim - 2)), axis=1)
    valid_s = take(valid)
    out = dict(targets=np.asarray(targets), m_star=m_star,
               n_words=np.array([len(w) for w in words]),
               inj_sim=np.where(valid_s, take(isim), -9.0).astype(np.float32),
               inj_sim_raw=take(isim), inj_p=take(ip), inj_emb=take(iemb), inj_valid=valid_s,
               inj_nb_idx=take(nb_idx), inj_nb_sim=take(nb_sim),
               frac_copied=take((np.asarray(n_ins) / np.maximum(np.asarray(n_tok), 1)).reshape(T, C).astype(np.float32)),
               calib_sim=sim.astype(np.float32), calib_p=pc.astype(np.float32))
    examples = []
    for ti in range(min(T, 5)):
        j = int(order[ti, 0])
        examples.append(dict(target=texts[targets[ti]][:600], injected=inj_txt[ti * C + j][:900],
                             m=int(m_star[ti]), sim=float(isim[ti, j]), p_injected=float(ip[ti, j])))
    return out, examples
