"""Text graph: TF-IDF / embedding similarity and k-nearest-neighbour search on the GPU."""
import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from .utils import DEVICE


def build_tfidf(texts, max_features=50000):
    vec = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english",
                          max_features=max_features, dtype=np.float32)
    X = vec.fit_transform(texts).tocsr()
    return vec, X


def _to_torch(X: sp.csr_matrix):
    X = X.tocoo()
    i = torch.from_numpy(np.vstack([X.row, X.col]).astype(np.int64))
    return torch.sparse_coo_tensor(i, torch.from_numpy(X.data.astype(np.float32)), X.shape).coalesce().to(DEVICE)


@torch.no_grad()
def knn_sparse(Xq: sp.csr_matrix, Xdb: sp.csr_matrix, K: int, exclude_self=False, chunk=1024):
    """Top-K cosine neighbours of each query row among db rows (rows are L2-normalised).
    -> (idx [nq,K] int32, sims [nq,K] float32), sorted by decreasing similarity."""
    db = _to_torch(Xdb)
    nq, K = Xq.shape[0], min(K, Xdb.shape[0] - int(exclude_self))
    idx = np.zeros((nq, K), dtype=np.int32)
    sims = np.zeros((nq, K), dtype=np.float32)
    for s in range(0, nq, chunk):
        q = torch.from_numpy(Xq[s:s + chunk].toarray()).to(DEVICE)       # [c, V]
        S = torch.sparse.mm(db, q.T).T                                    # [c, ndb]
        if exclude_self:
            r = torch.arange(S.shape[0], device=DEVICE)
            S[r, r + s] = -1.0
        v, i = S.topk(K, dim=1)
        idx[s:s + chunk], sims[s:s + chunk] = i.cpu().numpy(), v.cpu().numpy()
        del q, S, v, i
    del db
    torch.cuda.empty_cache()
    return idx, sims


@torch.no_grad()
def knn_dense(Eq: np.ndarray, Edb: np.ndarray, K: int, exclude_self=False, chunk=4096):
    """Same as knn_sparse for dense embeddings (cosine)."""
    db = torch.nn.functional.normalize(torch.from_numpy(Edb.astype(np.float32)).to(DEVICE), dim=1)
    nq, K = Eq.shape[0], min(K, Edb.shape[0] - int(exclude_self))
    idx = np.zeros((nq, K), dtype=np.int32)
    sims = np.zeros((nq, K), dtype=np.float32)
    for s in range(0, nq, chunk):
        q = torch.nn.functional.normalize(torch.from_numpy(Eq[s:s + chunk].astype(np.float32)).to(DEVICE), dim=1)
        S = q @ db.T
        if exclude_self:
            r = torch.arange(S.shape[0], device=DEVICE)
            S[r, r + s] = -1.0
        v, i = S.topk(K, dim=1)
        idx[s:s + chunk], sims[s:s + chunk] = i.cpu().numpy(), v.cpu().numpy()
        del q, S, v, i
    del db
    torch.cuda.empty_cache()
    return idx, sims


def rowwise_sim(A: sp.csr_matrix, B: sp.csr_matrix) -> np.ndarray:
    """Cosine similarity between matching rows of two L2-normalised sparse matrices."""
    return np.asarray(A.multiply(B).sum(1)).ravel().astype(np.float32)
