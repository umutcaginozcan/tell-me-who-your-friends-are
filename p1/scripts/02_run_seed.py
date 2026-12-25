"""Everything that needs the encoder on the GPU, for one (dataset, seed, label rate):
fine-tune -> encode graph mails -> [main setting] craft + encode injected mails -> GraphTeacher-style run.
Outputs are cached in artifacts/; all later analysis runs on these caches."""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import ROOT, attack, data, graph
from gnnspam import encoder as enc
from gnnspam.utils import DEVICE, art_dir, load_cfg, seed_all, timed


def tokens(name, df, tok, max_len):
    f = ROOT / "data" / "processed" / f"{name}_tok{max_len}.npz"
    if f.exists():
        z = np.load(f)
        return z["ids"], z["lens"]
    with timed("tokenize"):
        ids, lens = enc.tokenize(df["text"].tolist(), tok, max_len)
    np.savez(f, ids=ids, lens=lens)
    return ids, lens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rate", type=float, default=None)
    ap.add_argument("--no-attack", action="store_true")
    ap.add_argument("--no-gt", action="store_true")
    ap.add_argument("--max-docs", type=int, default=None, help="smoke runs")
    ap.add_argument("--tag", default="")
    ap.add_argument("--encoder", default=None, help="other encoder than the config's, stored separately")
    ap.add_argument("--reverse", action="store_true", help="also craft the ham -> spam attack")
    a = ap.parse_args()
    cfg = load_cfg(a.dataset)
    rate = a.rate if a.rate is not None else cfg["main_rate"]
    name = a.dataset + a.tag
    enc_tag = a.encoder.replace("/", "_") if a.encoder and a.encoder != cfg["encoder"] else ""
    cfg["encoder"] = a.encoder or cfg["encoder"]
    out = art_dir(name, a.seed, rate, enc_tag)
    if (out / "done.json").exists():
        print("already done:", out)
        return
    t_start = time.time()
    seed_all(a.seed)
    df = data.load(a.dataset)
    y_all = df["label"].to_numpy()
    split_all = data.make_split(y_all, a.seed, rate, cfg["n_carriers"], cfg["test_frac"], cfg["val_frac"], a.max_docs,
                                cfg.get("n_spam_carriers", 0))
    gidx = np.where(split_all >= data.TEST)[0]              # graph mails (everything but carriers)
    cidx = np.where(split_all == data.CARRIER)[0]
    split, y = split_all[gidx], y_all[gidx]
    texts = df["text"].to_numpy()[gidx].tolist()
    tok = enc.get_tokenizer(cfg["encoder"])
    ids_all, lens_all = tokens(a.dataset + (f"_{enc_tag}" if enc_tag else ""), df, tok, cfg["max_len"])
    ids, lens = ids_all[gidx], lens_all[gidx]

    # ---- text graph (depends on the seed only) ----------------------------------------------
    gdir = art_dir(name, a.seed)
    if (gdir / "graph.npz").exists():
        z = np.load(gdir / "graph.npz")
        nbr_idx, nbr_sim = z["nbr_idx"], z["nbr_sim"]
        X = sp.load_npz(gdir / "tfidf.npz")
        vec = pickle.load(open(gdir / "vec.pkl", "rb"))
        assert np.array_equal(z["gidx"], gidx)
    else:
        with timed("tfidf"):
            vec, X = graph.build_tfidf(texts, cfg["tfidf_max_features"])
        with timed("knn_tfidf", gpu=True):
            nbr_idx, nbr_sim = graph.knn_sparse(X, X, cfg["knn_K"], exclude_self=True)
        np.savez(gdir / "graph.npz", nbr_idx=nbr_idx, nbr_sim=nbr_sim, gidx=gidx)
        sp.save_npz(gdir / "tfidf.npz", X)
        pickle.dump(vec, open(gdir / "vec.pkl", "wb"))

    train = np.where(split == data.TRAIN)[0]
    test = np.where(split == data.TEST)[0]
    print(f"graph mails {len(gidx)}  labeled {len(train)}  test {len(test)}  carriers {len(cidx)}", flush=True)

    # ---- transformer ----------------------------------------------------------------------
    model = enc.new_model(cfg["encoder"])
    with timed("finetune", gpu=True):
        enc.fine_tune(model, ids, lens, y, train, tok.pad_token_id, cfg, a.seed)
    torch.cuda.empty_cache()
    with timed("encode_graph", gpu=True):
        t0 = time.time()
        p, emb = enc.encode(model, ids, lens, tok.pad_token_id, cfg["eval_bs"])
        print(f"  encode speed {len(lens) / (time.time() - t0):.0f} mails/s")
    acc = float(((p[test] >= 0.5) == y[test]).mean())
    print(f"transformer test acc {acc:.4f}", flush=True)
    np.savez(out / "enc.npz", p=p, emb=emb, y=y, split=split)

    info = dict(acc_transformer=acc, n_graph=len(gidx), n_train=len(train))
    # ---- attack ---------------------------------------------------------------------------
    if not a.no_attack:
        rng = np.random.default_rng(500 + a.seed)
        spam_test = test[y[test] == 1]
        rnd = rng.choice(spam_test, size=min(cfg["n_targets_random"], len(spam_test)), replace=False)
        hard = np.setdiff1d(spam_test[p[spam_test] < 0.9], rnd)
        hard = rng.permutation(hard)[:cfg["n_targets_rescued"]]
        targets = np.concatenate([rnd, hard])
        stratum = np.array([0] * len(rnd) + [1] * len(hard))
        carrier_texts = df["text"].to_numpy()[cidx].tolist()
        with timed("attack", gpu=True):
            res, examples = attack.run_attack(texts, carrier_texts, vec, X, nbr_sim, targets, model, tok,
                                              tok.pad_token_id, cfg, a.seed)
        np.savez(out / "attack.npz", stratum=stratum, **res)
        json.dump(examples, open(out / "attack_examples.json", "w", encoding="utf-8"), indent=1)
        info["n_targets"] = int(len(targets))
        print(f"attack: {len(targets)} targets, harmless share {res['inj_valid'].mean():.3f}, "
              f"median sim {np.median(res['inj_sim_raw']):.3f}", flush=True)
    if a.reverse:
        rng = np.random.default_rng(600 + a.seed)
        ham_test = test[y[test] == 0]
        rnd = rng.choice(ham_test, size=min(cfg["n_targets_random"], len(ham_test)), replace=False)
        hard = rng.permutation(np.setdiff1d(ham_test[p[ham_test] > 0.1], rnd))[:cfg["n_targets_rescued"]]
        targets = np.concatenate([rnd, hard])
        spam_texts = df["text"].to_numpy()[split_all == data.SPAM_CARRIER].tolist()
        with timed("attack_reverse", gpu=True):
            res, examples = attack.run_attack(texts, spam_texts, vec, X, nbr_sim, targets, model, tok,
                                              tok.pad_token_id, cfg, a.seed, mirror=True)
        np.savez(out / "attack_rev.npz", stratum=np.array([0] * len(rnd) + [1] * len(hard)), **res)
        json.dump(examples, open(out / "attack_rev_examples.json", "w", encoding="utf-8"), indent=1)
        print(f"reverse attack: {len(targets)} targets, spam-looking share {res['inj_valid'].mean():.3f}", flush=True)
    del model
    torch.cuda.empty_cache()

    # ---- GraphTeacher-style (graph only during training, single-instance inference) ---------
    if not a.no_gt:
        seed_all(a.seed)
        in_train_graph = (split == data.TRAIN) | (split == data.UNLAB)
        nbrs = [nbr_idx[i, :20][in_train_graph[nbr_idx[i, :20]]][:10] for i in range(len(gidx))]
        model = enc.new_model(cfg["encoder"])
        with timed("finetune_graphteacher", gpu=True):
            enc.fine_tune_graph_teacher(model, ids, lens, y, train, nbrs, tok.pad_token_id, cfg, a.seed)
        ev = np.where((split == data.TEST) | (split == data.VAL))[0]
        with timed("encode_graphteacher", gpu=True):
            pg, _ = enc.encode(model, ids[ev], lens[ev], tok.pad_token_id, cfg["eval_bs"])
        p_gt = np.full(len(gidx), np.nan, dtype=np.float32)
        p_gt[ev] = pg
        np.savez(out / "gt.npz", p=p_gt)
        info["acc_graphteacher"] = float(((p_gt[test] >= 0.5) == y[test]).mean())
        print(f"graphteacher test acc {info['acc_graphteacher']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()

    info["seconds"] = round(time.time() - t_start, 1)
    info["gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if DEVICE.type == "cuda" else 0
    json.dump(info, open(out / "done.json", "w"), indent=1)
    print("done", info, flush=True)


if __name__ == "__main__":
    main()
