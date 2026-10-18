"""
study4.py · métricas por época del Estudio 4 (KuaiRand-Pure). Ver PREREGISTRO_ANEXO_ESTUDIO4.md, sección 4.

  · validación: igual que en KuaiRec (top-10 de todo el catálogo, ocultando el entrenamiento)
  · prueba, equidad: Gini@10, cobertura, APLT y ARP del top-10 de todo el catálogo, ocultando los
    positivos de entrenamiento, para TODOS los usuarios de prueba con historial
  · prueba, precisión (principal): NDCG@10 ordenando SOLO los videos mostrados al azar a cada usuario,
    para los usuarios con al menos un positivo en la prueba
  · prueba, precisión (descriptivo): NDCG@10 del top-10 de todo el catálogo
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from common import ndcg_recall_at_k, fairness_metrics, spectral_ratio
from models import topk_masked


def make_context(d, k: int, device) -> dict:
    import torch
    train_items_of = pd.Series(d["train_i"]).groupby(d["train_u"]).apply(np.array).to_dict()
    val_truth_s = pd.Series(d["val_i"]).groupby(d["val_u"]).apply(set)
    test_users = d["test_users"]
    pos = d["test_pos"]
    truth_s = pd.Series(d["test_i"][pos]).groupby(d["test_u"][pos]).apply(set)
    # candidatos aleatorios solo de usuarios con algún positivo, ordenados por usuario
    keep = np.isin(d["test_u"], d["test_ndcg_users"])
    tu, ti, tp = d["test_u"][keep], d["test_i"][keep], pos[keep]
    order = np.argsort(tu, kind="stable")
    tu, ti, tp = tu[order], ti[order], tp[order]
    users, starts, counts = np.unique(tu, return_index=True, return_counts=True)
    npos = np.add.reduceat(tp.astype(float), starts)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    idcg = np.array([disc[: int(min(n, k))].sum() for n in npos])
    return {"k": k, "n_items": int(d["n_items"]), "longtail": d["longtail"], "pop_norm": d["pop_norm"],
            "train_items_of": train_items_of,
            "val_users": val_truth_s.index.values, "val_truth": list(val_truth_s.values),
            "test_users": test_users, "test_truth": [truth_s.get(u, set()) for u in test_users],
            "tu": tu, "tp": tp, "starts": starts, "counts": counts, "idcg": idcg, "rand_users": users,
            "tu_t": torch.as_tensor(tu, dtype=torch.long, device=device),
            "ti_t": torch.as_tensor(ti, dtype=torch.long, device=device)}


def random_ndcg(Uf, Vf, ctx) -> np.ndarray:
    """NDCG@k de cada usuario ordenando solo sus videos mostrados al azar."""
    import torch
    with torch.no_grad():
        s = (Uf[ctx["tu_t"]] * Vf[ctx["ti_t"]]).sum(1).cpu().numpy()
    order = np.lexsort((-s, ctx["tu"]))                 # por usuario y, dentro, por puntaje descendente
    rank = np.arange(len(order)) - np.repeat(ctx["starts"], ctx["counts"])
    gain = ctx["tp"][order] * (rank < ctx["k"]) / np.log2(rank + 2)
    return np.add.reduceat(gain, ctx["starts"]) / ctx["idcg"]


def epoch_metrics(Uf, Vf, ctx, device) -> tuple[dict, np.ndarray]:
    k = ctx["k"]
    top_v = topk_masked(Uf, Vf, ctx["val_users"], ctx["train_items_of"], k, device)
    nd_v, rc_v = ndcg_recall_at_k(top_v, ctx["val_truth"], k)
    fair_v = fairness_metrics(top_v, ctx["n_items"], ctx["longtail"], ctx["pop_norm"])
    top_t = topk_masked(Uf, Vf, ctx["test_users"], ctx["train_items_of"], k, device)
    fair_t = fairness_metrics(top_t, ctx["n_items"], ctx["longtail"], ctx["pop_norm"])
    nd_full, _ = ndcg_recall_at_k(top_t, ctx["test_truth"], k)
    nd_r = random_ndcg(Uf, Vf, ctx)
    row = {"val_ndcg": np.nanmean(nd_v), "val_recall": np.nanmean(rc_v),
           **{f"val_{m}": v for m, v in fair_v.items()},
           "test_ndcg": float(nd_r.mean()),                  # principal: entre los videos aleatorios
           "test_ndcg_full_catalog": float(np.nanmean(nd_full)),   # descriptivo
           **{f"test_{m}": v for m, v in fair_t.items()},
           "spectral_ratio": spectral_ratio(Uf.cpu().numpy(), Vf.cpu().numpy())}
    return row, nd_r.astype(np.float32)
