"""
faer_v2.py · utilidades del Estudio 2 (FAER v2). Ver PREREGISTRO_ANEXO_FAERv2.md.

Corrección de popularidad al ordenar (no cambia el entrenamiento):

    s'_ui = z_u(s_ui) − α · z(log(1 + pop_i))

  · z_u estandariza los puntajes de cada usuario sobre el catálogo evaluado (media 0, DE 1),
    para que α tenga la misma escala en todas las épocas y modelos.
  · z(log(1+pop)) se estandariza una sola vez sobre todos los ítems.
  · Con α = 0 el orden es idéntico al original (z_u es monótona por usuario).

En cada época, 03_train_log.py --v2 llama a epoch_metrics() y guarda, para cada α de la
grilla, NDCG y Gini de validación (deciden) y las métricas de prueba (solo se reportan).

Autoprueba en tu máquina (compara torch con una versión numpy independiente):
    python faer_v2.py --selftest
"""
from __future__ import annotations

import time

import numpy as np

from common import ndcg_recall_at_k, fairness_metrics


def alpha_tag(a: float) -> str:
    """0.25 → 'a025'. Sufijo de las columnas de cada α."""
    return f"a{int(round(a * 100)):03d}"


def zpop_vector(popularity: np.ndarray) -> np.ndarray:
    x = np.log1p(np.asarray(popularity, dtype=np.float64))
    return ((x - x.mean()) / (x.std() + 1e-12)).astype(np.float32)


# ── versión torch (la que usa el entrenamiento) ───────────────
def _zscore_t(scores):
    mu = scores.mean(1, keepdim=True)
    sd = scores.std(1, keepdim=True).clamp_min(1e-12)
    return (scores - mu) / sd


def corrected_topk_masked(U, V, users, seen_of, k, alphas, zpop_t, device, bs=1024):
    """Como models.topk_masked, pero devuelve {α: top-K} con la corrección aplicada."""
    import torch
    out = {a: [] for a in alphas}
    with torch.no_grad():
        for s in range(0, len(users), bs):
            chunk = users[s: s + bs]
            z = _zscore_t(U[torch.as_tensor(chunk, device=device)] @ V.T)
            r, c = [], []
            for row, u in enumerate(chunk):
                seen = seen_of.get(u, [])
                r.extend([row] * len(seen)); c.extend(seen)
            r_t = torch.as_tensor(r, device=device, dtype=torch.long)
            c_t = torch.as_tensor(c, device=device, dtype=torch.long)
            for a in alphas:
                sc = z - a * zpop_t
                if len(r):
                    sc[r_t, c_t] = -torch.inf
                out[a].append(torch.topk(sc, k).indices.cpu().numpy())
    return {a: np.concatenate(v) for a, v in out.items()}


def corrected_topk_catalog(U, V, users, catalog, k, alphas, zpop_t, device):
    """Como models.topk_catalog, con la corrección. Índices relativos al catálogo."""
    import torch
    with torch.no_grad():
        cat = torch.as_tensor(catalog, device=device)
        z = _zscore_t(U[torch.as_tensor(users, device=device)] @ V[cat].T)
        zp = zpop_t[cat]
        return {a: torch.topk(z - a * zp, k).indices.cpu().numpy() for a in alphas}


# ── versión numpy de referencia (solo para la autoprueba) ─────
def _ref_topk(scores, k):
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)


def _ref_masked(U, V, users, seen_of, k, alphas, zpop):
    S = U[users] @ V.T
    Z = (S - S.mean(1, keepdims=True)) / np.maximum(S.std(1, ddof=1, keepdims=True), 1e-12)
    out = {}
    for a in alphas:
        sc = Z - a * zpop
        for row, u in enumerate(users):
            sc[row, seen_of.get(u, [])] = -np.inf
        out[a] = _ref_topk(sc, k)
    return out


# ── contexto y métricas por época ─────────────────────────────
def make_context(d, val_users, val_truth, seen_of, test_users, test_items, test_truth, alphas, k):
    return {"val_users": val_users, "val_truth": val_truth, "seen_of": seen_of,
            "test_users": test_users, "test_items": test_items, "test_truth": test_truth,
            "alphas": list(alphas), "k": k, "n_items": int(d["n_items"]),
            "longtail": d["longtail"], "pop_norm": d["pop_norm"],
            "zpop": zpop_vector(d["popularity"]), "_zpop_t": {}}


def epoch_metrics(Uf, Vf, ctx, device) -> dict:
    """Métricas de validación y prueba para cada α. Devuelve columnas planas para el log."""
    import torch
    key = str(device)
    if key not in ctx["_zpop_t"]:
        ctx["_zpop_t"][key] = torch.as_tensor(ctx["zpop"], device=device)
    zp_t = ctx["_zpop_t"][key]
    k, alphas = ctx["k"], ctx["alphas"]

    val = corrected_topk_masked(Uf, Vf, ctx["val_users"], ctx["seen_of"], k, alphas, zp_t, device)
    t0 = time.perf_counter()
    tst = corrected_topk_catalog(Uf, Vf, ctx["test_users"], ctx["test_items"], k, alphas, zp_t, device)
    rerank_sec = (time.perf_counter() - t0) / len(alphas)

    ti = ctx["test_items"]
    row = {"rerank_test_seconds_per_alpha": rerank_sec}
    for a in alphas:
        tg = alpha_tag(a)
        nd, _ = ndcg_recall_at_k(val[a], ctx["val_truth"], k)
        fv = fairness_metrics(val[a], ctx["n_items"], ctx["longtail"], ctx["pop_norm"])
        row[f"val_ndcg_{tg}"] = float(np.nanmean(nd))
        row[f"val_gini_{tg}"] = fv["gini"]
        nd, rc = ndcg_recall_at_k(tst[a], ctx["test_truth"], k)
        ft = fairness_metrics(tst[a], len(ti), ctx["longtail"][ti], ctx["pop_norm"][ti])
        row[f"test_ndcg_{tg}"] = float(np.nanmean(nd))
        row[f"test_recall_{tg}"] = float(np.nanmean(rc))
        for name, v in ft.items():
            row[f"test_{name}_{tg}"] = v
    return row


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        import torch
        rng = np.random.default_rng(0)
        nu, ni, dim, k = 300, 500, 16, 10
        U, V = rng.normal(size=(nu, dim)).astype(np.float32), rng.normal(size=(ni, dim)).astype(np.float32)
        pop = rng.zipf(1.8, ni).clip(1, 1000)
        zp = zpop_vector(pop)
        users = np.arange(0, nu, 3)
        seen = {u: rng.choice(ni, 20, replace=False) for u in users}
        alphas = [0.0, 0.1, 0.25, 0.5, 1.0]
        dev = torch.device("cpu")
        got = corrected_topk_masked(torch.as_tensor(U), torch.as_tensor(V), users, seen, k, alphas,
                                    torch.as_tensor(zp), dev, bs=37)
        ref = _ref_masked(U, V, users, seen, k, alphas, zp)
        same = {a: float((got[a] == ref[a]).mean()) for a in alphas}
        leaked = any(np.isin(got[a][i], seen[u]).any() for a in alphas for i, u in enumerate(users))
        base = (U[users] @ V.T)
        for i, u in enumerate(users):
            base[i, seen[u]] = -np.inf
        a0_same = float((got[0.0] == _ref_topk(base, k)).mean())
        print("coincidencia torch vs numpy por α:", same)
        print("α=0 da el mismo orden que sin corregir:", a0_same)
        print("algún ítem ya visto en las listas:", leaked)
        ok = min(same.values()) > 0.999 and a0_same > 0.999 and not leaked
        print("AUTOPRUEBA", "OK" if ok else "FALLA")
