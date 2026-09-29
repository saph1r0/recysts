"""
models.py · modelos y utilidades de entrenamiento compartidas (fases 4 y 5b).

  MF        factorización de matrices con pérdida BPR (Rendle et al. 2009)
  LightGCN  propagación en grafo normalizado (He et al. 2020)
  LoRAItems adaptador de bajo rango REAL sobre los embeddings de ítems:
            la tabla base queda congelada y solo se entrenan A y B
            (corrige el error anterior, donde también se entrenaba la tabla completa)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def pick_device(want: str, model_name: str = "mf") -> torch.device:
    if want == "mps" and not torch.backends.mps.is_available():
        want = "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        want = "cpu"
    if model_name == "lightgcn" and want == "mps":
        want = "cpu"          # operaciones dispersas más estables en CPU
    return torch.device(want)


class MF(nn.Module):
    def __init__(self, n_u, n_i, dim):
        super().__init__()
        self.user = nn.Embedding(n_u, dim)
        self.item = nn.Embedding(n_i, dim)
        nn.init.normal_(self.user.weight, std=0.1)
        nn.init.normal_(self.item.weight, std=0.1)

    def final(self):
        return self.user.weight, self.item.weight

    def ego(self, u, i, j):
        return self.user(u), self.item(i), self.item(j)


class LightGCN(MF):
    def __init__(self, n_u, n_i, dim, layers, adj):
        super().__init__(n_u, n_i, dim)
        self.layers, self.adj, self.n_u = layers, adj, n_u

    def final(self):
        e = torch.cat([self.user.weight, self.item.weight])
        out = [e]
        for _ in range(self.layers):
            e = torch.sparse.mm(self.adj, e)
            out.append(e)
        e = torch.stack(out).mean(0)
        return e[: self.n_u], e[self.n_u:]


def norm_adj(n_u, n_i, u, i, device):
    rows = np.concatenate([u, i + n_u])
    cols = np.concatenate([i + n_u, u])
    deg = np.bincount(rows, minlength=n_u + n_i).astype(np.float32)
    dinv = np.power(np.maximum(deg, 1), -0.5)
    vals = dinv[rows] * dinv[cols]
    idx = torch.tensor(np.vstack([rows, cols]), dtype=torch.long)
    return torch.sparse_coo_tensor(idx, torch.tensor(vals), (n_u + n_i,) * 2).coalesce().to(device)


class LoRAItems(nn.Module):
    """
    Ítem i del grupo g:  v_i = v_i^base + A_g[i] · B_g   (rango r_g; r_g = 0 → sin adaptador)
    · v^base congelado (buffer, no es parámetro)
    · B_g empieza en cero → al inicio el modelo es idéntico al base (como en Hu et al. 2022)
    · escala 1 para todos los rangos, para no confundir rango con tasa de aprendizaje
    · los usuarios se afinan igual en todos los brazos (misma condición para todos)
    """

    def __init__(self, base_user: torch.Tensor, base_item: torch.Tensor,
                 groups: np.ndarray, ranks: dict[int, int]):
        super().__init__()
        n_i, dim = base_item.shape
        self.user = nn.Embedding.from_pretrained(base_user.clone(), freeze=False)
        self.register_buffer("base_item", base_item.clone())
        self.register_buffer("group", torch.as_tensor(groups, dtype=torch.long))
        self.A, self.B = nn.ParameterDict(), nn.ParameterDict()
        for g, r in ranks.items():
            members = np.where(groups == g)[0]          # mismo orden que group == g
            if r > 0 and len(members) > 0:
                self.A[str(g)] = nn.Parameter(torch.randn(len(members), r) * 0.01)
                self.B[str(g)] = nn.Parameter(torch.zeros(r, dim))

    def item_matrix(self):
        v = self.base_item.clone()
        for g in self.A.keys():
            mask = self.group == int(g)
            v[mask] = v[mask] + self.A[g] @ self.B[g]
        return v

    def final(self):
        return self.user.weight, self.item_matrix()

    def ego(self, u, i, j):
        V = self.item_matrix()
        return self.user(u), V[i], V[j]

    def adapter_params(self) -> int:
        return sum(p.numel() for p in list(self.A.values()) + list(self.B.values()))


def bpr_epoch(model, opt, u_all, i_all, n_items, batch_size, l2, gen, device) -> float:
    model.train()
    perm = torch.as_tensor(gen.permutation(len(u_all)))
    neg_all = torch.as_tensor(gen.integers(0, n_items, len(u_all)), dtype=torch.long)
    total = 0.0
    for s in range(0, len(perm), batch_size):
        b = perm[s: s + batch_size]
        u, i, j = u_all[b].to(device), i_all[b].to(device), neg_all[b].to(device)
        U, V = model.final()
        pos = (U[u] * V[i]).sum(-1)
        neg = (U[u] * V[j]).sum(-1)
        eu, ei, ej = model.ego(u, i, j)
        reg = (eu.pow(2).sum() + ei.pow(2).sum() + ej.pow(2).sum()) / (2 * len(b))
        loss = -torch.nn.functional.logsigmoid(pos - neg).mean() + l2 * reg
        opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item() * len(b)
    if device.type == "mps":
        torch.mps.synchronize()
    return total / len(u_all)


@torch.no_grad()
def topk_masked(U, V, users, seen_of: dict, k: int, device, bs: int = 1024):
    """Top-K sobre todo el catálogo, ocultando lo que el usuario ya vio en el train."""
    tops = []
    for s in range(0, len(users), bs):
        chunk = users[s: s + bs]
        scores = U[torch.as_tensor(chunk, device=device)] @ V.T
        r, c = [], []
        for row, u in enumerate(chunk):
            seen = seen_of.get(u, [])
            r.extend([row] * len(seen)); c.extend(seen)
        if r:
            scores[torch.as_tensor(r, device=device), torch.as_tensor(c, device=device)] = -torch.inf
        tops.append(torch.topk(scores, k).indices.cpu().numpy())
    return np.concatenate(tops)


@torch.no_grad()
def topk_catalog(U, V, users, catalog, k: int, device):
    """Top-K restringido a un catálogo (la small matrix): índices relativos al catálogo."""
    scores = U[torch.as_tensor(users, device=device)] @ V[torch.as_tensor(catalog, device=device)].T
    return torch.topk(scores, k).indices.cpu().numpy()
