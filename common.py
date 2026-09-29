"""
common.py · utilidades compartidas por todas las fases.

Todo lo que es "medición" vive aquí, para que cada métrica tenga UNA sola
definición en todo el proyecto (antes había varias versiones del Gini).
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent


# ── Configuración y rutas ─────────────────────────────────────
def load_config(path: str | Path = ROOT / "config.yaml") -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key, rel in cfg["paths"].items():
        p = Path(rel)
        cfg["paths"][key] = p if p.is_absolute() else ROOT / p
    for key in ("processed_dir", "logs_dir", "results_dir"):
        cfg["paths"][key].mkdir(parents=True, exist_ok=True)
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.manual_seed(seed)
    except ImportError:
        pass


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: Path):
    with open(path) as f:
        return json.load(f)


# ── Métricas de precisión (por usuario) ───────────────────────
def ndcg_recall_at_k(topk: np.ndarray, truth: list[set], k: int):
    """
    topk : (n_users, k) índices de ítems recomendados, ordenados.
    truth: lista de conjuntos con los positivos de cada usuario.
    Devuelve arrays por usuario (NaN si el usuario no tiene positivos).
    """
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ndcg = np.full(len(truth), np.nan)
    recall = np.full(len(truth), np.nan)
    for u, pos in enumerate(truth):
        if not pos:
            continue
        hits = np.fromiter((i in pos for i in topk[u, :k]), dtype=float, count=k)
        dcg = (hits * discounts).sum()
        idcg = discounts[: min(len(pos), k)].sum()
        ndcg[u] = dcg / idcg
        recall[u] = hits.sum() / min(len(pos), k)
    return ndcg, recall


# ── Métricas de equidad / sesgo de popularidad (por lista) ────
def gini(values: np.ndarray) -> float:
    """Gini con orden ASCENDENTE (la corrección que ya hicimos antes)."""
    v = np.sort(np.asarray(values, dtype=float))
    n = len(v)
    if n == 0 or v.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2 * idx - n - 1).dot(v) / (n * v.sum()))


def fairness_metrics(topk: np.ndarray, n_catalog: int,
                     longtail_mask: np.ndarray, popularity: np.ndarray) -> dict:
    """
    topk          : (n_users, k) índices dentro del catálogo evaluado.
    longtail_mask : bool (n_catalog,) True si el ítem es long-tail.
    popularity    : (n_catalog,) exposición del ítem en el train, normalizada a [0,1].
    """
    exposure = np.bincount(topk.ravel(), minlength=n_catalog)
    return {
        "gini": gini(exposure),                              # ↓ mejor
        "aplt": float(longtail_mask[topk].mean()),           # ↑ mejor
        "arp": float(popularity[topk].mean()),               # ↓ mejor
        "coverage": float((exposure > 0).mean()),            # ↑ mejor
    }


# ── Diagnóstico espectral (Lin et al., WSDM 2025) ─────────────
def spectral_ratio(user_emb: np.ndarray, item_emb: np.ndarray) -> float:
    """
    σ1² / Σ σk² de la matriz de scores S = U Vᵀ sin construir S:
    los valores singulares de U Vᵀ son los de R_u R_vᵀ (QR de U y V).
    """
    _, ru = np.linalg.qr(user_emb.astype(np.float64))
    _, rv = np.linalg.qr(item_emb.astype(np.float64))
    s = np.linalg.svd(ru @ rv.T, compute_uv=False)
    s2 = s ** 2
    return float(s2[0] / s2.sum())


# ── Estadística ───────────────────────────────────────────────
def holm(pvalues: dict) -> dict:
    """Corrección de Holm-Bonferroni. Entrada y salida: {nombre: p}."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    adjusted, running = {}, 0.0
    for rank, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        adjusted[name] = running
    return adjusted


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    diffs = np.asarray(diffs, dtype=float)
    means = rng.choice(diffs, size=(n_boot, len(diffs)), replace=True).mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
