"""
study3.py · utilidades del Estudio 3 (prueba de frontera). Ver PREREGISTRO_ANEXO_ESTUDIO3.md.

  · nombres de corridas:  results/logs_v3/{variante}_hp{valor}_seed{s}.csv
  · lista de corridas de cada bloque (selección / evaluación)
  · la frontera de `bpr` (sección 5 del anexo): dado el Gini de un método, qué NDCG tiene `bpr`
    cuando alcanza ese mismo Gini en su propia trayectoria

Este módulo no decide nada por sí solo: quien lo llama elige si mira validación o prueba
(argumento `split`). 14_study3_select.py solo lo llama con validación.

Uso (lo usa run_study3.sh):
    python study3.py --list select     # una línea "variante hp semilla" por corrida de selección
    python study3.py --list eval       # igual para evaluación (necesita results/14_selection.json)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ── nombres ───────────────────────────────────────────────────
def hp_tag(hp) -> str:
    """0.25 → '0.25' · 1e-4 → '0.0001' · None → 'none'."""
    return "none" if hp is None else f"{float(hp):g}"


def run_tag(variant: str, hp, seed: int) -> str:
    return f"{variant}_hp{hp_tag(hp)}_seed{seed}"


def grid(S3: dict, variant: str) -> list:
    """Valores del hiperparámetro de una variante; [None] si no tiene grilla."""
    return list(S3["grids"].get(variant, [None]))


def selection_runs(S3: dict) -> list[tuple]:
    return [(v, hp, s) for v in S3["arms"] for hp in grid(S3, v) for s in S3["selection_seeds"]]


def evaluation_runs(S3: dict, selection: dict) -> list[tuple]:
    """Solo el valor elegido de cada método. El orden intercala los brazos dentro de cada semilla."""
    return [(v, selection["chosen"].get(v), s) for s in S3["evaluation_seeds"] for v in S3["arms"]]


def load_log(logs_dir, variant: str, hp, seed: int, epochs: int | None = None, cols=()):
    """Log de una corrida, o None si no existe, está incompleto o le faltan columnas."""
    f = logs_dir / f"{run_tag(variant, hp, seed)}.csv"
    if not f.exists():
        return None
    df = pd.read_csv(f)
    if epochs is not None and len(df) != epochs:
        return None
    if any(c not in df for c in cols) or not np.isfinite(df[list(cols)].values).all():
        return None
    return df


# ── la frontera de bpr (anexo, sección 5) ─────────────────────
def frontier_ref(ref_gini: np.ndarray, ref_ndcg: np.ndarray, start: int, g_m: float):
    """
    ref_gini, ref_ndcg : trayectoria por época de la referencia (índice 0 = época 1).
    start              : índice de la época donde empieza la frontera (pico del Gini de validación).
    g_m                : Gini del método.
    Devuelve (NDCG de referencia, época de referencia —fraccionaria, base 1—, caso):
      'inside'  la referencia cruza g_m: interpolación lineal en el Gini entre e*−1 y e*
      'at_peak' la referencia ya está en g_m o por debajo al empezar la frontera: se usa ese punto
      'beyond'  la referencia nunca alcanza g_m: se usa su última época ("fuera de la frontera")
    """
    ref_gini, ref_ndcg = np.asarray(ref_gini, float), np.asarray(ref_ndcg, float)
    if ref_gini[start] <= g_m:
        return float(ref_ndcg[start]), float(start + 1), "at_peak"
    hit = np.where(ref_gini[start:] <= g_m)[0]
    if len(hit) == 0:
        return float(ref_ndcg[-1]), float(len(ref_gini)), "beyond"
    j = start + int(hit[0])                                  # primera época (índice) con Gini ≤ g_m
    t = (ref_gini[j - 1] - g_m) / (ref_gini[j - 1] - ref_gini[j])
    return float(ref_ndcg[j - 1] + t * (ref_ndcg[j] - ref_ndcg[j - 1])), float(j + t), "inside"


def frontier_row(method: pd.DataFrame, ref: pd.DataFrame, epoch: int, split: str) -> dict:
    """
    Compara un método en `epoch` con la frontera de la referencia de la MISMA semilla.
    split = 'val' o el conjunto de prueba: qué columnas {split}_gini y {split}_ndcg se usan.
    El inicio de la frontera se fija SIEMPRE con el Gini de validación de la referencia.
    """
    start = int(np.argmax(ref.val_gini.values))
    g_m = float(method[f"{split}_gini"].iloc[epoch - 1])
    n_m = float(method[f"{split}_ndcg"].iloc[epoch - 1])
    n_ref, e_ref, case = frontier_ref(ref[f"{split}_gini"].values, ref[f"{split}_ndcg"].values, start, g_m)
    return {"gini": g_m, "ndcg": n_m, "ndcg_ref": n_ref, "epoch_ref": e_ref, "case": case,
            "rel": (n_m - n_ref) / n_ref if n_ref else np.nan,
            "ref_gini_same_epoch": float(ref[f"{split}_gini"].iloc[epoch - 1]),
            "frontier_start_epoch": start + 1}


def value_at(series: np.ndarray, epoch_frac: float) -> float:
    """Valor de una curva acumulada (energía, segundos) en una época fraccionaria."""
    series = np.asarray(series, float)
    return float(np.interp(epoch_frac, np.arange(1, len(series) + 1), series))


if __name__ == "__main__":
    import argparse

    from common import load_config, load_json

    ap = argparse.ArgumentParser()
    ap.add_argument("--list", choices=["select", "eval"], required=True)
    block = ap.parse_args().list
    cfg = load_config()
    S3 = cfg["study3"]
    if block == "select":
        runs = selection_runs(S3)
    else:
        f = cfg["paths"]["results_dir"] / "14_selection.json"
        if not f.exists():
            raise SystemExit("Falta results/14_selection.json: primero la selección (semillas "
                             f"{S3['selection_seeds'][0]}–{S3['selection_seeds'][-1]}).")
        runs = evaluation_runs(S3, load_json(f))
    for v, hp, s in runs:
        print(v, hp_tag(hp), s)
