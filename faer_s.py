"""
faer_s.py · Estudio 5 · FAER-S: FAER como criterio de SELECCIÓN DE CHECKPOINT, no de parada.
Ver PREREGISTRO_ANEXO_ESTUDIO5.md.

Por qué: en los Estudios 1 y 4 el Gini de prueba es casi una función de la época
(ρ ≈ −1 tras el pico), así que una regla de parada solo elige un punto de la curva.
Lo que sí se puede hacer gratis es elegir, entre las épocas que Patience YA entrenó
(misma energía), el checkpoint más equilibrado entre precisión y equidad.

Regla (todo con validación; la prueba solo se reporta):
  1. t = época en que Patience para (épocas entrenadas; la energía es la de Patience).
  2. Dominio admisible D = épocas e con p ≤ e ≤ t, donde p = época del pico de Gini de
     validación entre 1 y t (salvaguarda del Estudio 2: antes del pico el modelo es casi
     aleatorio), y NDCG_val(e) ≥ piso · máx_{1..t} NDCG_val.
  3. Normalización min–max empírica sobre D (Kpatcha 2025, Ec. 1–2):
       a_n = (NDCG_val − min_D) / (max_D − min_D)
       f_n = ((1 − Gini_val) − min_D) / (max_D − min_D)
  4. Punto ideal = mejor valor observado (z_n = 1, Kpatcha §5.3) y objetivo de la Ec. 3:
       F(e) = w_a · |a_n − 1| + w_f · |f_n − 1|
     Se elige argmin F; empate → mayor NDCG_val, y luego la época más temprana.
La época de Patience (máx. NDCG_val) siempre es admisible, así que D nunca está vacío.

Autoprueba:  python faer_s.py --selftest
"""
from __future__ import annotations

import numpy as np


def rule_patience(v, p):                      # copia literal de 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


def _minmax(x):
    lo, hi = np.min(x), np.max(x)
    return np.ones_like(x) if hi - lo < 1e-15 else (x - lo) / (hi - lo)


def select_checkpoint(val_ndcg, val_gini, stop, floor=0.95, w_acc=0.5, w_fair=0.5):
    """Devuelve (época elegida, detalle). `stop` = épocas entrenadas (1-indexado)."""
    v = np.asarray(val_ndcg, dtype=float)[:stop]
    g = np.asarray(val_gini, dtype=float)[:stop]
    peak = int(np.argmax(g)) + 1                             # pico de Gini de validación
    ep = np.arange(1, stop + 1)
    ok = (ep >= peak) & (v >= floor * v.max())
    ok[int(np.argmax(v))] = True                             # la época de Patience siempre entra
    idx = np.where(ok)[0]
    a_n, f_n = _minmax(v[idx]), _minmax(1 - g[idx])
    F = w_acc * np.abs(a_n - 1) + w_fair * np.abs(f_n - 1)
    order = np.lexsort((idx, -v[idx], F))                    # F ↑, luego NDCG ↓, luego época ↑
    chosen = int(idx[order[0]]) + 1
    return chosen, {"gini_peak_epoch": peak, "n_admissible": int(len(idx)), "F": float(F[order[0]])}


def faer_s(df, patience=10, floor=0.95, w_acc=0.5, w_fair=0.5):
    """Aplica Patience y FAER-S a un log por época. Devuelve stop, época de Patience y de FAER-S."""
    stop, used = rule_patience(df["val_ndcg"].values, patience)
    chosen, info = select_checkpoint(df["val_ndcg"].values, df["val_gini"].values, stop, floor, w_acc, w_fair)
    return {"stop_epoch": stop, "patience_epoch": used, "faer_s_epoch": chosen, **info}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        ok = True
        # 1) curva sintética: equidad crece siempre, precisión con pico en 30
        e = np.arange(1, 61)
        ndcg = 0.02 - 0.00002 * (e - 30) ** 2
        gini = np.r_[np.linspace(0.6, 0.99, 10), 0.99 - 0.001 * np.arange(50)]
        ch, info = select_checkpoint(ndcg, gini, stop=40, floor=0.95)
        lim = 0.95 * ndcg[:40].max()
        print("pico Gini", info["gini_peak_epoch"], "| elegida", ch, "| admisibles", info["n_admissible"])
        ok &= info["gini_peak_epoch"] == 10 and ndcg[ch - 1] >= lim and ch >= 30   # más tarde que Patience
        # 2) piso 1.0 → solo la época de Patience
        ch1, _ = select_checkpoint(ndcg, gini, stop=40, floor=1.0)
        ok &= ch1 == 30
        # 3) pesos solo de precisión → época de Patience
        ch2, _ = select_checkpoint(ndcg, gini, stop=40, floor=0.95, w_acc=1.0, w_fair=0.0)
        ok &= ch2 == 30
        # 4) nunca elige antes del pico ni después de stop
        rng = np.random.default_rng(0)
        for _ in range(500):
            n = rng.normal(0.02, 0.003, 80); g = rng.uniform(0.9, 1.0, 80); t = int(rng.integers(5, 81))
            c, inf = select_checkpoint(n, g, t)
            ok &= (c <= t) and (c >= min(inf["gini_peak_epoch"], int(np.argmax(n[:t])) + 1))
        print("AUTOPRUEBA", "OK" if ok else "FALLA")
        raise SystemExit(0 if ok else 1)
