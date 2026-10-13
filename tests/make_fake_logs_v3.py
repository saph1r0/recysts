"""
tests/make_fake_logs_v3.py · curvas FALSAS del Estudio 3 para probar 14 y 15 sin entrenar.
Nunca usar en el paper. Solo corre si config.yaml apunta a datos sintéticos.

Cada brazo recorre la MISMA curva que bpr (con la forma observada en el Estudio 1), salvo:
  popneg, bpr_nol2  sin efecto: igual que bpr más ruido            → no deben ganar
  resn              "cambia precisión por equidad": avanza más rápido por la curva pero
                    pierde NDCG respecto a la frontera             → H8 sí, H9 no
  prism             ganador de verdad: menos Gini y MÁS NDCG que bpr al mismo Gini → H8 y H9
Con --null todos los brazos son "sin efecto": el test no debe declarar ningún ganador.

Uso: python tests/make_fake_logs_v3.py [--null]
"""
import argparse, sys, zlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import load_config
from study3 import grid, run_tag

ap = argparse.ArgumentParser(); ap.add_argument("--null", action="store_true")
NULL = ap.parse_args().null
cfg = load_config(); P, T, S3 = cfg["paths"], cfg["training"], cfg["study3"]
if "synthetic" not in str(P["raw_dir"]):
    raise SystemExit("Solo se generan logs falsos si raw_dir apunta a datos sintéticos (en una COPIA del proyecto).")
E = T["max_epochs"]; ep = np.arange(1, E + 1)
P["logs_v3_dir"].mkdir(parents=True, exist_ok=True)


def curve(t, r, ndcg_gain=1.0):
    after = lambda t0, tau: 1 - np.exp(-np.maximum(t - t0, 0) / tau)
    rise = 1 - np.exp(-t / 1.5)
    g_t = 0.48 + 0.517 * rise - 0.06 * after(8, 80) + r.normal(0, 0.0004, len(t))
    g_v = 0.53 + 0.467 * rise - 0.13 * after(8, 80) + r.normal(0, 0.0004, len(t))
    n_t = (0.62 * (1 - np.exp(-t / 3)) - 0.19 * after(13, 90)) * ndcg_gain + r.normal(0, 0.004, len(t))
    n_v = (0.021 * (1 - np.exp(-t / 18)) - 0.006 * after(47, 100)) * ndcg_gain + r.normal(0, 0.0003, len(t))
    return g_t, g_v, n_t, n_v


def effect(variant, hp):
    """(velocidad por la curva, factor de NDCG) de cada brazo."""
    if NULL or variant in ("bpr", "bpr_nol2", "popneg"):
        return 1.0, 1.0
    if variant == "resn":
        k = 1.0 + 0.4 * (np.log10(hp) + 4)          # más peso → más rápido…
        return k, 1.0 - 0.04 * (k - 1.0)            # …pero pierde NDCG frente a la frontera
    return 1.0 + 1.5 * hp, 1.0 + 0.08 * hp          # prism: más rápido y por ENCIMA de la frontera


n = 0
for v in S3["arms"]:
    for hp in grid(S3, v):
        for seed in S3["selection_seeds"] + S3["evaluation_seeds"]:
            r = np.random.default_rng(zlib.crc32(f'{v}|{hp}|{seed}'.encode()))
            k, gain = effect(v, hp)
            g_t, g_v, n_t, n_v = curve(k * ep, r, gain)
            sec = np.cumsum(r.uniform(0.45, 0.5, E))
            pd.DataFrame({"epoch": ep, "loss": 1 / ep, "train_seconds": np.diff(sec, prepend=0),
                          "cum_train_seconds": sec, "val_ndcg": n_v, "val_gini": g_v,
                          "test_ndcg": n_t, "test_gini": g_t, "test_coverage": 1 - g_t,
                          "test_aplt": (1 - g_t) / 2, "test_arp": g_t / 2,
                          "spectral_ratio": g_t - 0.2, "cum_energy_kwh": sec * 2.6e-6,
                          "cum_emissions_kg": sec * 2.6e-6 * 0.25}
                         ).to_csv(P["logs_v3_dir"] / f"{run_tag(v, hp, seed)}.csv", index=False)
            n += 1
print(f"{n} logs falsos del Estudio 3 en {P['logs_v3_dir']} ({'sin efecto' if NULL else 'con efectos plantados'})")
