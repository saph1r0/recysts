"""
16_ges_code_version.py · EXPLORATORIO · la regla GES tal como está en el CÓDIGO publicado.

ENTRA : results/logs/{modelo}_seed{s}.csv   (fase 4, Estudio 1)
        results/04_stops.csv                 (solo para poner al lado nuestra reimplementación)
SALE  : results/exploratory_ges_code_version.csv

No es una hipótesis preregistrada y NO cambia nada del Estudio 1. Sirve para saber cuánto
difiere la regla `ges` de 04_stopping_rules.py (reimplementada desde la descripción del
artículo) de la que ejecuta el repositorio de los autores:

    https://github.com/swapUniba/GES-green-early-stop   (commit c3dfa1a, 2025-04-02)
    src/recbole_edit/utils/utils.py   → early_stopping()
    src/recbole_edit/trainer/trainer.py → fit()

Regla del código (se copia su lógica línea por línea en `ges_code`):
  · solo actúa en las épocas en que la validación iguala o mejora a la MEJOR vista
  · cociente = (valor − mejor) / (emisiones − emisiones de la última época que mejoró)
  · si |cociente anterior − cociente nuevo| < ratio_tolerance, suma 1 al contador;
    si no, el contador vuelve a 0
  · para cuando el contador llega a max_emission_step
  · en paralelo sigue activo el early stopping normal de RecBole (stopping_step = 10)

Diferencias con nuestra regla `ges` (04_stopping_rules.py): la nuestra compara el cociente
mismo con el umbral (AER < n), usa la ganancia frente a la época anterior y cuenta todas las épocas.

Lo que NO se puede reproducir igual, y cómo se trata:
  # DECISIÓN PROPIA: emisiones por época = las de nuestros logs (cum_emissions_kg: solo la parte
  #   de entrenamiento, CodeCarbon a nivel de máquina). El código original mide por proceso e
  #   incluye la validación de cada época.
  # DECISIÓN PROPIA: el código lee `emissions` de la última fila que escribe CodeCarbon 2.1.4 tras
  #   un start()/stop() por época. No se pudo confirmar si esa fila es el total acumulado o solo
  #   la última época, así que se calculan las dos lecturas (columna `emissions_mode`).
  # DECISIÓN PROPIA: los pares (ratio_tolerance, max_emission_step) son los de config.yaml
  #   (thresholds × tolerances) más el de su run.py (40, 7).

Solo lee val_ndcg y emisiones para decidir. Las columnas test_* se leen DESPUÉS, para reportar.

Uso:  python 16_ges_code_version.py
"""
import numpy as np
import pandas as pd

from common import load_config

cfg = load_config()
P, T, S = cfg["paths"], cfg["training"], cfg["stopping"]
PAIRS = sorted({(n, k) for n in S["ges"]["thresholds"] for k in S["ges"]["tolerances"]} | {(40, 7)})
MODES = ["cumulative", "per_epoch"]
REPORT = ["test_ndcg", "test_gini", "test_aplt", "test_coverage"]


def ges_code(value, emissions, ratio_tolerance, max_emission_step, max_step):
    """
    early_stopping() + fit() del repositorio de GES, época por época.
    value[e], emissions[e]: validación y `total_emissions` que vería el código en la época e+1.
    Devuelve (época de parada, época del mejor modelo, motivo).
    """
    best, cur_step = 0.0, 0                      # self.best_valid_score = 0
    emission_step, last_emissions, last_ratio = 0, 0.0, 0.0
    best_ep = 1
    for e in range(len(value)):
        if value[e] >= best:
            cur_step = 0
            best_ep = e + 1
            denom = emissions[e] - last_emissions
            # el código divide sin protección; con denominador 0 el cociente sería ±inf o NaN
            new_ratio = (value[e] - best) / denom if denom != 0 else np.inf
            if abs(last_ratio - new_ratio) < ratio_tolerance:
                emission_step += 1
                if emission_step == max_emission_step:
                    return e + 1, best_ep, "ges"
            else:
                emission_step = 0
            last_emissions = emissions[e]
            last_ratio = new_ratio
            best = value[e]
        else:
            cur_step += 1
            if cur_step > max_step:
                return e + 1, best_ep, "patience"
    return len(value), best_ep, "full"


ours = pd.read_csv(P["results_dir"] / "04_stops.csv")
ours = ours[ours.rule.isin(["ges", "ges_grid"])].set_index(["model", "seed", "param"]).stop_epoch

rows = []
for model in T["models"]:
    for split, seeds in (("calib", T["calibration_seeds"]), ("eval", T["evaluation_seeds"])):
        for seed in seeds:
            f = P["logs_dir"] / f"{model}_seed{seed}.csv"
            if not f.exists():
                continue
            df = pd.read_csv(f)
            if not df.cum_emissions_kg.notna().all():
                raise SystemExit(f"{f.name}: sin emisiones medidas; este análisis necesita CodeCarbon.")
            cum = df.cum_emissions_kg.values
            seen = {"cumulative": cum, "per_epoch": np.diff(cum, prepend=0.0)}
            for mode in MODES:
                for tol, max_em in PAIRS:
                    stop, used, why = ges_code(df.val_ndcg.values, seen[mode], tol, max_em, S["patience"])
                    r = {"model": model, "seed": seed, "split": split, "emissions_mode": mode,
                         "ratio_tolerance": tol, "max_emission_step": max_em,
                         "stop_epoch": stop, "used_epoch": used, "reason": why,
                         "our_ges_stop_epoch": ours.get((model, seed, f"n={tol},k={max_em}"), np.nan),
                         "emissions_kg": float(cum[stop - 1])}
                    r.update({m: float(df[m].iloc[used - 1]) for m in REPORT})
                    rows.append(r)

out = pd.DataFrame(rows)
out.to_csv(P["results_dir"] / "exploratory_ges_code_version.csv", index=False)
ev = out[out.split == "eval"]
keys = ["model", "emissions_mode", "ratio_tolerance", "max_emission_step"]
print("Regla del código de GES sobre los logs del Estudio 1 (semillas de evaluación):")
print(ev.groupby(keys)[["stop_epoch", "used_epoch", "our_ges_stop_epoch", "test_ndcg", "test_gini"]]
      .mean().round(4).to_string())
print("\nMotivo de la parada (nº de corridas):")
print(ev.groupby(keys + ["reason"]).size().unstack(fill_value=0).to_string())
