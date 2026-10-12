"""
10_ges_energy_scale.py · EXPLORATORIO · sensibilidad de GES a la escala de energía.

ENTRA : results/logs/{modelo}_seed{s}.csv   (fase 4, semillas de evaluación)
SALE  : results/exploratory_ges_energy_scale.csv   (lo lee 09_results_figures.py, figura R6)

GES (Spillo et al. 2025) compara ΔNDCG / ΔkgCO₂ con un umbral en unidades absolutas.
Aquí se multiplican las emisiones medidas por un factor (otro hardware u otra red
eléctrica) y se vuelve a aplicar la MISMA regla con los MISMOS umbrales del paper.
No se reentrena nada y no es una hipótesis preregistrada: se reporta como exploratorio.

  factor < 1  cada época cuesta menos → GES para más tarde (o nunca)
  factor > 1  cada época cuesta más   → GES para antes

Uso:  python 10_ges_energy_scale.py
"""
import numpy as np
import pandas as pd

from common import load_config

cfg = load_config()
P, T, S = cfg["paths"], cfg["training"], cfg["stopping"]
FACTORS = [0.5, 1.0, 2.0, 3.0]
N, K = S["ges"]["main"]["threshold"], S["ges"]["main"]["tolerance"]


def stop_when_low(score, threshold, k):            # idéntica a 04_stopping_rules.py
    run = 0
    for e in range(1, len(score)):
        run = run + 1 if score[e] < threshold else 0
        if run > k:
            return e + 1
    return len(score)


def rule_patience(v, p):                           # idéntica a 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


def ges_stop(df, factor):
    """rule_ges de 04_stopping_rules.py con las emisiones multiplicadas por `factor`."""
    v = df.val_ndcg.values
    e = df.cum_emissions_kg.values * factor
    aer = np.full(len(v), np.inf)
    aer[1:] = np.diff(v) / np.maximum(np.diff(e), 1e-18)
    return stop_when_low(aer, N, K)


rows = []
for model in T["models"]:
    for seed in T["evaluation_seeds"]:
        f = P["logs_dir"] / f"{model}_seed{seed}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f)
        if not df.cum_emissions_kg.notna().all():
            raise SystemExit(f"{f.name}: sin emisiones medidas; este análisis necesita CodeCarbon.")
        _, used = rule_patience(df.val_ndcg.values, S["patience"])
        for factor in FACTORS:
            st = ges_stop(df, factor)
            rows.append({"model": model, "seed": seed, "factor": factor, "stop": st,
                         "dgini_vs_patience": float(df.test_gini.iloc[st - 1] - df.test_gini.iloc[used - 1]),
                         "ndcg": float(df.test_ndcg.iloc[st - 1])})

out = pd.DataFrame(rows)
out.to_csv(P["results_dir"] / "exploratory_ges_energy_scale.csv", index=False)
print(f"GES n={N}, k={K} · semillas de evaluación {T['evaluation_seeds']}")
print(out.groupby(["model", "factor"])[["stop", "dgini_vs_patience", "ndcg"]].mean().round(4).to_string())
