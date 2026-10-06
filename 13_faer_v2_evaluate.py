"""
13_faer_v2_evaluate.py · Estudio 2 · pruebas preregistradas H5–H7.

ENTRA : results/12_stops.csv, results/12_calibration.json
SALE  : results/13_tests.json   H5, H6 (Holm por modelo), H7 (no inferioridad), secundarias
        results/13_table.csv    media ± DE por modelo y regla (semillas de evaluación)

  H5  FAER v2 tiene menor Gini@10 en prueba que FAER v1
  H6  FAER v2 tiene menor Gini@10 en prueba que Budget+R (corrección en época fija)
  H7  NDCG@10 de FAER v2 no inferior en más de 2% relativo a FAER v1 ni a Budget+R
  Éxito de FAER v2 = H5 y H6 y H7 a la vez.

"Menor" exige p_Holm < α (Wilcoxon bilateral, más conservador) Y diferencia media negativa.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import load_config, load_json, save_json, holm, bootstrap_ci

cfg = load_config()
P, EV = cfg["paths"], cfg["evaluation"]
stops = pd.read_csv(P["results_dir"] / "12_stops.csv")
calib = load_json(P["results_dir"] / "12_calibration.json")
ev = stops[stops.split == "eval"]
if ev.empty:
    raise SystemExit("No hay semillas de evaluación en 12_stops.csv: corre primero las semillas 20–29.")

RULES = ["full", "patience", "faer_v1", "faer_v2", "budget_r", "v2_nosmooth", "v2_noalpha", "budget", "patience_r"]
metrics = ["stop_epoch", "test_ndcg", "test_recall", "test_gini", "test_coverage", "test_aplt", "test_arp", "energy_kwh"]
ev[ev.rule.isin(RULES)].groupby(["model", "rule"])[metrics].agg(["mean", "std"]).to_csv(P["results_dir"] / "13_table.csv")


def series(model, rule, metric):
    return ev[(ev.model == model) & (ev.rule == rule)].set_index("seed")[metric]


def paired(model, a, b, metric):
    x, y = series(model, a, metric), series(model, b, metric)
    common = x.index.intersection(y.index)
    diff = (x[common] - y[common]).values
    if len(diff) < 2 or np.allclose(diff, 0):
        return {"n": int(len(diff)), "mean_diff": float(np.mean(diff)) if len(diff) else np.nan,
                "p": 1.0, "ci95": [np.nan, np.nan]}
    return {"n": int(len(diff)), "mean_diff": float(diff.mean()), "p": float(stats.wilcoxon(diff).pvalue),
            "ci95": list(bootstrap_ci(diff, EV["bootstrap"], EV["alpha"]))}


def noninferior(model, a, b):
    x, y = series(model, a, "test_ndcg"), series(model, b, "test_ndcg")
    common = x.index.intersection(y.index)
    rel = ((x[common] - y[common]) / y[common]).dropna().values
    lo, hi = bootstrap_ci(rel, EV["bootstrap"], EV["alpha"]) if len(rel) > 1 else (np.nan, np.nan)
    return {"rel_diff_mean": float(np.mean(rel)) if len(rel) else np.nan, "ci95": [lo, hi],
            "margin": -EV["ndcg_noninferiority_margin"],
            "pass": bool(lo > -EV["ndcg_noninferiority_margin"])}


results = {}
for model in ev.model.unique():
    r = {"H5_gini_v2_vs_v1": paired(model, "faer_v2", "faer_v1", "test_gini"),
         "H6_gini_v2_vs_budget_r": paired(model, "faer_v2", "budget_r", "test_gini")}
    adj = holm({k: v["p"] for k, v in r.items()})
    for k in r:
        r[k]["p_holm"] = adj[k]
        r[k]["supported"] = bool(adj[k] < EV["alpha"] and r[k]["mean_diff"] < 0)
    r["H7_ndcg_noninf_vs_v1"] = noninferior(model, "faer_v2", "faer_v1")
    r["H7_ndcg_noninf_vs_budget_r"] = noninferior(model, "faer_v2", "budget_r")
    r["secondary"] = {f"{m}_v2_vs_{b}": paired(model, "faer_v2", b, m)
                      for m in ("test_coverage", "test_aplt", "test_arp", "stop_epoch", "energy_kwh")
                      for b in ("faer_v1", "budget_r")}
    r["budget_check"] = {"target_epochs": calib[model]["target_epochs"],
                         **{rule: float(series(model, rule, "stop_epoch").mean())
                            for rule in ("faer_v1", "faer_v2", "budget_r")}}
    r["FAER_v2_success"] = bool(r["H5_gini_v2_vs_v1"]["supported"] and r["H6_gini_v2_vs_budget_r"]["supported"]
                                and r["H7_ndcg_noninf_vs_v1"]["pass"] and r["H7_ndcg_noninf_vs_budget_r"]["pass"])
    results[model] = r

save_json(results, P["results_dir"] / "13_tests.json")
for model, r in results.items():
    print(f"\n{model}  (α* = {calib[model]['alpha_star']}, presupuesto ≈ {calib[model]['target_epochs']:.1f} épocas)")
    print("  épocas medias:", {k: round(v, 1) for k, v in r["budget_check"].items()})
    for h in ("H5_gini_v2_vs_v1", "H6_gini_v2_vs_budget_r"):
        v = r[h]
        print(f"  {h:28s} Δ={v['mean_diff']:+.4f}  p_holm={v['p_holm']:.4f}  → "
              f"{'SE APOYA' if v['supported'] else 'no se apoya'}")
    for h in ("H7_ndcg_noninf_vs_v1", "H7_ndcg_noninf_vs_budget_r"):
        v = r[h]
        print(f"  {h:28s} Δrel={v['rel_diff_mean']:+.2%}  IC95=[{v['ci95'][0]:+.2%}, {v['ci95'][1]:+.2%}]  → "
              f"{'PASA' if v['pass'] else 'FALLA'}")
    print(f"  ÉXITO DE FAER v2 (H5 y H6 y H7): {'SÍ' if r['FAER_v2_success'] else 'NO'}")
