"""
20_study4_evaluate.py · Estudio 4 · pruebas preregistradas H10 y H11 (réplica en KuaiRand-Pure).

ENTRA : results/logs_v4/mf_seed{40..49}.csv, results/18_data_report.json
SALE  : results/20_tests.json   H10, H11 (Holm) y el descriptivo
        results/20_table.csv    Patience y Full, media ± DE

  H10  por semilla, ρ = Spearman(época, Gini@10 de prueba) desde el pico del Gini de VALIDACIÓN hasta
       la época 200; mediana negativa y Wilcoxon de una muestra (bilateral) significativo
  H11  Gini@10 de prueba de Patience ≠ Full (Wilcoxon pareado, bilateral); replicada solo si es
       significativa Y Patience tiene más Gini que Full (la dirección de KuaiRec)
  Holm entre H10 y H11. Réplica del hallazgo central = H10 y H11 a la vez.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, load_config, load_json, save_json, holm, bootstrap_ci

cfg = load_config()
P, T, S4, EV, S = cfg["paths"], cfg["training"], cfg["study4"], cfg["evaluation"], cfg["stopping"]
LOGS, E, SEEDS = ROOT / S4["logs_dir"], T["max_epochs"], S4["evaluation_seeds"]
rep = load_json(P["results_dir"] / "18_data_report.json")


def rule_patience(v, p):                           # idéntica a 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


logs, missing = {}, []
for s in SEEDS:
    f = LOGS / f"mf_seed{s}.csv"
    df = pd.read_csv(f) if f.exists() else None
    if df is None or len(df) != E:
        missing.append(s)
    logs[s] = df
if missing:
    raise SystemExit(f"Faltan o están incompletas las semillas {missing}.")

per, rows = [], []
for s, df in logs.items():
    p_s = int(np.argmax(df.val_gini.values))                      # índice del pico del Gini de validación
    rho = stats.spearmanr(df.epoch.values[p_s:], df.test_gini.values[p_s:])[0] if E - p_s >= 3 else np.nan
    stop, used = rule_patience(df.val_ndcg.values, S["patience"])
    vpk, tpk = int(np.argmax(df.val_ndcg.values)) + 1, int(np.argmax(df.test_ndcg.values)) + 1
    g_top = float(df.test_gini.values[p_s:].max())
    g_vpk, g_full = float(df.test_gini.iloc[vpk - 1]), float(df.test_gini.iloc[-1])
    per.append({"seed": s, "val_gini_peak_epoch": p_s + 1, "rho_epoch_test_gini": float(rho),
                "patience_stop": stop, "patience_used": used,
                "val_ndcg_peak_epoch": vpk, "test_ndcg_peak_epoch": tpk,
                "test_ndcg_full_catalog_peak_epoch": int(np.argmax(df.test_ndcg_full_catalog.values)) + 1,
                "share_of_gini_drop_before_val_peak": (g_top - g_vpk) / (g_top - g_full) if g_top > g_full else np.nan})
    for rule, e_used, e_cost in (("patience", used, stop), ("full", E, E)):
        r = df.iloc[e_used - 1]
        rows.append({"seed": s, "rule": rule, "used_epoch": e_used, "trained_epochs": e_cost,
                     **{c: float(r[c]) for c in ("test_ndcg", "test_ndcg_full_catalog", "test_gini", "test_coverage",
                                                 "test_aplt", "test_arp", "val_ndcg", "val_gini", "spectral_ratio")},
                     "train_seconds": float(df.cum_train_seconds.iloc[e_cost - 1]),
                     "energy_kwh": float(df.cum_energy_kwh.iloc[e_cost - 1])})
per, rows = pd.DataFrame(per), pd.DataFrame(rows)

rho = per.rho_epoch_test_gini.values
undefined = per.seed[~np.isfinite(rho)].astype(int).tolist()
h10 = {"rho_per_seed": dict(zip(per.seed.astype(int).tolist(), rho.round(4).tolist())),
       "rho_median": float(np.median(rho)) if not undefined else np.nan,
       # DECISIÓN PROPIA (el anexo no lo prevé): si en alguna semilla ρ no está definido (el pico del Gini
       # de validación cae en las últimas épocas), H10 no es evaluable: p = 1 y se declara.
       "p": float(stats.wilcoxon(rho).pvalue) if not undefined else 1.0,
       "rho_undefined_seeds": undefined}
gp = rows[rows.rule == "patience"].set_index("seed").test_gini
gf = rows[rows.rule == "full"].set_index("seed").test_gini
diff = (gp - gf).values
h11 = {"mean_diff_patience_minus_full": float(diff.mean()), "p": float(stats.wilcoxon(diff).pvalue),
       "ci95": list(bootstrap_ci(diff, EV["bootstrap"], EV["alpha"]))}
adj = holm({"H10": h10["p"], "H11": h11["p"]})
h10["p_holm"], h11["p_holm"] = adj["H10"], adj["H11"]
h10["supported"] = bool(h10["p_holm"] < EV["alpha"] and h10["rho_median"] < 0)
h11["significant"] = bool(h11["p_holm"] < EV["alpha"])
h11["replicated"] = bool(h11["significant"] and h11["mean_diff_patience_minus_full"] > 0)

metrics = ["used_epoch", "trained_epochs", "test_ndcg", "test_ndcg_full_catalog", "test_gini", "test_coverage",
           "test_aplt", "test_arp", "val_ndcg", "val_gini", "spectral_ratio", "train_seconds", "energy_kwh"]
table = rows.groupby("rule")[metrics].agg(["mean", "std"])
table.to_csv(P["results_dir"] / "20_table.csv")
mean = pd.concat(logs.values()).groupby("epoch").mean(numeric_only=True)
out = {"dataset": "KuaiRand-Pure", "evaluation_seeds": SEEDS, "positive_used": rep["positive"]["used"],
       "test_ndcg_confirmatory": rep["ndcg"]["test_ndcg_confirmatory"], "data_sizes": rep["sizes"],
       "H10": h10, "H11": h11, "central_finding_replicated": bool(h10["supported"] and h11["replicated"]),
       "descriptive": {
           "per_seed": per.to_dict(orient="records"),
           "mean_curve_val_ndcg_peak_epoch": int(mean.val_ndcg.idxmax()),
           "mean_curve_test_ndcg_peak_epoch": int(mean.test_ndcg.idxmax()),
           "share_of_gini_drop_before_val_peak_mean": float(per.share_of_gini_drop_before_val_peak.mean()),
           "spectral_ratio_epoch_10_200": [float(mean.spectral_ratio.loc[10]), float(mean.spectral_ratio.iloc[-1])]}}
save_json(out, P["results_dir"] / "20_tests.json")

print(f"KuaiRand-Pure · positivo: {rep['positive']['used']} · NDCG de prueba "
      f"{'confirmatorio' if rep['ndcg']['test_ndcg_confirmatory'] else 'solo descriptivo'}")
print(f"H10  ρ por semilla: {np.round(rho, 3).tolist()}")
if undefined:
    print(f"     AVISO: ρ no definido en las semillas {undefined}; H10 no es evaluable (p = 1)")
print(f"     mediana = {h10['rho_median']:+.3f}  p_Holm = {h10['p_holm']:.4f}  → {'SE APOYA' if h10['supported'] else 'no se apoya'}")
print(f"H11  Gini Patience − Full = {h11['mean_diff_patience_minus_full']:+.4f}  "
      f"IC95 = [{h11['ci95'][0]:+.4f}, {h11['ci95'][1]:+.4f}]  p_Holm = {h11['p_holm']:.4f}  → "
      f"{'REPLICADA' if h11['replicated'] else ('significativa en dirección contraria' if h11['significant'] else 'no significativa')}")
print(f"Réplica del hallazgo central (H10 y H11): {'SÍ' if out['central_finding_replicated'] else 'NO'}")
print(table.round(4).to_string())
