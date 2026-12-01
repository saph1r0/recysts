"""
22_study5_evaluate.py · Estudio 5 · pruebas preregistradas H12 y H13 (FAER-S). Ver PREREGISTRO_ANEXO_ESTUDIO5.md.

ENTRA : results/logs_v5/mf_seed{50..59}.csv            (confirmatorio)
        results/logs_v4/mf_seed{40..49}.csv            (réplica en KuaiRand, ya observada: descriptiva)
        099_country_carbon.py: intensidades de carbono  (OWID/Ember 2025)
SALE  : results/22_tests.json        H12, H13, secundarias
        results/22_per_seed.csv      épocas y métricas por semilla y regla
        results/22_table.csv         media ± DE por regla
        results/22_price_country.csv precio de la equidad por país (Patience → Full)
        results/paper/table_study5.md

  H12  Gini@10 de prueba, FAER-S vs Patience: Wilcoxon pareado bilateral, α = 0,05, media < 0
  H13  NDCG@10 de prueba: límite inferior del IC 95% bootstrap de la diferencia relativa > −2%
  Éxito = H12 y H13.

Uso:  python 22_study5_evaluate.py            (o --logs-dir DIR para probar con logs falsos)
"""
import argparse
import ast

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, load_config, save_json, bootstrap_ci
from faer_s import faer_s

ap = argparse.ArgumentParser()
ap.add_argument("--logs-dir", help="solo para pruebas: otra carpeta de logs (no escribe en results/)")
args = ap.parse_args()

cfg = load_config()
P, T, S, S5, EV = cfg["paths"], cfg["training"], cfg["stopping"], cfg["study5"], cfg["evaluation"]
E, SEEDS = T["max_epochs"], S5["evaluation_seeds"]
W = S5["weights"]
LOGS = ROOT / args.logs_dir if args.logs_dir else P["logs_v5_dir"]
OUT = (LOGS / "_test_out") if args.logs_dir else P["results_dir"]
OUT.mkdir(parents=True, exist_ok=True)
MET = ["test_ndcg", "test_gini", "test_coverage", "test_aplt", "val_ndcg", "val_gini"]


def load(d, seeds, n_epochs):
    logs, missing = {}, []
    for s in seeds:
        f = d / f"mf_seed{s}.csv"
        df = pd.read_csv(f) if f.exists() else None
        if df is None or len(df) != n_epochs:
            missing.append(s)
        logs[s] = df
    if missing:
        raise SystemExit(f"Faltan o están incompletas las semillas {missing} en {d}.")
    return logs


def per_seed(logs):
    rows = []
    for s, df in logs.items():
        main = faer_s(df, S["patience"], S5["ndcg_floor"], W["accuracy"], W["fairness"])
        var = faer_s(df, S["patience"], S5["ndcg_floor"], 0.0, 1.0)
        stop = main["stop_epoch"]
        for rule, ep, cost in (("patience", main["patience_epoch"], stop), ("faer_s", main["faer_s_epoch"], stop),
                               ("faer_s_fair_only", var["faer_s_epoch"], stop), ("full", E, E)):
            r = df.iloc[ep - 1]
            rows.append({"seed": s, "rule": rule, "used_epoch": ep, "trained_epochs": cost,
                         "gini_peak_epoch": main["gini_peak_epoch"], "n_admissible": main["n_admissible"],
                         **{m: float(r[m]) for m in MET},
                         "energy_kwh": float(df.cum_energy_kwh.iloc[cost - 1]),
                         "train_seconds": float(df.cum_train_seconds.iloc[cost - 1])})
    return pd.DataFrame(rows)


def compare(ps, a="faer_s", b="patience"):
    x = ps[ps.rule == a].set_index("seed")
    y = ps[ps.rule == b].set_index("seed")
    dg = (x.test_gini - y.test_gini).values
    p = float(stats.wilcoxon(dg).pvalue) if np.any(dg != 0) else 1.0
    rel = ((x.test_ndcg - y.test_ndcg) / y.test_ndcg).values
    lo, hi = bootstrap_ci(rel, EV["bootstrap"], EV["alpha"])
    h12 = {"n": len(dg), "mean_diff": float(dg.mean()), "p": p, "ci95": list(bootstrap_ci(dg, EV["bootstrap"])),
           "seeds_changed": int(np.sum(x.used_epoch.values != y.used_epoch.values)),
           "supported": bool(p < EV["alpha"] and dg.mean() < 0)}
    h13 = {"rel_diff_mean": float(rel.mean()), "ci95": [lo, hi], "margin": -EV["ndcg_noninferiority_margin"],
           "pass": bool(lo > -EV["ndcg_noninferiority_margin"])}
    energy_same = bool(np.allclose(x.energy_kwh.values, y.energy_kwh.values))
    return h12, h13, energy_same


ps = per_seed(load(LOGS, SEEDS, E))
h12, h13, same = compare(ps)
var12, var13, _ = compare(ps, "faer_s_fair_only")
res = {"seeds": SEEDS, "rule": {"ndcg_floor": S5["ndcg_floor"], "weights": W, "patience": S["patience"]},
       "H12": h12, "H13": h13, "success": bool(h12["supported"] and h13["pass"]),
       "energy_identical_to_patience": same,
       "secondary_fair_only": {"H12_like": var12, "H13_like": var13}}

# réplica en KuaiRand (semillas 40–49, ya observadas en el Est. 4): descriptiva
v4 = ROOT / cfg["study4"]["logs_dir"]
if not args.logs_dir and all((v4 / f"mf_seed{s}.csv").exists() for s in cfg["study4"]["evaluation_seeds"]):
    k12, k13, _ = compare(per_seed(load(v4, cfg["study4"]["evaluation_seeds"], E)))
    res["kuairand_descriptive"] = {"H12_like": k12, "H13_like": k13,
                                   "note": "NDCG = videos aleatorios de KuaiRand; semillas ya observadas"}

# precio de la equidad por país: energía y CO2 de pasar de Patience a Full, por 0,01 de Gini
src = (ROOT / "099_country_carbon.py").read_text()          # se lee el dict, sin ejecutar el script
start = src.index("{", src.index("CI_G = {"))
CI_G = ast.literal_eval(src[start: src.index("}", start) + 1])
pat, full = ps[ps.rule == "patience"].set_index("seed"), ps[ps.rule == "full"].set_index("seed")
d_kwh = (full.energy_kwh - pat.energy_kwh).mean()
d_gini = (pat.test_gini - full.test_gini).mean()
price = pd.DataFrame([{"country": c, "iso": iso, "ci_g_per_kwh": ci,
                       "extra_wh_patience_to_full": d_kwh * 1000, "gini_drop": d_gini,
                       "wh_per_0.01_gini": d_kwh * 1000 / (d_gini / 0.01) if d_gini > 0 else np.nan,
                       "gco2_per_0.01_gini": d_kwh * ci / (d_gini / 0.01) if d_gini > 0 else np.nan,
                       "faer_s_gini_drop": -h12["mean_diff"], "faer_s_extra_gco2": 0.0}
                      for c, (iso, ci) in CI_G.items()])

table = ps.groupby("rule")[["used_epoch", "trained_epochs", *MET, "energy_kwh"]].agg(["mean", "std"])
ps.to_csv(OUT / "22_per_seed.csv", index=False)
table.to_csv(OUT / "22_table.csv")
price.to_csv(OUT / "22_price_country.csv", index=False)
save_json(res, OUT / "22_tests.json")


def ms(rule, col, nd, k=1):
    return f"{table.loc[rule, (col, 'mean')] * k:.{nd}f} ± {table.loc[rule, (col, 'std')] * k:.{nd}f}"


ROWS = [("Epoch used", "used_epoch", 1, 1), ("Epochs trained", "trained_epochs", 1, 1),
        ("NDCG@10 (test)", "test_ndcg", 4, 1), ("Gini@10 (test)", "test_gini", 4, 1),
        ("Catalog coverage", "test_coverage", 3, 1), ("APLT", "test_aplt", 4, 1),
        ("NDCG@10 (validation)", "val_ndcg", 4, 1), ("Training energy (Wh)", "energy_kwh", 4, 1000)]
RULES = [("patience", "Patience"), ("faer_s", "Patience + FAER-S"), ("faer_s_fair_only", "FAER-S (0,1) variant"),
         ("full", "Full (200)")]
md = ["| Hypothesis | Estimate | Test | Result |", "|---|---|---|---|",
      f"| H12: test Gini@10, FAER-S − Patience (same energy) | {h12['mean_diff']:+.4f} [95% CI {h12['ci95'][0]:+.4f}, "
      f"{h12['ci95'][1]:+.4f}]; {h12['seeds_changed']}/10 seeds changed checkpoint | Wilcoxon p = {h12['p']:.4f} | "
      f"{'supported' if h12['supported'] else 'not supported'} |",
      f"| H13: test NDCG@10, relative difference | {h13['rel_diff_mean']:+.2%} [95% CI {h13['ci95'][0]:+.2%}, "
      f"{h13['ci95'][1]:+.2%}] | margin −2% | {'non-inferior' if h13['pass'] else 'not shown'} |",
      "", "| Metric | " + " | ".join(n for _, n in RULES) + " |", "|---|" + "---|" * len(RULES)]
md += [f"| {name} | " + " | ".join(ms(r, col, nd, k) for r, _ in RULES) + " |" for name, col, nd, k in ROWS]
md += ["", f"KuaiRec, MF-BPR, evaluation seeds {SEEDS[0]}–{SEEDS[-1]} (mean ± SD). FAER-S picks, among the epochs "
       f"Patience already trained, the checkpoint closest to the ideal point (Kpatcha 2025, Eq. 3; weights "
       f"{W['accuracy']}/{W['fairness']}) after the validation-Gini peak and with validation NDCG ≥ "
       f"{S5['ndcg_floor']:.0%} of the best; training energy is identical to Patience by construction."]
(P["results_dir"] / "paper").mkdir(exist_ok=True)
(OUT / ("table_study5.md" if args.logs_dir else "paper/table_study5.md")).write_text("\n".join(md) + "\n")

print("\n".join(md))
print(f"\nÉxito (H12 y H13): {res['success']} · energía idéntica a Patience: {same}")
if "kuairand_descriptive" in res:
    k = res["kuairand_descriptive"]["H12_like"]
    print(f"KuaiRand (descriptivo): ΔGini {k['mean_diff']:+.4f}, p = {k['p']:.4f}")
print(price[["iso", "ci_g_per_kwh", "wh_per_0.01_gini", "gco2_per_0.01_gini"]].round(3).to_string(index=False))
