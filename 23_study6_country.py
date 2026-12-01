"""
23_study6_country.py · Estudio 6 · acoplamiento carbono–equidad de la parada verde.
Ver PREREGISTRO_ANEXO_ESTUDIO6.md. No entrena nada: aplica las reglas a curvas ya guardadas.

Idea: la energía por época es la medida por CodeCarbon; lo único que cambia entre países es la
intensidad de carbono (gCO2/kWh). Emisiones_país(e) = cum_energy_kwh(e) × CI_país.
GES usa emisiones con un umbral absoluto → su parada depende del país. FAER, GES-norm y
Patience no usan emisiones → paran igual en todos los países (invariancia, H16).

  H14  por semilla ρ_s = Spearman(CI, época de parada de GES) en los 16 países; mediana < 0 y
       Wilcoxon de una muestra (bilateral) significativo
  H15  por semilla Spearman(CI, Gini@10 de prueba en la parada de GES); mediana > 0 y Wilcoxon
  Holm entre H14 y H15. Semillas en que GES para igual en todos los países: "no evaluables".

ENTRA : logs por época (config study6), results/04_calibration.json (τ y constantes de FAER/GES-norm, MF y LightGCN)
SALE  : results/23_tests.json, results/23_per_seed_country.csv, results/figures/C7_carbon_fairness.(png|pdf),
        results/paper/table_study6.md

Uso:  python 23_study6_country.py                      principal (50–59) + réplica KuaiRand (40–49) + exploratorio (10–19)
      python 23_study6_country.py --logs-dir DIR       solo para probar con logs falsos (no escribe en results/)
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, load_config, load_json, save_json, holm

warnings.filterwarnings("ignore", category=stats.ConstantInputWarning)

ap = argparse.ArgumentParser()
ap.add_argument("--logs-dir", help="solo pruebas: carpeta con mf_seed{50..59}.csv falsos")
args = ap.parse_args()

cfg = load_config()
P, S, EV, S6 = cfg["paths"], cfg["stopping"], cfg["evaluation"], cfg["study6"]
CI = S6["carbon_intensity_g_per_kwh"]                       # {iso: g/kWh}
ISO = sorted(CI, key=CI.get)
GES_N, GES_K = S6["ges"]["threshold"], S6["ges"]["tolerance"]
CAL = load_json(P["results_dir"] / "04_calibration.json")
OUT = (ROOT / args.logs_dir / "_test_out") if args.logs_dir else P["results_dir"]
OUT.mkdir(parents=True, exist_ok=True)


# ── reglas: copia literal de 04_stopping_rules.py / 099_country_carbon.py ──
def stop_when_low(score, threshold, k):
    run = 0
    for e in range(1, len(score)):
        run = run + 1 if score[e] < threshold else 0
        if run > k:
            return e + 1
    return len(score)


def rule_patience(v, p):
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


def rule_ges_cost(v, cum_cost, n, k):
    aer = np.full(len(v), np.inf)
    aer[1:] = np.diff(v) / np.maximum(np.diff(cum_cost), 1e-18)
    return stop_when_low(aer, n, k)


def rule_normalized(df, c, tau, k, lam):
    E = len(df)
    acc = (df.val_ndcg.values - c["acc_min"]) / max(c["acc_max"] - c["acc_min"], 1e-12)
    fair = ((1 - df.val_gini.values) - c["fair_min"]) / max(c["fair_max"] - c["fair_min"], 1e-12)
    gain = np.diff(acc, prepend=np.nan) + lam * np.diff(fair, prepend=np.nan)
    return stop_when_low(gain * E, tau, k)


# ── por semilla y país ──────────────────────────────────────────
def analyse(name, logs_dir, model, seeds, with_faer=True):
    rows, per_seed = [], []
    c = CAL[model]
    for s in seeds:
        df = pd.read_csv(logs_dir / f"{model}_seed{s}.csv")
        v, gini, kwh = df.val_ndcg.values, df.test_gini.values, df.cum_energy_kwh.values
        pat_st, pat_used = rule_patience(v, S["patience"])
        fa = rule_normalized(df, c["norm_constants"], c["tau_faer"], S["tolerance"], S["faer_lambda"]) if with_faer else None
        gn = rule_normalized(df, c["norm_constants"], c["tau_ges_norm"], S["tolerance"], 0.0) if with_faer else None
        stops = []
        for iso in ISO:
            st = rule_ges_cost(v, kwh * CI[iso] / 1000.0, GES_N, GES_K)
            stops.append(st)
            rows.append({"set": name, "model": model, "seed": s, "iso": iso, "ci_g_per_kwh": CI[iso],
                         "ges_stop": st, "ges_gini": float(gini[st - 1]), "ges_kwh": float(kwh[st - 1]),
                         "ges_gco2": float(kwh[st - 1] * CI[iso]),
                         "patience_stop": pat_st, "patience_gini": float(gini[pat_used - 1]),
                         "faer_stop": fa, "faer_gini": float(gini[fa - 1]) if fa else np.nan,
                         "ges_norm_stop": gn, "ges_norm_gini": float(gini[gn - 1]) if gn else np.nan,
                         "full_gini": float(gini[-1]), "full_kwh": float(kwh[-1])})
        stops = np.array(stops)
        g_at = gini[stops - 1]
        evaluable = len(set(stops)) > 1
        pk = int(np.argmax(df.val_gini.values))
        per_seed.append({"set": name, "model": model, "seed": s, "evaluable": evaluable,
                         "rho_ci_stop": float(stats.spearmanr([CI[i] for i in ISO], stops)[0]) if evaluable else np.nan,
                         "rho_ci_gini": float(stats.spearmanr([CI[i] for i in ISO], g_at)[0]) if evaluable else np.nan,
                         "gini_gap_dirtiest_minus_cleanest": float(g_at[-1] - g_at[0]),
                         "stop_cleanest": int(stops[0]), "stop_dirtiest": int(stops[-1]),
                         "rho_spectral_test_gini": float(stats.spearmanr(df.spectral_ratio.values[pk:], gini[pk:])[0])})
    return pd.DataFrame(rows), pd.DataFrame(per_seed)


def one_sample(x):
    x = np.asarray([a for a in x if np.isfinite(a)])
    if len(x) < 2 or np.all(x == 0):
        return {"n_evaluable": int(len(x)), "median": float(np.median(x)) if len(x) else np.nan, "p": np.nan}
    return {"n_evaluable": int(len(x)), "median": float(np.median(x)), "p": float(stats.wilcoxon(x).pvalue)}


def hypotheses(ps):
    h14, h15 = one_sample(ps.rho_ci_stop), one_sample(ps.rho_ci_gini)
    adj = holm({k: h["p"] for k, h in (("H14", h14), ("H15", h15)) if np.isfinite(h["p"])})
    for k, h, sign in (("H14", h14, -1), ("H15", h15, +1)):
        h["p_holm"] = adj.get(k, np.nan)
        h["supported"] = bool(np.isfinite(h["p_holm"]) and h["p_holm"] < EV["alpha"] and np.sign(h["median"]) == sign)
    return h14, h15


def invariance(R):
    """H16: FAER, GES-norm y Patience no cambian con el país (y GES sí)."""
    g = R.groupby("seed")
    out = {r: bool((g[f"{r}_stop"].nunique(dropna=False) == 1).all()) for r in ("patience", "faer", "ges_norm")}
    out["ges_varies_in_some_seed"] = bool((g.ges_stop.nunique() > 1).any())
    return out


sets = []
if args.logs_dir:
    sets.append(("test", ROOT / args.logs_dir, "mf", S6["primary"]["seeds"], True))
else:
    pr, rp, ex = S6["primary"], S6["replication"], S6["exploratory"]
    sets.append(("primary_kuairec", ROOT / pr["logs"], pr["model"], pr["seeds"], True))
    sets.append(("replication_kuairand", ROOT / rp["logs"], rp["model"], rp["seeds"], False))
    for m in ex["models"]:
        sets.append((f"exploratory_kuairec_{m}", ROOT / ex["logs"], m, ex["seeds"], True))

res, allR, allS = {"countries": CI, "ges": S6["ges"]}, [], []
for name, d, m, seeds, faer in sets:
    missing = [s for s in seeds if not (d / f"{m}_seed{s}.csv").exists()]
    if missing:
        raise SystemExit(f"{name}: faltan las semillas {missing} en {d}")
    R, PS = analyse(name, d, m, seeds, faer)
    h14, h15 = hypotheses(PS)
    res[name] = {"model": m, "seeds": seeds, "H14": h14, "H15": h15,
                 "H16_invariance": invariance(R) if faer else "no se aplica (sin calibración de FAER en este conjunto)",
                 "gini_gap_mean": float(PS.gini_gap_dirtiest_minus_cleanest.mean()),
                 "gini_gap_ci95": [float(x) for x in np.percentile(
                     np.random.default_rng(0).choice(PS.gini_gap_dirtiest_minus_cleanest.values, (EV["bootstrap"], len(PS))).mean(1), [2.5, 97.5])],
                 "ges_stop_cleanest_median": float(PS.stop_cleanest.median()),
                 "ges_stop_dirtiest_median": float(PS.stop_dirtiest.median()),
                 "rho_spectral_test_gini_median": float(PS.rho_spectral_test_gini.median()),
                 "co2_full_run_g": {iso: float(R[R.iso == iso].full_kwh.mean() * CI[iso]) for iso in ISO}}
    allR.append(R); allS.append(PS)
    print(f"{name:28s} H14 ρ̃={h14['median']:+.2f} p_H={h14.get('p_holm', np.nan):.4f} ({h14['n_evaluable']} eval.) · "
          f"H15 ρ̃={h15['median']:+.2f} p_H={h15.get('p_holm', np.nan):.4f} · brecha Gini {res[name]['gini_gap_mean']:+.4f} · "
          f"GES {PS.stop_cleanest.median():.0f}→{PS.stop_dirtiest.median():.0f} épocas")

main = sets[0][0]
res["success"] = bool(res[main]["H14"]["supported"] and res[main]["H15"]["supported"])
R, PS = pd.concat(allR), pd.concat(allS)
R.to_csv(OUT / "23_per_seed_country.csv", index=False)
PS.to_csv(OUT / "23_per_seed.csv", index=False)
save_json(res, OUT / "23_tests.json")

# ── figura C7 ───────────────────────────────────────────────────
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
BLUE, INK, GREY = "#2A78D6", "#1A1D21", "#8A8F98"
mpl.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
fig, axes = plt.subplots(2, len(sets), figsize=(2.4 * len(sets), 4.2), squeeze=False)
for j, (name, *_rest) in enumerate(sets):
    d = R[R.set == name]
    x = np.array(sorted(d.ci_g_per_kwh.unique()))
    for i, (col, flat, lab) in enumerate((("ges_stop", ("faer_stop", "patience_stop"), "Stopping epoch"),
                                          ("ges_gini", ("faer_gini", "patience_gini"), "Test Gini@10"))):
        ax, g = axes[i, j], d.groupby("ci_g_per_kwh")[col]
        ax.fill_between(x, g.quantile(.25).loc[x], g.quantile(.75).loc[x], color=BLUE, alpha=.18, lw=0)
        ax.plot(x, g.median().loc[x], "-o", color=BLUE, ms=2.5, lw=1.4, label="GES (median, IQR)")
        for f, c, ls in zip(flat, (INK, GREY), ("-", ":")):
            if d[f].notna().any():
                ax.axhline(d.drop_duplicates("seed")[f].median(), color=c, lw=1.2, ls=ls,
                           label=f.split("_")[0].capitalize() + " (same in every country)")
        ax.set_xscale("log"); ax.set_xticks([30, 100, 300, 700]); ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
        ax.set_ylabel(lab) if j == 0 else None
        ax.set_xlabel("Grid carbon intensity (gCO$_2$/kWh)") if i == 1 else ax.set_title(name.replace("_", " "), fontsize=7)
axes[0, 0].legend(fontsize=6, frameon=False)
fdir = OUT / "figures" if not args.logs_dir else OUT
fdir.mkdir(exist_ok=True)
for ext in ("png", "pdf"):
    fig.savefig(fdir / f"C7_carbon_fairness.{ext}")

# ── tabla para el artículo ──────────────────────────────────────
md = ["| Set | Model | Seeds | H14 median ρ(CI, GES stop) | p_Holm | H15 median ρ(CI, Gini) | p_Holm | "
      "GES stop, cleanest → dirtiest grid | Gini gap, dirtiest − cleanest [95% CI] | FAER/Patience vary by country? |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for name, _d, m, seeds, faer in sets:
    r = res[name]
    inv = r["H16_invariance"]
    inv_s = ("no" if inv["faer"] and inv["patience"] and inv["ges_norm"] else "yes") if isinstance(inv, dict) else "—"
    md.append(f"| {name.replace('_', ' ')} | {m} | {seeds[0]}–{seeds[-1]} ({r['H14']['n_evaluable']} evaluable) | "
              f"{r['H14']['median']:+.2f} | {r['H14'].get('p_holm', np.nan):.4f} | {r['H15']['median']:+.2f} | "
              f"{r['H15'].get('p_holm', np.nan):.4f} | {r['ges_stop_cleanest_median']:.0f} → {r['ges_stop_dirtiest_median']:.0f} | "
              f"{r['gini_gap_mean']:+.4f} [{r['gini_gap_ci95'][0]:+.4f}, {r['gini_gap_ci95'][1]:+.4f}] | {inv_s} |")
md += ["", "16 grids (OWID/Ember 2025, 28–699 gCO₂/kWh). Emissions per country = energy measured by CodeCarbon × grid "
       f"intensity; GES with the paper's threshold n = {GES_N}, k = {GES_K}. The primary set is confirmatory "
       "(preregistered); the KuaiRand replication and the seeds 10–19 had been observed for other purposes."]
tdir = OUT if args.logs_dir else P["results_dir"] / "paper"
tdir.mkdir(exist_ok=True)
(tdir / "table_study6.md").write_text("\n".join(md) + "\n")
print("\n".join(md))
print(f"\nÉxito (H14 y H15 en {main}): {res['success']}")
