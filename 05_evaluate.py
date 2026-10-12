"""
05_evaluate.py · FASE 6 · pruebas de hipótesis, tabla y figuras.

ENTRA : results/04_stops.csv, results/04_sweep.csv, results/logs/*
SALE  : results/05_table.csv        media ± DE por modelo y regla (semillas de evaluación)
        results/05_tests.json       H1 y H2 con p corregidos por Holm
        results/fig1_{modelo}.png   curvas por época con los puntos de parada
        results/fig2_{modelo}.png   frente de Pareto: épocas ahorradas vs cambio de Gini

Hipótesis (ya escritas en el preregistro):
  H1  parar antes cambia el Gini respecto a patience (bidireccional)
      H1a con GES tal cual (Spillo)   H1b con GES normalizado al mismo presupuesto
  H2  al mismo presupuesto, FAER tiene menor Gini que GES-norm
      y NO pierde más del margen de NDCG (no inferioridad)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import load_config, save_json, holm, bootstrap_ci

cfg = load_config()
P, T, EV = cfg["paths"], cfg["training"], cfg["evaluation"]
MAIN = ["full", "patience", "ges", "ges_norm", "faer"]
LABEL = {"full": "Full", "patience": "Patience", "ges": "GES (Spillo)",
         "ges_norm": "GES-norm", "faer": "FAER"}

stops = pd.read_csv(P["results_dir"] / "04_stops.csv")
ev = stops[(stops.split == "eval") & stops.rule.isin(MAIN)]

# ── tabla principal ───────────────────────────────────────────
metrics = ["stop_epoch", "test_ndcg", "test_recall", "test_gini", "test_coverage", "test_aplt",
           "test_arp", "spectral_ratio", "train_seconds", "energy_kwh"]
table = ev.groupby(["model", "rule"])[metrics].agg(["mean", "std"])
table.to_csv(P["results_dir"] / "05_table.csv")


def paired(model, a, b, metric):
    x = ev[(ev.model == model) & (ev.rule == a)].set_index("seed")[metric]
    y = ev[(ev.model == model) & (ev.rule == b)].set_index("seed")[metric]
    common = x.index.intersection(y.index)
    diff = (x[common] - y[common]).values
    if len(diff) < 2 or np.allclose(diff, 0):
        return {"n": len(diff), "mean_diff": float(np.mean(diff)) if len(diff) else np.nan, "p": 1.0,
                "ci95": [np.nan, np.nan]}
    p = stats.wilcoxon(diff).pvalue
    return {"n": len(diff), "mean_diff": float(diff.mean()), "p": float(p),
            "ci95": list(bootstrap_ci(diff, EV["bootstrap"], EV["alpha"]))}


def per_user(model, a, b):
    """NDCG por usuario (promedio sobre semillas) en la época que usa cada regla."""
    means = {}
    for rule in (a, b):
        per_seed = []
        for _, r in ev[(ev.model == model) & (ev.rule == rule)].iterrows():
            arr = np.load(P["logs_dir"] / f"{model}_seed{int(r.seed)}_test_ndcg.npy")
            per_seed.append(arr[int(r.used_epoch) - 1])
        means[rule] = np.nanmean(np.stack(per_seed), axis=0)
    d = means[a] - means[b]
    d = d[~np.isnan(d)]
    p = stats.wilcoxon(d).pvalue if len(d) > 1 and not np.allclose(d, 0) else 1.0
    return {"n_users": int(len(d)), "mean_diff": float(d.mean()), "p": float(p)}


results, raw_p = {}, {}
for model in ev.model.unique():
    r = {
        "H1a_gini_ges_vs_patience": paired(model, "ges", "patience", "test_gini"),
        "H1b_gini_gesnorm_vs_patience": paired(model, "ges_norm", "patience", "test_gini"),
        "H2_gini_faer_vs_gesnorm": paired(model, "faer", "ges_norm", "test_gini"),
        "H2_epochs_faer_vs_gesnorm": paired(model, "faer", "ges_norm", "stop_epoch"),
        "H2_ndcg_faer_vs_gesnorm_users": per_user(model, "faer", "ges_norm"),
    }
    # no inferioridad de NDCG: el límite inferior del IC de la diferencia relativa > −margen
    f = ev[(ev.model == model) & (ev.rule == "faer")].set_index("seed").test_ndcg
    g = ev[(ev.model == model) & (ev.rule == "ges_norm")].set_index("seed").test_ndcg
    rel = ((f - g) / g).dropna().values
    lo, hi = bootstrap_ci(rel, EV["bootstrap"], EV["alpha"]) if len(rel) > 1 else (np.nan, np.nan)
    r["H2_ndcg_noninferiority"] = {"rel_diff_mean": float(np.mean(rel)) if len(rel) else np.nan,
                                   "ci95": [lo, hi], "margin": -EV["ndcg_noninferiority_margin"],
                                   "pass": bool(lo > -EV["ndcg_noninferiority_margin"])}
    for name in ("H1a_gini_ges_vs_patience", "H1b_gini_gesnorm_vs_patience",
                 "H2_gini_faer_vs_gesnorm", "H2_ndcg_faer_vs_gesnorm_users"):
        raw_p[f"{model}:{name}"] = r[name]["p"]
    results[model] = r

adj = holm(raw_p)
for key, p in adj.items():
    model, name = key.split(":")
    results[model][name]["p_holm"] = p
    results[model][name]["significant"] = p < EV["alpha"]
save_json(results, P["results_dir"] / "05_tests.json")

# ── Figura 1: curvas por época con puntos de parada ───────────
for model in ev.model.unique():
    logs = [pd.read_csv(P["logs_dir"] / f"{model}_seed{s}.csv") for s in T["evaluation_seeds"]
            if (P["logs_dir"] / f"{model}_seed{s}.csv").exists()]
    mean = pd.concat(logs).groupby("epoch").mean(numeric_only=True)
    fig, axes = plt.subplots(3, 1, figsize=(7, 8), sharex=True)
    for ax, col, lab in zip(axes, ["val_ndcg", "test_gini", "spectral_ratio"],
                            ["NDCG@10 (validación)", "Gini@10 (prueba) ↓", "σ₁²/Σσₖ² (Lin et al.)"]):
        ax.plot(mean.index, mean[col], color="black", lw=1.2)
        ax.set_ylabel(lab)
        for rule, ls in zip(["patience", "ges", "ges_norm", "faer"], [":", "--", "-.", "-"]):
            ep = ev[(ev.model == model) & (ev.rule == rule)].stop_epoch.mean()
            ax.axvline(ep, ls=ls, lw=1, color="gray" if rule != "faer" else "tab:purple",
                       label=LABEL[rule] if ax is axes[0] else None)
    axes[0].legend(fontsize=8, frameon=False)
    axes[-1].set_xlabel("Época")
    fig.suptitle(f"{model}: precisión, equidad y sesgo espectral durante el entrenamiento")
    fig.tight_layout()
    fig.savefig(P["results_dir"] / f"fig1_{model}.png", dpi=200)
    plt.close(fig)

# ── Figura 2: Pareto épocas ahorradas vs cambio de Gini ───────
sweep = pd.read_csv(P["results_dir"] / "04_sweep.csv")
sw = sweep[sweep.split == "eval"]
full_gini = ev[ev.rule == "full"].groupby(["model", "seed"]).test_gini.mean()
for model in ev.model.unique():
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for rule, color in (("ges_norm", "gray"), ("faer", "tab:purple")):
        s = sw[(sw.model == model) & (sw.rule == rule)].copy()
        s["dgini"] = s.test_gini.values - full_gini.loc[model].reindex(s.seed).values
        pts = s.groupby("param")[["epochs_saved_frac", "dgini"]].mean().sort_values("epochs_saved_frac")
        ax.plot(pts.epochs_saved_frac * 100, pts.dgini, "o-", color=color, ms=3, label=LABEL[rule])
    for rule, marker in (("patience", "s"), ("ges", "^")):
        s = ev[(ev.model == model) & (ev.rule == rule)].copy()
        s["dgini"] = s.test_gini.values - full_gini.loc[model].reindex(s.seed).values
        ax.scatter(s.epochs_saved_frac.mean() * 100, s.dgini.mean(), marker=marker,
                   color="black", zorder=3, label=LABEL[rule])
    ax.axhline(0, color="black", lw=0.5)
    ax.set_xlabel("Épocas ahorradas respecto a Full (%)")
    ax.set_ylabel("Cambio de Gini@10 respecto a Full (↓ mejor)")
    ax.set_title(f"{model}: ahorro de entrenamiento vs equidad")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(P["results_dir"] / f"fig2_{model}.png", dpi=200)
    plt.close(fig)

for model, r in results.items():
    print(f"\n{model}")
    for name, v in r.items():
        if "p_holm" in v:
            print(f"  {name:36s} Δ={v['mean_diff']:+.4f}  p_holm={v['p_holm']:.4f}"
                  f"{'  *' if v['significant'] else ''}")
    ni = r["H2_ndcg_noninferiority"]
    print(f"  H2 no inferioridad NDCG: Δrel={ni['rel_diff_mean']:+.3%} "
          f"IC95=[{ni['ci95'][0]:+.3%}, {ni['ci95'][1]:+.3%}] → {'PASA' if ni['pass'] else 'FALLA'}")
