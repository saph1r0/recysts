"""
09_results_figures.py · figuras de RESULTADOS (fase 6 + análisis exploratorio).

SOLO LEE archivos ya generados. Todo número que aparece en una figura se calcula
aquí desde esos archivos y se guarda en results/figures/*.csv (trazabilidad).
Solo se usan semillas de EVALUACIÓN para reportar; la opción A fija sus metas
de equidad con semillas de CALIBRACIÓN y validación (sin mirar la prueba).

  R1_trajectories     curvas por época (media y rango entre semillas) con la época
                      que usa cada regla marcada encima                       [confirmatorio]
  R2_epoch_vs_fair    Gini y cobertura en prueba vs época usada, todas las reglas [exploratorio]
  R3_spectral         mecanismo: ratio espectral σ1²/Σσk² vs Gini en cada época  [exploratorio]
  R4_fairness_price   opción A: parada con meta de equidad en validación →
                      energía y NDCG que cuesta cada nivel de Gini           [exploratorio]
  R5_hypotheses       pruebas preregistradas H1–H2 (05_tests.json)           [confirmatorio]
  R6_ges_energy       sensibilidad de GES a la escala de energía             [exploratorio]
  R7_arms             brazos de ciclo de vida A0–A5 (H4)                      [confirmatorio]
  R8_faer_v2          Estudio 2: FAER v2 frente a FAER v1 y Budget+R (H5–H7)  [confirmatorio]
  R9_frontier         Estudio 3: cada método frente a la frontera energía–equidad
                      de bpr (H8–H9)                                         [confirmatorio]
  R10_kuairand        Estudio 4: réplica en KuaiRand-Pure (H10–H11) y forma del NDCG de
                      prueba en KuaiRec frente a KuaiRand                     [confirmatorio]

Uso:  python 09_results_figures.py            # etiquetas en inglés (artículo JOIV)
      python 09_results_figures.py --lang es  # etiquetas en español
"""
import argparse
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
import pandas as pd
from scipy import stats

from common import ROOT, load_config, load_json

ap = argparse.ArgumentParser()
ap.add_argument("--lang", choices=["en", "es"], default="en")
LANG = ap.parse_args().lang


def L(en, es):
    return en if LANG == "en" else es


cfg = load_config()
P, T = cfg["paths"], cfg["training"]
EVAL, CALIB, E = T["evaluation_seeds"], T["calibration_seeds"], T["max_epochs"]
OUT = P["results_dir"] / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ── estilo ────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#E5E7EB", "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.bbox": "tight", "figure.dpi": 110,
})
MODEL = {"mf": "MF-BPR", "lightgcn": "LightGCN"}
MODEL_C = {"mf": "#0F766E", "lightgcn": "#B45309"}
RULES = ["full", "patience", "ges", "ges_norm", "faer"]
RULE_L = {"full": "Full (200)", "patience": "Patience", "ges": "GES (Spillo)",
          "ges_norm": "GES-norm", "faer": "FAER"}
RULE_C = {"full": "#111827", "patience": "#2563EB", "ges": "#F59E0B",
          "ges_norm": "#64748B", "faer": "#7C3AED"}
RULE_M = {"full": "X", "patience": "s", "ges": "^", "ges_norm": "D", "faer": "o"}
POP_C = "#DC2626"


def save(fig, name, data: dict | None = None):
    fig.savefig(OUT / f"{name}.png", dpi=300)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    for suffix, df in (data or {}).items():
        df.to_csv(OUT / f"{name}{suffix}.csv", index=False)
    print(f"  ✓ {name}")


def caption(fig, text):
    fig.text(0.5, -0.01, textwrap.fill(text, 110), ha="center", va="top", fontsize=8, color="#6B7280")


# ── datos ─────────────────────────────────────────────────────
def load_logs(model, seeds):
    out = {}
    for s in seeds:
        f = P["logs_dir"] / f"{model}_seed{s}.csv"
        if f.exists():
            out[s] = pd.read_csv(f)
    return out


logs = {m: load_logs(m, EVAL) for m in T["models"]}
cal_logs = {m: load_logs(m, CALIB) for m in T["models"]}
models = [m for m in T["models"] if logs[m]]
stops = pd.read_csv(P["results_dir"] / "04_stops.csv")
ev = stops[stops.split == "eval"]
pop_ndcg = load_json(P["results_dir"] / "01_data_report.json")["sanity"]["ndcg_popularity"]
has_energy = all(d.cum_energy_kwh.notna().all() for m in models for d in logs[m].values())
COST_COL = "cum_energy_kwh" if has_energy else "cum_train_seconds"
COST_SCALE = 1000.0 if has_energy else 1.0
COST_LABEL = L("Training energy (Wh)", "Energía de entrenamiento (Wh)") if has_energy \
    else L("Training time (s)", "Tiempo de entrenamiento (s)")


def stack(model, col):
    return np.stack([d[col].values for d in logs[model].values()])


print(f"Semillas de evaluación: {len(logs[models[0]])} · modelos: {models} · salida: {OUT}")

# ══════════════════════════════════════════════════════════════
# R1 · trayectorias por época con las reglas encima
# ══════════════════════════════════════════════════════════════
panels = [("test_ndcg", L("NDCG@10 (test) ↑", "NDCG@10 (prueba) ↑")),
          ("test_gini", L("Gini@10 (test) ↓", "Gini@10 (prueba) ↓")),
          ("test_coverage", L("Catalog coverage (test) ↑", "Cobertura del catálogo (prueba) ↑")),
          ("spectral_ratio", "σ₁² / Σσₖ²  " + L("(popularity direction)", "(dirección de popularidad)"))]
panels = [p for p in panels if all(p[0] in d for m in models for d in logs[m].values())]
fig, axes = plt.subplots(len(panels), len(models), figsize=(3.6 * len(models), 2.15 * len(panels)),
                         sharex=True, squeeze=False)
rows = []
ep = np.arange(1, E + 1)
for c, m in enumerate(models):
    for r, (col, lab) in enumerate(panels):
        ax = axes[r, c]
        Y = stack(m, col)
        ax.fill_between(ep, Y.min(0), Y.max(0), color=MODEL_C[m], alpha=0.15, lw=0)
        ax.plot(ep, Y.mean(0), color=MODEL_C[m], lw=1.6)
        rows += [{"model": m, "metric": col, "epoch": e, "mean": mu, "min": lo, "max": hi}
                 for e, mu, lo, hi in zip(ep, Y.mean(0), Y.min(0), Y.max(0))]
        if col == "test_ndcg":
            ax.axhline(pop_ndcg, color=POP_C, ls="--", lw=1)
            ax.text(1.1, pop_ndcg, L(f" Popularity = {pop_ndcg:.3f}", f" Popularidad = {pop_ndcg:.3f}"),
                    color=POP_C, fontsize=7.5, va="bottom")
        if col in ev.columns:
            for rule in RULES:
                sub = ev[(ev.model == m) & (ev.rule == rule)]
                if len(sub):
                    ax.scatter(sub.used_epoch.mean(), sub[col].mean(), marker=RULE_M[rule], s=46,
                               color=RULE_C[rule], edgecolor="white", lw=0.8, zorder=5,
                               label=RULE_L[rule] if (r == 0 and c == 0) else None)
        ax.set_xscale("log")
        if c == 0:
            ax.set_ylabel(lab)
        if r == 0:
            ax.set_title(MODEL[m], color=MODEL_C[m])
    axes[-1, c].set_xlabel(L("Epoch (log scale)", "Época (escala log)"))
fig.legend(loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), fontsize=8)
fig.suptitle(L("Every stopping rule picks a point on the SAME trajectory",
               "Todas las reglas de parada eligen un punto de la MISMA trayectoria"),
             y=1.06, fontsize=11, fontweight="bold")
fig.tight_layout()
caption(fig, L(f"Line = mean of {len(logs[models[0]])} evaluation seeds · band = min–max · "
               "markers = mean epoch and mean metric of each rule.",
               f"Línea = media de {len(logs[models[0]])} semillas de evaluación · banda = mín–máx · "
               "marcadores = época y métrica media de cada regla."))
save(fig, "R1_trajectories", {"": pd.DataFrame(rows)})

# ══════════════════════════════════════════════════════════════
# R2 · la equidad depende de la época usada, no de la regla
# ══════════════════════════════════════════════════════════════
fair_cols = [c for c in ("test_gini", "test_coverage") if c in ev.columns]
fig, axes = plt.subplots(len(fair_cols), len(models), figsize=(3.6 * len(models), 2.8 * len(fair_cols)),
                         squeeze=False)
rho_rows = []
for c, m in enumerate(models):
    em = ev[ev.model == m]
    for r, col in enumerate(fair_cols):
        ax = axes[r, c]
        Y = stack(m, col)
        ax.plot(ep, Y.mean(0), color="#D1D5DB", lw=3, zorder=1,
                label=L("mean trajectory", "trayectoria media") if (r == 0 and c == 0) else None)
        other = em[~em.rule.isin(RULES)]
        ax.scatter(other.used_epoch, other[col], s=10, color="#9CA3AF", alpha=0.6, zorder=2,
                   label=L("GES grid", "grilla GES") if (r == 0 and c == 0) else None)
        for rule in RULES:
            sub = em[em.rule == rule]
            ax.scatter(sub.used_epoch, sub[col], marker=RULE_M[rule], s=26, color=RULE_C[rule],
                       edgecolor="white", lw=0.5, zorder=3,
                       label=RULE_L[rule] if (r == 0 and c == 0) else None)
        rho, p = stats.spearmanr(em.used_epoch, em[col])
        rho_rows.append({"model": m, "metric": col, "spearman_rho": rho, "p": p, "n": len(em)})
        ax.set_xscale("log")
        x0 = max(1, em.used_epoch.min() / 1.4)                   # zona que usan las reglas
        vis = np.concatenate([em[col].values, Y.mean(0)[ep >= x0]])
        pad = 0.08 * (vis.max() - vis.min() + 1e-9)
        ax.set_xlim(x0, E * 1.15)
        ax.set_ylim(vis.min() - pad, vis.max() + pad)
        ax.set_ylabel({"test_gini": "Gini@10 ↓", "test_coverage": L("Coverage ↑", "Cobertura ↑")}[col])
        ax.set_title(f"{MODEL[m]}  ·  Spearman ρ = {rho:+.3f}  (n = {len(em)})", color=MODEL_C[m], fontsize=9)
        if r == len(fair_cols) - 1:
            ax.set_xlabel(L("Epoch used by the rule (log)", "Época usada por la regla (log)"))
fig.legend(loc="upper center", ncol=7, bbox_to_anchor=(0.5, 1.03), fontsize=7.5)
fig.suptitle(L("Fairness is set by WHEN training stops, not by WHICH rule stops it",
               "La equidad la fija CUÁNDO se para, no QUÉ regla para"), y=1.07, fontsize=11, fontweight="bold")
fig.tight_layout()
caption(fig, L("Every evaluation run of every rule (04_stops.csv). The x-axis starts just before the earliest epoch "
               "any rule used; the random-initialisation epochs are shown in R1.",
               "Todas las corridas de evaluación de todas las reglas (04_stops.csv). El eje x empieza justo antes "
               "de la primera época usada por alguna regla; las épocas de inicialización aleatoria están en R1."))
save(fig, "R2_epoch_vs_fair", {"_spearman": pd.DataFrame(rho_rows)})

# ══════════════════════════════════════════════════════════════
# R3 · mecanismo espectral (Lin et al. 2025)
# ══════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, len(models), figsize=(3.8 * len(models), 3.2), squeeze=False)
mech = []
for c, m in enumerate(models):
    ax = axes[0, c]
    df = pd.concat([d.assign(seed=s) for s, d in logs[m].items()])
    sc = ax.scatter(df.spectral_ratio, df.test_gini, c=df.epoch, cmap="viridis",
                    norm=LogNorm(1, E), s=6, alpha=0.8, lw=0)
    after = df[df.epoch >= 10]                       # tras la fase inicial aleatoria
    rho_all = stats.spearmanr(df.spectral_ratio, df.test_gini)[0]
    rho_10 = stats.spearmanr(after.spectral_ratio, after.test_gini)[0]
    mech.append({"model": m, "rho_all_epochs": rho_all, "rho_epoch_ge_10": rho_10, "n": len(df)})
    ax.text(0.03, 0.97, L(f"ρ (epoch ≥ 10) = {rho_10:+.3f}\nρ (all epochs) = {rho_all:+.3f}",
                          f"ρ (época ≥ 10) = {rho_10:+.3f}\nρ (todas) = {rho_all:+.3f}"),
            transform=ax.transAxes, va="top", fontsize=8.5, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E5E7EB"))
    ax.set_xlabel("σ₁² / Σσₖ²")
    ax.set_ylabel("Gini@10 (test) ↓" if c == 0 else "")
    ax.set_title(MODEL[m], color=MODEL_C[m])
cb = fig.colorbar(sc, ax=axes.ravel().tolist(), pad=0.02)
cb.set_label(L("Epoch", "Época"))
fig.suptitle(L("Exposure concentrates when one spectral direction dominates the score matrix",
               "La exposición se concentra cuando una dirección espectral domina los puntajes"),
             y=1.03, fontsize=11, fontweight="bold")
save(fig, "R3_spectral", {"": pd.DataFrame(mech)})

# ══════════════════════════════════════════════════════════════
# R4 · opción A: precio de la equidad (parada con meta de Gini en validación)
# ══════════════════════════════════════════════════════════════
def fair_stop(df, target):
    """Primera época DESPUÉS del pico de val_gini en que val_gini ≤ meta (decide con validación)."""
    g = df.val_gini.values
    peak = int(np.argmax(g))
    hit = np.where(g[peak:] <= target)[0]
    return (peak + int(hit[0]) + 1, True) if len(hit) else (len(g), False)


price = []
for m in models:
    cal = list(cal_logs[m].values()) or list(logs[m].values())   # metas SOLO con calibración
    hi = np.mean([d.val_gini.max() for d in cal])
    lo = np.mean([d.val_gini.iloc[-1] for d in cal])
    for target in np.linspace(hi, lo, 14)[1:]:
        for s, d in logs[m].items():
            e, ok = fair_stop(d, target)
            r = d.iloc[e - 1]
            price.append({"model": m, "target_val_gini": target, "seed": s, "stop_epoch": e, "reached": ok,
                          "cost": r[COST_COL] * COST_SCALE, "test_gini": r.test_gini, "test_ndcg": r.test_ndcg,
                          "test_coverage": r.get("test_coverage", np.nan)})
price = pd.DataFrame(price)
curve = price.groupby(["model", "target_val_gini"]).agg(
    stop_epoch=("stop_epoch", "mean"), reached=("reached", "mean"), cost=("cost", "mean"),
    test_gini=("test_gini", "mean"), test_ndcg=("test_ndcg", "mean"),
    test_coverage=("test_coverage", "mean")).reset_index()

fig, axes = plt.subplots(len(models), 2, figsize=(7.6, 3.0 * len(models)), squeeze=False)
for r, m in enumerate(models):
    cm = curve[curve.model == m].sort_values("cost")
    em = ev[ev.model == m]
    for c, (col, lab) in enumerate([("test_gini", "Gini@10 (test) ↓"), ("test_ndcg", "NDCG@10 (test) ↑")]):
        ax = axes[r, c]
        ax.plot(cm.cost, cm[col], "-", color=MODEL_C[m], lw=2, zorder=2,
                label=L("fairness-target stopping", "parada con meta de equidad") if r == 0 and c == 0 else None)
        ax.scatter(cm.cost, cm[col], s=14, color=MODEL_C[m], zorder=3)
        for rule in RULES:
            sub = em[em.rule == rule]
            if len(sub):
                x = (sub.energy_kwh.mean() * 1000) if has_energy else sub.train_seconds.mean()
                ax.scatter(x, sub[col].mean(), marker=RULE_M[rule], s=60, color=RULE_C[rule],
                           edgecolor="white", lw=0.8, zorder=4,
                           label=RULE_L[rule] if r == 0 and c == 0 else None)
        if col == "test_ndcg":
            ax.axhline(pop_ndcg, color=POP_C, ls="--", lw=1)
            ax.text(ax.get_xlim()[1], pop_ndcg, L("Popularity ", "Popularidad "), color=POP_C,
                    fontsize=7.5, ha="right", va="bottom")
        ax.set_ylabel(lab)
        ax.set_title(f"{MODEL[m]}", color=MODEL_C[m])
        if r == len(models) - 1:
            ax.set_xlabel(COST_LABEL)
fig.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03), fontsize=7.5)
fig.suptitle(L("The price of fairness: energy and accuracy needed for each Gini level  [exploratory]",
               "El precio de la equidad: energía y precisión de cada nivel de Gini  [exploratorio]"),
             y=1.07, fontsize=11, fontweight="bold")
fig.tight_layout()
save(fig, "R4_fairness_price", {"": curve, "_per_seed": price})

# ══════════════════════════════════════════════════════════════
# R5 · pruebas preregistradas (forest plot)
# ══════════════════════════════════════════════════════════════
f_tests = P["results_dir"] / "05_tests.json"
if f_tests.exists():
    tests = load_json(f_tests)
    rows = []
    for m, res in tests.items():
        for name, v in res.items():
            if isinstance(v, dict) and "ci95" in v and "mean_diff" in v:
                lo_, hi_ = (v["ci95"] + [np.nan, np.nan])[:2]
                rows.append({"model": m, "test": name, "diff": v["mean_diff"], "lo": lo_, "hi": hi_,
                             "p_holm": v.get("p_holm", np.nan), "significant": v.get("significant", False)})
    fr = pd.DataFrame(rows)
    fr = fr[~fr.test.str.contains("epochs")]                       # épocas: no es una hipótesis
    ni = pd.DataFrame([{"model": m, **res["H2_ndcg_noninferiority"]} for m, res in tests.items()
                       if "H2_ndcg_noninferiority" in res])
    pretty = {"H1a_gini_ges_vs_patience": "H1a  Gini: GES − Patience",
              "H1b_gini_gesnorm_vs_patience": "H1b  Gini: GES-norm − Patience",
              "H2_gini_faer_vs_gesnorm": "H2   Gini: FAER − GES-norm"}
    fr["label"] = fr.test.map(lambda t: pretty.get(t, t.replace("_", " ")))
    labels = list(dict.fromkeys(fr.label))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 0.55 * len(labels) * len(models) + 1.6),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    ax = axes[0]
    yt, yl = [], []
    for i, lab in enumerate(labels):
        for j, m in enumerate(models):
            row = fr[(fr.label == lab) & (fr.model == m)]
            if row.empty:
                continue
            row = row.iloc[0]
            y = -(i * (len(models) + 0.8) + j)
            ax.errorbar(row["diff"], y, xerr=[[row["diff"] - row.lo], [row.hi - row["diff"]]],
                        fmt="o", color=MODEL_C[m], ms=6, capsize=3, lw=1.5,
                        mfc=MODEL_C[m] if row.significant else "white")
            ax.text(1.01, y, f"p_Holm={row.p_holm:.3f}{' *' if row.significant else ''}",
                    transform=ax.get_yaxis_transform(), va="center", fontsize=7.5, color=MODEL_C[m])
            yt.append(y)
            yl.append(f"{lab}  [{MODEL[m]}]")
    ax.axvline(0, color="#111827", lw=0.8)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.set_yticks(yt, yl, fontsize=8)
    ax.set_xlabel(L("Paired difference (mean over 10 seeds, 95% bootstrap CI)",
                    "Diferencia pareada (media de 10 semillas, IC 95% bootstrap)"))
    ax.set_title(L("H1–H2: fairness  (filled = significant after Holm)",
                   "H1–H2: equidad  (relleno = significativo tras Holm)"), loc="left")
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    for j, r_ in ni.reset_index(drop=True).iterrows():
        m = r_.model
        lo_, hi_ = r_.ci95
        ax.errorbar(r_.rel_diff_mean * 100, -j, xerr=[[(r_.rel_diff_mean - lo_) * 100], [(hi_ - r_.rel_diff_mean) * 100]],
                    fmt="o", color=MODEL_C[m], ms=7, capsize=3, lw=1.5)
        ax.text(hi_ * 100, -j + 0.18, L("PASSES" if r_["pass"] else "FAILS", "PASA" if r_["pass"] else "FALLA"),
                fontsize=8, fontweight="bold", color="#15803D" if r_["pass"] else POP_C)
    ax.axvline(r_.margin * 100 if len(ni) else -2, color=POP_C, ls="--", lw=1)
    ax.axvline(0, color="#111827", lw=0.8)
    ax.set_yticks(-np.arange(len(ni)), [MODEL[m] for m in ni.model])
    ax.set_ylim(-len(ni) + 0.4, 0.6)
    ax.set_xlabel(L("Relative NDCG@10 difference FAER vs GES-norm (%)",
                    "Diferencia relativa de NDCG@10 FAER vs GES-norm (%)"))
    ax.set_title(L("H2: non-inferiority (margin −2%)", "H2: no inferioridad (margen −2%)"), loc="left")
    ax.grid(axis="y", visible=False)
    fig.suptitle(L("Preregistered tests (evaluation seeds 10–19)", "Pruebas preregistradas (semillas 10–19)"),
                 y=1.02, fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "R5_hypotheses", {"": fr, "_noninferiority": ni.assign(ci95=ni.ci95.astype(str))})

# ══════════════════════════════════════════════════════════════
# R6 · sensibilidad de GES a la escala de energía
# ══════════════════════════════════════════════════════════════
f_ges = P["results_dir"] / "exploratory_ges_energy_scale.csv"
if f_ges.exists():
    gs = pd.read_csv(f_ges)
    agg = gs.groupby(["model", "factor"]).agg(stop=("stop", "mean"), stop_sd=("stop", "std"),
                                              dgini=("dgini_vs_patience", "mean"),
                                              dgini_sd=("dgini_vs_patience", "std")).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for m in agg.model.unique():
        a = agg[agg.model == m]
        axes[0].errorbar(a.factor, a.stop, yerr=a.stop_sd, fmt="o-", color=MODEL_C[m], capsize=3, label=MODEL[m])
        pat = ev[(ev.model == m) & (ev.rule == "patience")].used_epoch.mean()
        axes[0].axhline(pat, color=MODEL_C[m], ls=":", lw=1)
        axes[0].text(a.factor.max(), pat, L(f" Patience ({MODEL[m]})", f" Patience ({MODEL[m]})"),
                     color=MODEL_C[m], fontsize=7, va="bottom", ha="right")
        axes[1].errorbar(a.factor, a.dgini, yerr=a.dgini_sd, fmt="o-", color=MODEL_C[m], capsize=3)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(agg.factor.unique()), [f"×{f:g}" for f in sorted(agg.factor.unique())])
        ax.axvline(1, color="#9CA3AF", lw=0.8)
        ax.set_xlabel(L("Energy per epoch relative to measured (×1 = this laptop, Peru grid)",
                        "Energía por época relativa a la medida (×1 = esta laptop, red de Perú)"), fontsize=8)
    axes[0].set_ylabel(L("GES stop epoch (mean ± SD)", "Época de parada de GES (media ± DE)"))
    axes[0].legend(fontsize=8)
    axes[1].axhline(0, color="#111827", lw=0.8)
    axes[1].set_ylabel(L("ΔGini GES − Patience", "ΔGini GES − Patience"))
    fig.suptitle(L("With absolute thresholds, GES depends on hardware and grid  [exploratory]",
                   "Con umbrales absolutos, GES depende del hardware y la red  [exploratorio]"),
                 y=1.03, fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "R6_ges_energy", {"": agg})

# ══════════════════════════════════════════════════════════════
# R7 · brazos de ciclo de vida
# ══════════════════════════════════════════════════════════════
f_arms = P["results_dir"] / "06_arms.csv"
if f_arms.exists():
    arms = pd.read_csv(f_arms)
    order = [a for a in ["A0_none", "A1_global", "A2_phase", "A3_phase_mature", "A4_random_groups",
                         "A5_global_matched"] if a in set(arms.arm)]
    ARM_C = {"A0_none": "#9CA3AF", "A1_global": "#64748B", "A2_phase": "#0F766E", "A3_phase_mature": "#14B8A6",
             "A4_random_groups": "#B45309", "A5_global_matched": "#F59E0B"}
    short = {a: a.split("_")[0] for a in order}
    cols = [("test_ndcg", "NDCG@10 ↑"), ("test_gini", "Gini@10 ↓"), ("test_aplt", L("Long-tail share ↑", "Cuota cola larga ↑"))]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
    rng = np.random.default_rng(0)
    for ax, (col, lab) in zip(axes, cols):
        for k, a in enumerate(order):
            v = arms[arms.arm == a][col].values
            ax.bar(k, v.mean(), color=ARM_C[a], alpha=0.85, width=0.7)
            ax.scatter(k + rng.uniform(-0.18, 0.18, len(v)), v, s=9, color="#111827", alpha=0.6, zorder=3)
        ax.set_xticks(range(len(order)), [short[a] for a in order])
        ax.set_ylabel(lab)
        lo_, hi_ = arms[col].min(), arms[col].max()
        ax.set_ylim(max(0, lo_ - 0.1 * (hi_ - lo_ + 1e-9)), hi_ + 0.1 * (hi_ - lo_ + 1e-9))
    f_t = P["results_dir"] / "06_arms_tests.json"
    if f_t.exists():
        h4 = load_json(f_t).get("H4_supported", {})
        txt = "  ·  ".join(f"{k.split('_')[0]}: {L('supported' if v else 'not supported', 'se apoya' if v else 'no se apoya')}"
                          for k, v in h4.items())
        axes[0].text(0, -0.28, "H4 → " + txt, transform=axes[0].transAxes, fontsize=8, fontweight="bold")
    fig.suptitle(L("Lifecycle-aware LoRA vs controls (A4 random groups, A5 size-matched)",
                   "LoRA por fase vs controles (A4 grupos aleatorios, A5 mismo tamaño)"),
                 y=1.03, fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, "R7_arms", {"": arms.groupby("arm")[[c for c, _ in cols]].agg(["mean", "std"]).reset_index()})

# ══════════════════════════════════════════════════════════════
# R8 · Estudio 2: FAER v2 (corrección de popularidad + suavizado) — H5, H6, H7
# ══════════════════════════════════════════════════════════════
f_s2, f_c2, f_t2 = (P["results_dir"] / f for f in ("12_stops.csv", "12_calibration.json", "13_tests.json"))
if f_s2.exists() and f_c2.exists() and f_t2.exists():
    V2 = cfg["faer_v2"]
    st2 = pd.read_csv(f_s2)
    ev2 = st2[st2.split == "eval"]
    cal2, tests2 = load_json(f_c2), load_json(f_t2)
    # color = familia de la regla · relleno = con corrección α* · hueco = sin corrección
    FAM = {"patience": ("patience", False), "patience_r": ("patience", True),
           "faer_v1": ("faer", False), "faer_v2": ("faer", True),
           "budget": ("ges", False), "budget_r": ("ges", True), "full": ("full", False)}
    V2_L = {"full": "Full (200)", "patience": "Patience", "patience_r": "Patience+R", "faer_v1": "FAER v1",
            "faer_v2": "FAER v2", "budget": L("Budget (fixed epoch)", "Budget (época fija)"), "budget_r": "Budget+R"}
    for m in [m for m in V2["models"] if m in tests2]:
        a_star = cal2[m]["alpha_star"]
        tag = f"a{int(round(a_star * 100)):03d}"
        lg = [pd.read_csv(f) for s_ in V2["evaluation_seeds"]
              if (f := P["logs_v2_dir"] / f"{m}_seed{s_}.csv").exists()]
        if not lg:
            continue
        raw = np.stack([d.test_gini.values for d in lg]).mean(0)
        cor = np.stack([d[f"test_gini_{tag}"].values for d in lg]).mean(0)
        em = ev2[ev2.model == m]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), gridspec_kw={"width_ratios": [1.5, 1, 1.1]})

        ax = axes[0]                                    # ── dónde cae cada regla ──
        ax.plot(ep, raw, color="#9CA3AF", lw=2, ls="--", zorder=1,
                label=L("trajectory, no correction", "trayectoria sin corrección"))
        ax.plot(ep, cor, color=MODEL_C[m], lw=2, zorder=1,
                label=L(f"trajectory, correction α* = {a_star:g}", f"trayectoria con corrección α* = {a_star:g}"))
        for rule, (fam, filled) in FAM.items():
            sub = em[em.rule == rule]
            if sub.empty:
                continue
            c_ = RULE_C[fam]
            ax.scatter(sub.used_epoch, sub.test_gini, marker=RULE_M[fam], s=14, lw=0.8, alpha=0.55, zorder=2,
                       facecolor=c_ if filled else "white", edgecolor=c_)
            ax.scatter(sub.used_epoch.mean(), sub.test_gini.mean(), marker=RULE_M[fam], s=70, lw=1.6, zorder=4,
                       facecolor=c_ if filled else "white", edgecolor=c_, label=V2_L[rule])
        ax.set_xscale("log")
        ax.set_xlim(max(1, em.used_epoch.min() / 1.5), E * 1.15)
        vis = np.concatenate([em.test_gini.values, raw[ep >= ax.get_xlim()[0]], cor[ep >= ax.get_xlim()[0]]])
        ax.set_ylim(vis.min() - 0.004, vis.max() + 0.004)
        ax.set_xlabel(L("Epoch used by the rule (log)", "Época usada por la regla (log)"))
        ax.set_ylabel("Gini@10 (test) ↓")
        ax.set_title(L("Where each rule lands", "Dónde cae cada regla"), loc="left")
        ax.legend(fontsize=7, loc="lower left")

        res = tests2[m]
        ax = axes[1]                                    # ── H5 y H6 ──
        hyp = [("H5_gini_v2_vs_v1", "H5  FAER v2 − FAER v1"), ("H6_gini_v2_vs_budget_r", "H6  FAER v2 − Budget+R")]
        for j, (key, lab) in enumerate(hyp):
            v = res[key]
            ax.errorbar(v["mean_diff"], -j, xerr=[[v["mean_diff"] - v["ci95"][0]], [v["ci95"][1] - v["mean_diff"]]],
                        fmt="o", color=RULE_C["faer"], ms=7, capsize=3, lw=1.5,
                        mfc=RULE_C["faer"] if v["supported"] else "white")
            ax.text(v["mean_diff"], -j + 0.2, f"p_Holm = {v['p_holm']:.3f}", fontsize=7.5, ha="center", color="#374151")
        ax.axvline(0, color="#111827", lw=0.8)
        ax.set_yticks(-np.arange(len(hyp)), [lab for _, lab in hyp], fontsize=8)
        ax.set_ylim(-len(hyp) + 0.4, 0.6)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        ax.set_xlabel(L("Paired Gini@10 difference\n(mean of 10 seeds, 95% bootstrap CI)",
                        "Diferencia pareada de Gini@10\n(media de 10 semillas, IC 95% bootstrap)"))
        ax.set_title(L("H5–H6: fairness (filled = supported)", "H5–H6: equidad (relleno = se apoya)"), loc="left")
        ax.grid(axis="y", visible=False)

        ax = axes[2]                                    # ── H7 ──
        ni2 = [("H7_ndcg_noninf_vs_v1", "vs FAER v1"), ("H7_ndcg_noninf_vs_budget_r", "vs Budget+R")]
        for j, (key, lab) in enumerate(ni2):
            v = res[key]
            lo_, hi_ = v["ci95"]
            ax.errorbar(v["rel_diff_mean"] * 100, -j, fmt="o", color=RULE_C["faer"], ms=7, capsize=3, lw=1.5,
                        mfc=RULE_C["faer"] if v["pass"] else "white",
                        xerr=[[(v["rel_diff_mean"] - lo_) * 100], [(hi_ - v["rel_diff_mean"]) * 100]])
            ax.text(v["rel_diff_mean"] * 100, -j + 0.2, L("PASSES" if v["pass"] else "FAILS", "PASA" if v["pass"] else "FALLA"),
                    fontsize=8, fontweight="bold", ha="center", color="#15803D" if v["pass"] else POP_C)
        ax.axvline(res[ni2[0][0]]["margin"] * 100, color=POP_C, ls="--", lw=1)
        ax.axvline(0, color="#111827", lw=0.8)
        ax.set_yticks(-np.arange(len(ni2)), [lab for _, lab in ni2], fontsize=8)
        ax.set_ylim(-len(ni2) + 0.4, 0.6)
        ax.set_xlabel(L("Relative NDCG@10 difference (%)\n(FAER v2 − comparator; dashed = −2% margin)",
                        "Diferencia relativa de NDCG@10 (%)\n(FAER v2 − comparador; punteado = margen −2%)"))
        ax.set_title(L("H7: non-inferiority (filled = passes)", "H7: no inferioridad (relleno = pasa)"), loc="left")
        ax.grid(axis="y", visible=False)

        s0, s1 = V2["evaluation_seeds"][0], V2["evaluation_seeds"][-1]
        fig.suptitle(L(f"Study 2 · {MODEL[m]}: FAER v2 does not beat FAER v1 or a fixed-epoch correction "
                       f"(evaluation seeds {s0}–{s1})",
                       f"Estudio 2 · {MODEL[m]}: FAER v2 no supera a FAER v1 ni a la corrección en época fija "
                       f"(semillas {s0}–{s1})"), y=1.02, fontsize=11, fontweight="bold")
        fig.tight_layout()
        caption(fig, L("Left: small markers = one evaluation seed, large = mean; filled = with popularity correction, "
                       "hollow = without. Both trajectories are means over the evaluation seeds.",
                       "Izquierda: marcador pequeño = una semilla de evaluación, grande = media; relleno = con corrección "
                       "de popularidad, hueco = sin ella. Las dos trayectorias son medias de las semillas de evaluación."))
        summary = em[em.rule.isin(FAM)].groupby("rule")[["used_epoch", "test_gini", "test_ndcg", "test_coverage"]] \
            .agg(["mean", "std"])
        summary.columns = ["_".join(c) for c in summary.columns]
        traj = pd.DataFrame({"epoch": ep, "test_gini_no_correction": raw, f"test_gini_alpha_{a_star:g}": cor})
        hrows = pd.DataFrame([{"test": k, **{kk: vv for kk, vv in res[k].items() if kk != "ci95"},
                               "ci_lo": res[k]["ci95"][0], "ci_hi": res[k]["ci95"][1]}
                              for k, _ in hyp + ni2])
        suffix = "" if m == "mf" else f"_{m}"
        save(fig, f"R8_faer_v2{suffix}", {"": summary.reset_index(), "_trajectories": traj, "_hypotheses": hrows})

# ══════════════════════════════════════════════════════════════
# R9 · Estudio 3: la frontera energía–equidad de bpr y dónde cae cada método — H8, H9
# ══════════════════════════════════════════════════════════════
f_sel, f_t3 = P["results_dir"] / "14_selection.json", P["results_dir"] / "15_tests.json"
if f_sel.exists() and f_t3.exists():
    from study3 import load_log, hp_tag
    S3 = cfg["study3"]
    sel3, tests3 = load_json(f_sel), load_json(f_t3)
    B, B2 = sel3["budget_epochs"], sel3["budget2_epochs"]
    ARM_L = {"bpr": "BPR", "bpr_nol2": L("BPR, no L2", "BPR sin L2"), "popneg": "PopNeg", "resn": "ReSN", "prism": "PRISM"}
    # color = método (los mismos tonos del resto de figuras) · forma = método · relleno = B, hueco = B2
    ARM_C = {"bpr_nol2": "#64748B", "popneg": "#2563EB", "resn": "#F59E0B", "prism": "#7C3AED"}
    ARM_M = {"bpr_nol2": "D", "popneg": "s", "resn": "^", "prism": "o"}
    lg3 = {v: [d for s_ in S3["evaluation_seeds"]
               if (d := load_log(P["logs_v3_dir"], v, sel3["chosen"].get(v), s_)) is not None] for v in S3["arms"]}
    if all(lg3[v] for v in S3["arms"]):
        mean3 = {v: pd.concat(lg3[v]).groupby("epoch").mean(numeric_only=True) for v in S3["arms"]}
        ref = mean3["bpr"]
        wh = ref.cum_energy_kwh * 1000 if ref.cum_energy_kwh.notna().all() else ref.cum_train_seconds
        xlab = COST_LABEL if ref.cum_energy_kwh.notna().all() else L("Training time (s)", "Tiempo de entrenamiento (s)")
        start = int(ref.val_gini.values.argmax())                       # la frontera empieza en el pico del Gini
        fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.7), gridspec_kw={"width_ratios": [1, 1, 1.05]})
        pts = []
        for ax, col, lab in ((axes[0], "test_gini", "Gini@10 (test) ↓"), (axes[1], "test_ndcg", "NDCG@10 (test) ↑")):
            ax.plot(wh.values[start:], ref[col].values[start:], color="#111827", lw=1.8, zorder=2,
                    label=L("BPR, one point per epoch", "BPR, un punto por época") if ax is axes[0] else None)
            ax.plot(wh.values[:start + 1], ref[col].values[:start + 1], color="#111827", lw=1, ls=":", zorder=2)
            ax.axvline(wh.iloc[B2 - 1], color="#9CA3AF", lw=1, ls="--", zorder=1)
            ax.text(wh.iloc[B2 - 1], 0.02, L(" BPR validation peak", " pico de validación de BPR"), rotation=90,
                    transform=ax.get_xaxis_transform(), fontsize=7, color="#6B7280", va="bottom", ha="right")
            for v in [a for a in S3["arms"] if a != "bpr"]:
                for epoch, filled, name in ((B, True, "B"), (B2, False, "B2")):
                    m3 = mean3[v]
                    x = (m3.cum_energy_kwh.iloc[epoch - 1] * 1000) if ref.cum_energy_kwh.notna().all() \
                        else m3.cum_train_seconds.iloc[epoch - 1]
                    ax.scatter(x, m3[col].iloc[epoch - 1], marker=ARM_M[v], s=62, lw=1.5, zorder=4,
                               facecolor=ARM_C[v] if filled else "white", edgecolor=ARM_C[v],
                               label=ARM_L[v] if (ax is axes[0] and filled) else None)
                    pts.append({"arm": v, "budget": name, "epoch": epoch, "metric": col, "cost": x,
                                "value": m3[col].iloc[epoch - 1]})
            ax.set_xscale("log")
            ax.set_xlabel(xlab + L(" (log)", " (log)"))
            ax.set_ylabel(lab)
        axes[0].set_title(L("Fairness vs energy", "Equidad frente a energía"), loc="left")
        axes[1].set_title(L("Accuracy vs energy", "Precisión frente a energía"), loc="left")
        fig.legend(loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.0), fontsize=8)

        ax = axes[2]                                    # ── H9: NDCG frente a la frontera, al mismo Gini ──
        res = tests3["B"]
        for j, v in enumerate(S3["candidates"]):
            h8, h9 = res["H8"][v], res["H9"][v]
            lo_, hi_ = h9["ci95"]
            ax.errorbar(h9["rel_diff_mean"] * 100, -j, fmt=ARM_M[v], color=ARM_C[v], ms=7, capsize=3, lw=1.5,
                        mfc=ARM_C[v] if res["success"][v] else "white",
                        xerr=[[(h9["rel_diff_mean"] - lo_) * 100], [(hi_ - h9["rel_diff_mean"]) * 100]])
            ax.text(0.02, -j + 0.28,                     # a la izquierda del panel: no tapa los datos
                    f"H8 {'✓' if h8['supported'] else '✗'}  H9 {'✓' if h9['pass'] else '✗'}"
                    + L(f"  · {h9['seeds_beyond_frontier']}/{len(S3['evaluation_seeds'])} beyond frontier",
                        f"  · {h9['seeds_beyond_frontier']}/{len(S3['evaluation_seeds'])} fuera de la frontera"),
                    transform=ax.get_yaxis_transform(), fontsize=7.5, ha="left", color="#374151")
        ax.axvline(-cfg["evaluation"]["ndcg_noninferiority_margin"] * 100, color=POP_C, ls="--", lw=1)
        ax.axvline(0, color="#111827", lw=0.8)
        ax.set_yticks(-np.arange(len(S3["candidates"])),
                      [f"{ARM_L[v]} ({hp_tag(sel3['chosen'][v])})" for v in S3["candidates"]], fontsize=8)
        ax.set_ylim(-len(S3["candidates"]) + 0.4, 0.6)
        ax.set_xlabel(L("NDCG@10 vs BPR at the SAME Gini (%)\n(dashed = −2% margin; filled = H8 and H9)",
                        "NDCG@10 frente a BPR al MISMO Gini (%)\n(punteado = margen −2%; relleno = H8 y H9)"))
        ax.set_title(L(f"H9: frontier test at B = {B} epochs", f"H9: prueba de frontera en B = {B} épocas"), loc="left")
        ax.grid(axis="y", visible=False)
        s0, s1 = S3["evaluation_seeds"][0], S3["evaluation_seeds"][-1]
        fig.suptitle(L(f"Study 3 · does any training method leave BPR's energy–fairness frontier? (seeds {s0}–{s1})",
                       f"Estudio 3 · ¿algún método de entrenamiento se sale de la frontera energía–equidad de BPR? "
                       f"(semillas {s0}–{s1})"), y=1.1, fontsize=11, fontweight="bold")
        fig.tight_layout()
        caption(fig, L(f"Black line = BPR trained epoch by epoch (mean of the evaluation seeds; dotted = before its Gini peak). "
                       f"Filled markers = each method at B = {B} epochs; hollow = at B2 = {B2} epochs.",
                       f"Línea negra = BPR entrenado época por época (media de las semillas de evaluación; punteada = antes "
                       f"de su pico de Gini). Marcador relleno = cada método en B = {B} épocas; hueco = en B2 = {B2} épocas."))
        curve3 = pd.DataFrame({"epoch": ref.index, "cost": wh.values, "test_gini": ref.test_gini.values,
                               "test_ndcg": ref.test_ndcg.values, "val_ndcg": ref.val_ndcg.values})
        save(fig, "R9_frontier", {"_bpr_curve": curve3, "_methods": pd.DataFrame(pts)})

# ══════════════════════════════════════════════════════════════
# R10 · Estudio 4: réplica en KuaiRand-Pure — H10, H11
# ══════════════════════════════════════════════════════════════
S4 = cfg["study4"]
f_t4 = P["results_dir"] / "20_tests.json"
lg4 = [pd.read_csv(f) for s_ in S4["evaluation_seeds"]
       if (f := ROOT / S4["logs_dir"] / f"mf_seed{s_}.csv").exists()] if f_t4.exists() else []
if lg4 and len(lg4) == len(S4["evaluation_seeds"]):
    t4 = load_json(f_t4)
    KR_C = "#BE185D"                                   # KuaiRand (KuaiRec usa el color de MF-BPR)
    per4 = pd.DataFrame(t4["descriptive"]["per_seed"])
    ep4 = np.arange(1, len(lg4[0]) + 1)
    stk = {c: np.stack([d[c].values for d in lg4]) for c in ("test_gini", "test_ndcg", "spectral_ratio")}
    pat_ep = per4.patience_used.values
    vg_peak = float(per4.val_gini_peak_epoch.mean())
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.6))
    rows10 = []
    for ax, col, lab in ((axes[0, 0], "test_gini", "Gini@10 (test) ↓"),
                         (axes[0, 1], "test_ndcg", L("NDCG@10 among random videos (test) ↑",
                                                     "NDCG@10 entre videos aleatorios (prueba) ↑")),
                         (axes[1, 0], "spectral_ratio", "σ₁² / Σσₖ²")):
        Y = stk[col]
        ax.fill_between(ep4, Y.min(0), Y.max(0), color=KR_C, alpha=0.15, lw=0)
        ax.plot(ep4, Y.mean(0), color=KR_C, lw=1.6)
        ax.axvline(vg_peak, color="#9CA3AF", ls="--", lw=1)
        ax.text(vg_peak, 0.03, L(" validation Gini peak", " pico del Gini de validación"), rotation=90,
                transform=ax.get_xaxis_transform(), fontsize=7, color="#6B7280", va="bottom", ha="right")
        pv = np.mean([d[col].iloc[e - 1] for d, e in zip(lg4, pat_ep)])
        ax.scatter(pat_ep.mean(), pv, marker=RULE_M["patience"], s=52, color=RULE_C["patience"], edgecolor="white",
                   lw=0.8, zorder=5, label=RULE_L["patience"] if ax is axes[0, 0] else None)
        ax.scatter(len(ep4), Y[:, -1].mean(), marker=RULE_M["full"], s=52, color=RULE_C["full"], edgecolor="white",
                   lw=0.8, zorder=5, label=RULE_L["full"] if ax is axes[0, 0] else None)
        ax.set_xscale("log")
        ax.set_ylabel(lab)
        ax.set_xlabel(L("Epoch (log scale)", "Época (escala log)"))
        rows10 += [{"metric": col, "epoch": e, "mean": m_, "min": lo, "max": hi}
                   for e, m_, lo, hi in zip(ep4, Y.mean(0), Y.min(0), Y.max(0))]
    h10, h11 = t4["H10"], t4["H11"]
    axes[0, 0].set_title(L(f"H10: median ρ(epoch, Gini) = {h10['rho_median']:+.3f}\n"
                           f"H11: Gini Patience − Full = {h11['mean_diff_patience_minus_full']:+.3f}",
                           f"H10: ρ(época, Gini) mediana = {h10['rho_median']:+.3f}\n"
                           f"H11: Gini Patience − Full = {h11['mean_diff_patience_minus_full']:+.3f}"),
                         loc="left", fontsize=8.5)
    axes[0, 1].set_title(L("Accuracy on random exposures does not fall", "La precisión con exposiciones aleatorias no cae"),
                         loc="left", fontsize=8.5)
    axes[1, 0].set_title(L("Same spectral mechanism as in KuaiRec", "El mismo mecanismo espectral que en KuaiRec"),
                         loc="left", fontsize=8.5)
    # ── forma del NDCG de prueba: KuaiRec (small matrix) frente a KuaiRand (aleatorio) ──
    ax = axes[1, 1]
    shape = []
    for name, curves, color in ((L("KuaiRec (small matrix)", "KuaiRec (small matrix)"),
                                 stack("mf", "test_ndcg") if "mf" in logs and logs["mf"] else None, MODEL_C["mf"]),
                                (L("KuaiRand (random exposures)", "KuaiRand (exposiciones aleatorias)"), stk["test_ndcg"], KR_C)):
        if curves is None:
            continue
        rel = curves.mean(0) / curves.mean(0).max()
        ax.plot(np.arange(1, len(rel) + 1), rel, color=color, lw=1.8, label=name)
        shape += [{"dataset": name, "epoch": e, "ndcg_over_own_max": v} for e, v in enumerate(rel, start=1)]
    ax.set_xscale("log")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel(L("Epoch (log scale)", "Época (escala log)"))
    ax.set_ylabel(L("Test NDCG@10 / its own maximum", "NDCG@10 de prueba / su máximo"))
    ax.set_title(L("KuaiRec's accuracy drop is a property of its test set", "La caída de precisión de KuaiRec es propia de su prueba"),
                 loc="left", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="lower right")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02),
               fontsize=8)
    s0, s1 = S4["evaluation_seeds"][0], S4["evaluation_seeds"][-1]
    fig.suptitle(L(f"Study 4 · replication on KuaiRand-Pure (MF-BPR, seeds {s0}–{s1}, positive = long_view)",
                   f"Estudio 4 · réplica en KuaiRand-Pure (MF-BPR, semillas {s0}–{s1}, positivo = long_view)"),
                 y=1.06, fontsize=11, fontweight="bold")
    fig.tight_layout()
    caption(fig, L("Line = mean of the evaluation seeds · band = min–max · markers = Patience (mean epoch used) and Full. "
                   "Bottom right: mean test NDCG@10 divided by its own maximum (KuaiRec: MF, seeds 10–19).",
                   "Línea = media de las semillas de evaluación · banda = mín–máx · marcadores = Patience (época usada media) "
                   "y Full. Abajo a la derecha: NDCG@10 de prueba medio dividido por su propio máximo (KuaiRec: MF, semillas 10–19)."))
    save(fig, "R10_kuairand", {"": pd.DataFrame(rows10), "_ndcg_shape": pd.DataFrame(shape)})

print(f"\nListo. Figuras (PNG 300 dpi + PDF) y datos de cada figura (CSV) en {OUT}")
