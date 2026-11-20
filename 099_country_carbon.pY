"""
09_country_carbon.py · ANÁLISIS EXPLORATORIO (no preregistrado)
¿Dónde para cada regla si el MISMO entrenamiento se hubiera hecho en otro país?

Idea: la energía por época (kWh) es la medida por CodeCarbon en la Mac. Lo único
que cambia entre países es cuántos kg de CO2 cuesta cada kWh (intensidad de carbono
de la red). Por eso:  emisiones_país(e) = cum_energy_kwh(e) × CI_país.
GES usa emisiones en su fórmula → su parada depende del país.
FAER, GES-norm y Patience no usan emisiones → paran igual en todos los países.
No se reentrena nada y no se cambia ningún archivo existente.

ENTRA : results/logs/{mf,lightgcn}_seed{10..19}.csv   (fase 4, sin tocar)
        results/04_calibration.json                   (τ de FAER y GES-norm, sin tocar)
        results/04_stops.csv                          (solo para VERIFICAR la réplica)
SALE  : results/country/09_country_stops.csv
        results/country/fig_c1_stop_vs_ci.(pdf|png)       líneas: época de parada vs intensidad de carbono
        results/country/fig_c2_heatmap_ges.(pdf|png)      mapa de calor semilla × país (GES) + columna FAER
        results/country/fig_c3_dgini_vs_ci.(pdf|png)      líneas: ΔGini(regla − Patience) vs intensidad
        results/country/fig_c4_hist_stops.(pdf|png)      histogramas de épocas de parada (GES por país vs FAER)
        results/country/fig_c5_scatter_epoch_gini.(pdf|png) dispersión época vs Gini (todas las semillas)
        results/country/fig_c6_co2_per_run.(pdf|png)      kg CO2 de un entrenamiento completo por país

Intensidades de carbono de la electricidad (gCO2/kWh), año 2025:
Our World in Data, energy-data (owid-energy-data.csv, columna carbon_intensity_elec),
que a su vez usa Ember. https://github.com/owid/energy-data

Uso:  python 09_country_carbon.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

LOGS = Path("results/logs")
RES = Path("results")
OUT = RES / "country"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = {"mf": "MF-BPR", "lightgcn": "LightGCN"}
SEEDS = list(range(10, 20))
GES_N, GES_K = 40, 5      # configuración principal del preregistro (config.yaml)
TOL, LAM, PAT = 5, 1.0, 10

# gCO2/kWh, OWID energy-data 2025 (fuente: Ember). Ordenado de menor a mayor.
CI_G = {
    "Norway": ("NOR", 28.11), "Sweden": ("SWE", 35.26), "France": ("FRA", 41.44),
    "Brazil": ("BRA", 109.95), "Spain": ("ESP", 153.60), "Canada": ("CAN", 190.72),
    "United Kingdom": ("GBR", 217.41), "Peru": ("PER", 238.25), "Chile": ("CHL", 289.49),
    "Germany": ("DEU", 329.65), "United States": ("USA", 384.40), "Japan": ("JPN", 477.26),
    "China": ("CHN", 525.34), "Poland": ("POL", 588.60), "India": ("IND", 670.13),
    "South Africa": ("ZAF", 699.29),
}

# ── reglas: copiadas de 04_stopping_rules.py sin cambios ──────────────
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


# ── cálculo ────────────────────────────────────────────────────────────
calib = json.loads((RES / "04_calibration.json").read_text())
ref = pd.read_csv(RES / "04_stops.csv")
ref = ref[(ref.split == "eval") & ref.rule.isin(["ges", "faer", "patience", "ges_norm"])]

rows, measured_ci, logs = [], {}, {}
for m in MODELS:
    c = calib[m]
    for s in SEEDS:
        df = pd.read_csv(LOGS / f"{m}_seed{s}.csv")
        logs[(m, s)] = df
        ci_meas = float(np.median(df.cum_emissions_kg.values[1:] / df.cum_energy_kwh.values[1:]))
        measured_ci[(m, s)] = ci_meas
        v, E = df.val_ndcg.values, len(df)
        gini = df.test_gini.values
        pat_st, pat_used = rule_patience(v, PAT)
        fa = rule_normalized(df, c["norm_constants"], c["tau_faer"], TOL, LAM)
        gn = rule_normalized(df, c["norm_constants"], c["tau_ges_norm"], TOL, 0.0)
        ges_meas = rule_ges_cost(v, df.cum_emissions_kg.values, GES_N, GES_K)

        # verificación: con la intensidad medida debe salir lo mismo que 04_stops.csv
        for rule, mine in (("ges", ges_meas), ("faer", fa), ("ges_norm", gn), ("patience", pat_st)):
            r = ref[(ref.model == m) & (ref.seed == s) & (ref.rule == rule)].stop_epoch
            assert len(r) == 1 and int(r.iloc[0]) == int(mine), f"no replica {m} s{s} {rule}: {mine} vs {r.tolist()}"

        base = dict(model=m, seed=s, epochs=E, patience_stop=pat_st,
                    patience_gini=gini[pat_used - 1], faer_stop=fa, faer_gini=gini[fa - 1],
                    ges_norm_stop=gn, ges_norm_gini=gini[gn - 1],
                    energy_full_kwh=float(df.cum_energy_kwh.iloc[-1]))
        places = [("Measured (CodeCarbon)", "MEAS", ci_meas * 1000)] + [(k, iso, g) for k, (iso, g) in CI_G.items()]
        for country, iso, g in places:
            st = rule_ges_cost(v, df.cum_energy_kwh.values * g / 1000.0, GES_N, GES_K)
            rows.append({**base, "country": country, "iso": iso, "ci_g_per_kwh": g,
                         "ges_stop": st, "ges_gini": gini[st - 1],
                         "co2_full_kg": base["energy_full_kwh"] * g / 1000.0,
                         "co2_ges_kg": float(df.cum_energy_kwh.iloc[st - 1]) * g / 1000.0,
                         "co2_faer_kg": float(df.cum_energy_kwh.iloc[fa - 1]) * g / 1000.0})

R = pd.DataFrame(rows)
R.to_csv(OUT / "09_country_stops.csv", index=False)
print("OK: con la intensidad medida, GES, FAER, GES-norm y Patience replican 04_stops.csv en las 20 corridas.")
for m in MODELS:
    print(f"  intensidad usada por CodeCarbon ({m}): {np.median([measured_ci[(m, s)] for s in SEEDS])*1000:.1f} gCO2/kWh")

# ── estilo ─────────────────────────────────────────────────────────────
BLUE, ORANGE, INK, GREY, GREEN = "#2A78D6", "#E3612A", "#1A1D21", "#8A8F98", "#1B9E77"
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
    "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
SINGLE, DOUBLE = 3.5, 7.16
Rc = R[R.iso != "MEAS"]
order = sorted(CI_G, key=lambda k: CI_G[k][1])
isos = [CI_G[k][0] for k in order]


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("  figura", OUT / name)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color="#E3E6EA", lw=.5)
    ax.set_axisbelow(True)


def log_ci_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(22, 900)
    ax.set_xticks([30, 50, 100, 200, 300, 500, 700])
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())


def country_rug(ax):
    for k in order:
        iso, g = CI_G[k]
        ax.axvline(g, color="#EEF0F2", lw=.6, zorder=0)
    sec = ax.secondary_xaxis("top")
    sec.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    sec.set_xticks([CI_G[k][1] for k in order])
    sec.set_xticklabels(isos, rotation=90, fontsize=5.5, color=GREY)
    sec.tick_params(length=0, pad=1)
    sec.spines["top"].set_visible(False)


# C1 · líneas: época de parada vs intensidad de carbono
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), sharey=False)
for ax, m in zip(axes, MODELS):
    d = Rc[Rc.model == m]
    g = d.groupby("ci_g_per_kwh")
    x = np.array(sorted(d.ci_g_per_kwh.unique()))
    med, q1, q3 = g.ges_stop.median().loc[x], g.ges_stop.quantile(.25).loc[x], g.ges_stop.quantile(.75).loc[x]
    ax.fill_between(x, q1, q3, color=BLUE, alpha=.18, lw=0, label="GES, IQR (10 seeds)")
    ax.plot(x, med, "-o", color=BLUE, ms=3, lw=1.6, label="GES, median")
    one = d.drop_duplicates("seed")
    ax.axhline(one.faer_stop.median(), color=INK, lw=1.6, label="FAER, median")
    ax.axhline(one.ges_norm_stop.median(), color=GREEN, lw=1.2, ls=(0, (4, 2)), label="GES-norm, median")
    ax.axhline(one.patience_stop.median(), color=GREY, lw=1.2, ls=(0, (1, 1.5)), label="Patience, median")
    mci = R[(R.model == m) & (R.iso == "MEAS")].ci_g_per_kwh.median()
    ax.axvline(mci, color=ORANGE, lw=.9, ls="--")
    ax.annotate("our run\n(CodeCarbon)", (mci, 1), xycoords=("data", "axes fraction"),
                xytext=(3, -14), textcoords="offset points", fontsize=6, color=ORANGE, va="top")
    log_ci_axis(ax)
    ax.set_xlabel("Grid carbon intensity (gCO$_2$/kWh, log scale)")
    ax.set_ylabel("Stopping epoch")
    ax.set_title(MODELS[m], loc="left", fontweight="bold", pad=22)
    country_rug(ax); grid(ax)
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=5)
save(fig, "fig_c1_stop_vs_ci")

# C2 · mapa de calor semilla × país (GES) + columna FAER
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.1), gridspec_kw={"wspace": .38})
for ax, m in zip(axes, MODELS):
    d = Rc[Rc.model == m]
    M = d.pivot(index="seed", columns="country", values="ges_stop")[order]
    fa = d.drop_duplicates("seed").set_index("seed").faer_stop.loc[M.index]
    full = np.column_stack([M.values, fa.values])
    vmax = 200 if m == "mf" else max(60, int(full.max()))
    im = ax.imshow(full, aspect="auto", cmap="Blues", vmin=0, vmax=vmax)
    for i in range(full.shape[0]):
        for j in range(full.shape[1]):
            val = full[i, j]
            ax.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=4.5,
                    color="white" if val > .6 * vmax else INK)
    ax.axvline(len(order) - .5, color="white", lw=2.5)
    ax.set_xticks(range(len(order) + 1)); ax.set_xticklabels(isos + ["FAER"], rotation=90, fontsize=6)
    ax.set_yticks(range(len(M.index))); ax.set_yticklabels([f"seed {s}" for s in M.index], fontsize=6)
    ax.set_title(f"{MODELS[m]} · GES stopping epoch by country", loc="left", fontweight="bold", fontsize=8)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=.035, pad=.02); cb.ax.tick_params(labelsize=6); cb.outline.set_visible(False)
    cb.set_label("epoch", fontsize=6)
fig.text(0.5, -0.04, "Countries ordered by grid carbon intensity (low → high). Last column: FAER, identical for every country.",
         ha="center", fontsize=6.5, color=GREY)
save(fig, "fig_c2_heatmap_ges")

# C3 · ΔGini respecto de Patience vs intensidad de carbono
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5))
for ax, m in zip(axes, MODELS):
    d = Rc[Rc.model == m].copy()
    d["dg_ges"] = d.ges_gini - d.patience_gini
    x = np.array(sorted(d.ci_g_per_kwh.unique()))
    g = d.groupby("ci_g_per_kwh").dg_ges
    ax.fill_between(x, g.quantile(.25).loc[x], g.quantile(.75).loc[x], color=BLUE, alpha=.18, lw=0)
    ax.plot(x, g.mean().loc[x], "-o", color=BLUE, ms=3, lw=1.6, label="GES (mean, IQR band)")
    one = d.drop_duplicates("seed")
    ax.axhline((one.faer_gini - one.patience_gini).mean(), color=INK, lw=1.6, label="FAER (mean)")
    ax.axhline(0, color=GREY, lw=.8)
    ax.annotate("fairer than Patience ↓", (1, 0), xycoords=("axes fraction", "data"), xytext=(-2, -9),
                textcoords="offset points", ha="right", fontsize=6, color=GREY)
    log_ci_axis(ax); country_rug(ax); grid(ax)
    ax.set_xlabel("Grid carbon intensity (gCO$_2$/kWh, log scale)")
    ax.set_ylabel("ΔGini@10 vs. Patience")
    ax.set_title(MODELS[m], loc="left", fontweight="bold", pad=22)
axes[0].legend(frameon=False, loc="upper left", bbox_to_anchor=(0, -0.22), ncol=2)
save(fig, "fig_c3_dgini_vs_ci")

# C4 · histogramas: todas las paradas de GES (16 países × 10 semillas) vs FAER (10 semillas)
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.2))
for ax, m in zip(axes, MODELS):
    d = Rc[Rc.model == m]
    bins = np.arange(0, 205, 5) if m == "mf" else np.arange(0, max(100, d.ges_stop.max()) + 5, 3)
    ax.hist(d.ges_stop, bins=bins, color=BLUE, alpha=.75, edgecolor="white", lw=.4,
            label=f"GES, {d.country.nunique()} countries × 10 seeds")
    ax.hist(np.repeat(d.drop_duplicates("seed").faer_stop.values, d.country.nunique()), bins=bins,
            histtype="step", color=INK, lw=1.4, label="FAER, same 160 runs")
    ax.set_xlabel("Stopping epoch"); ax.set_ylabel("Runs")
    ax.set_title(MODELS[m], loc="left", fontweight="bold"); grid(ax)
    ax.legend(frameon=False, loc="upper right")
save(fig, "fig_c4_hist_stops")

# C5 · dispersión época vs Gini (la equidad depende de la época)
fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.4))
for ax, m in zip(axes, MODELS):
    ep, gi = [], []
    for s in SEEDS:
        df = logs[(m, s)]
        ax.plot(df.epoch, df.test_gini, color=BLUE, alpha=.18, lw=.7)
        ep += list(df.epoch); gi += list(df.test_gini)
    rho = spearmanr(ep, gi).correlation
    one = Rc[Rc.model == m].drop_duplicates("seed")
    ax.scatter(one.faer_stop, one.faer_gini, s=14, color=INK, zorder=3, label="FAER stop")
    ax.scatter(one.patience_stop, one.patience_gini, s=14, marker="^", color=GREY, zorder=3, label="Patience stop")
    full = [logs[(m, s)].test_gini.iloc[-1] for s in SEEDS]
    ax.scatter([logs[(m, s)].epoch.iloc[-1] for s in SEEDS], full, s=14, marker="s", color=ORANGE, zorder=3, label="Full (200)")
    ax.text(.98, .95, f"Spearman ρ(epoch, Gini) = {rho:.3f}".replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Test Gini@10 (lower = fairer)")
    ax.set_title(MODELS[m] + " · 10 seeds, every epoch", loc="left", fontweight="bold"); grid(ax)
axes[0].legend(frameon=False, loc="lower left")
save(fig, "fig_c5_scatter_epoch_gini")

# C6 · kg CO2 de un entrenamiento completo (200 épocas) y hasta la parada de FAER, por país
fig, ax = plt.subplots(figsize=(DOUBLE, 2.4))
w = .38
xs = np.arange(len(order))
for k, (m, col) in enumerate(zip(MODELS, [BLUE, ORANGE])):
    d = Rc[Rc.model == m].groupby("country")[["co2_full_kg", "co2_faer_kg"]].mean().loc[order] * 1000
    ax.bar(xs + (k - .5) * w, d.co2_full_kg, w, color=col, alpha=.35, label=f"{MODELS[m]}, full training")
    ax.bar(xs + (k - .5) * w, d.co2_faer_kg, w, color=col, label=f"{MODELS[m]}, until FAER stops")
ax.set_xticks(xs); ax.set_xticklabels([f"{i}\n{CI_G[k][1]:.0f}" for k, i in zip(order, isos)], fontsize=6)
ax.set_ylabel("gCO$_2$ per training run (mean of 10 seeds)")
ax.set_xlabel("Country and grid carbon intensity (gCO$_2$/kWh, OWID/Ember 2025)")
ax.set_yscale("log"); grid(ax)
ax.legend(frameon=False, ncol=2, loc="upper left")
save(fig, "fig_c6_co2_per_run")

# ── resumen numérico para el texto del paper ───────────────────────────
summ = (Rc.groupby(["model", "iso", "ci_g_per_kwh"])
          .agg(ges_mean=("ges_stop", "mean"), ges_min=("ges_stop", "min"), ges_max=("ges_stop", "max"),
               faer_mean=("faer_stop", "mean"), dgini_ges=("ges_gini", "mean"), pat_gini=("patience_gini", "mean"))
          .reset_index().sort_values(["model", "ci_g_per_kwh"]))
summ["dgini_ges"] = summ.dgini_ges - summ.pat_gini
summ.drop(columns="pat_gini").round(3).to_csv(OUT / "09_country_summary.csv", index=False)
print(summ.drop(columns="pat_gini").round(3).to_string(index=False))