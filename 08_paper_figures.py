"""
08_paper_figures.py · figuras del artículo (inglés, estilo JOIV) con DATOS REALES.

Se puede correr mientras el entrenamiento sigue: solo LEE archivos ya terminados.

SALE (results/paper/):
  fig3_protocol.png     Fases 1–2: por qué popularidad = positivos y sesgo por duración
  fig4_lifecycle.png     Fase 3: curva de vida, asignación de fase y las dos puertas
  fig5_preliminary.png   Resultados preliminares: curvas por época de las SEMILLAS DE
                         CALIBRACIÓN (0–2). Nunca usa las semillas de evaluación (10–19).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, load_json, ndcg_recall_at_k


def fp(p):
    return 'p < 1e-300' if p == 0 else f'p = {p:.1e}'

cfg = load_config()
P, L, T, K = cfg["paths"], cfg["lifecycle"], cfg["training"], cfg["training"]["k"]
OUT = P["results_dir"] / "paper"
OUT.mkdir(parents=True, exist_ok=True)
d = np.load(P["processed_dir"] / "dataset.npz")
gates = load_json(P["results_dir"] / "02_phase_gates.json")
report = load_json(P["results_dir"] / "01_data_report.json")
phases = pd.read_csv(P["processed_dir"] / "phases.csv")

FULL, HALF = 7.16, 3.5                       # ancho de página y de columna (pulgadas)
PH = ["growth", "mature", "decline"]
NAME = {"growth": "Growth", "mature": "Maturity", "decline": "Decline"}

# Paleta de colores académica estilo JOIV (Tonos Slate, Muted Teal y Soft Coral)
PALETTE = {
    "growth": "#2b5c8f",    # Azul pizarra profundo
    "mature": "#4c9a82",    # Verde salvia / místico
    "decline": "#d97757",   # Terracota / coral apagado
    "neutral_dark": "#2c3e50",
    "neutral_light": "#eef2f5",
    "accent_blue": "#3498db",
    "accent_coral": "#e74c3c"
}

GRAY = {"growth": "#b0c4de", "mature": "#95a5a6", "decline": "#dcdde1"}
HATCH = {"growth": "", "mature": "//", "decline": ".."}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
    "axes.spines.right": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def panel(ax, letter):
    ax.set_title(f"({letter})", loc="left", fontweight="bold", color=PALETTE["neutral_dark"])


# ════════════════════════════════════════════════════════════
# Fig. 3 · protocolo: definición de popularidad y sesgo por duración
# ════════════════════════════════════════════════════════════
test_users, test_items = d["test_users"], d["test_items"]
col = {it: c for c, it in enumerate(test_items)}
tt = pd.Series(d["test_i"]).groupby(d["test_u"]).apply(lambda s: {col[i] for i in s})
truth = [tt.get(u, set()) for u in test_users]


def ndcg_rank(score):
    top = np.tile(np.argsort(-score[test_items])[:K], (len(test_users), 1))
    return float(np.nanmean(ndcg_recall_at_k(top, truth, K)[0]))


rng = np.random.default_rng(0)
rand = float(np.nanmean(ndcg_recall_at_k(
    np.stack([rng.choice(len(test_items), K, replace=False) for _ in test_users]), truth, K)[0]))
base = {"Random": rand, "Most shown\n(exposure)": ndcg_rank(d["exposure"]),
        "Most liked\n(positives)": ndcg_rank(d["pos_count"])}

s = pd.read_csv(P["raw_dir"] / "small_matrix.csv", usecols=["video_duration", "watch_ratio"])
s["pos"] = s.watch_ratio > cfg["data"]["positive_watch_ratio"]
s["q"], edges = pd.qcut(s.video_duration / 1000, 5, retbins=True)
rate = s.groupby("q", observed=True).pos.mean() * 100
qlab = [f"{edges[i]:.0f}–{edges[i + 1]:.0f}" for i in range(5)]

fig, ax = plt.subplots(1, 2, figsize=(FULL, 2.3))
bar_colors = ["#bdc3c7", "#95a5a6", PALETTE["growth"]]
b = ax[0].bar(list(base), list(base.values()), color=bar_colors, edgecolor=PALETTE["neutral_dark"], lw=0.6)
for bar, v in zip(b, base.values()):
    ax[0].text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=6.5)
ax[0].set_ylabel(f"NDCG@{K} (test)")
ax[0].set_ylim(0, max(base.values()) * 1.18)
panel(ax[0], "a")

b2 = ax[1].bar(qlab, rate.values, color=PALETTE["accent_blue"], edgecolor=PALETTE["neutral_dark"], lw=0.6, alpha=0.85)
for i, v in enumerate(rate.values):
    ax[1].text(i, v + 0.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)
ax[1].set_xlabel("Video duration quintile (s)")
ax[1].set_ylabel("Positive pairs (%)")
panel(ax[1], "b")
fig.tight_layout()
fig.savefig(OUT / "fig3_protocol.png")
plt.close(fig)

# ════════════════════════════════════════════════════════════
# Fig. 4 · fase del ciclo de vida
# ════════════════════════════════════════════════════════════
df = pd.read_csv(P["raw_dir"] / "item_daily_features.csv")
df["day"] = pd.to_datetime(df.date.astype(str), format="%Y%m%d")
df["upload"] = pd.to_datetime(df.upload_dt, errors="coerce")
df["progress"] = df.play_progress if "play_progress" in df.columns else \
    df.play_duration / (df.play_cnt * df.video_duration).replace(0, np.nan)
df = df.dropna(subset=["upload", "progress"])
df["age"] = (df.day - df.upload).dt.days
df = df[(df.age >= 0) & (df.upload >= pd.Timestamp(L["window_start"]))]
ref = pd.Timestamp(gates["reference_date"])
thr = L["mature_threshold"]


def roll3(y):
    return pd.Series(y).rolling(3, center=True, min_periods=1).mean().values


def full_curve(g):
    x = g.set_index("age").progress.sort_index()
    return x.reindex(range(int(x.index.min()), int(x.index.max()) + 1)).interpolate()


fig, axs = plt.subplots(2, 2, figsize=(FULL, 5.0))
ax = axs.ravel()

agg = df[df.age <= 30].groupby("age").progress
med, q1, q3 = agg.median(), agg.quantile(0.25), agg.quantile(0.75)
ax[0].fill_between(med.index, q1, q3, color=PALETTE["neutral_light"], label="Interquartile range")
ax[0].plot(med.index, med, color=PALETTE["growth"], lw=1.5, label="Median")
ax[0].set_xlabel("Days since upload")
ax[0].set_ylabel("Daily play progress")
ax[0].legend(frameon=False, loc="upper right")
panel(ax[0], "a")

n_before = df[df.day <= ref].groupby("video_id").size().rename("n_days")
lab = phases.merge(n_before, on="video_id")
lab = lab[lab.n_days >= L["min_days_for_curve"]]
style = {"growth": "-", "mature": "--", "decline": ":"}
phase_colors = {"growth": PALETTE["growth"], "mature": PALETTE["mature"], "decline": PALETTE["decline"]}

for ph in PH:
    cand = lab[lab.phase == ph]
    if cand.empty:
        continue
    vid = cand.sample(1, random_state=7).video_id.iloc[0]
    g = df[df.video_id == vid]
    c = full_curve(g[g.day <= ref])
    y = roll3(c.values)
    pk = int(np.argmax(y))
    ax[1].plot(c.index, y, color=phase_colors[ph], ls=style[ph], lw=1.3, label=NAME[ph])
    ax[1].scatter(c.index[pk], y[pk], marker="^", color=phase_colors[ph], s=16, zorder=3)
    ax[1].hlines(thr * y[pk], c.index[pk], c.index[-1], colors=phase_colors[ph], lw=0.8, alpha=0.7)
    ax[1].scatter(c.index[-1], y[-1], facecolor="white", edgecolor=phase_colors[ph], lw=1.2, s=18, zorder=4)

ax[1].set_xlabel("Days since upload (up to the reference date)")
ax[1].set_ylabel("Play progress (3-day mean)")
from matplotlib.lines import Line2D
extra = [Line2D([], [], marker="^", color="gray", ls="", ms=4, label="Peak"),
         Line2D([], [], marker="o", mfc="white", color="gray", ls="", ms=4, label="Reference date"),
         Line2D([], [], color="gray", lw=0.8, label=f"{thr:.0%} of peak")]
h, l = ax[1].get_legend_handles_labels()
ax[1].legend(h + extra, l + [e.get_label() for e in extra], frameon=False, ncol=3,
             loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6.5)
panel(ax[1], "b")

sub = phases[phases.phase.isin(PH)]
data = [sub[sub.phase == p].log_exposure for p in PH]
bp = ax[2].boxplot(data, showfliers=False, patch_artist=True, widths=0.55,
                   medianprops=dict(color="black", lw=1))
for patch, p in zip(bp["boxes"], PH):
    patch.set(facecolor=phase_colors[p], edgecolor=PALETTE["neutral_dark"], lw=0.6, alpha=0.85)
ax[2].set_xticks([1, 2, 3], [f"{NAME[p]}\n(n={len(x):,})" for p, x in zip(PH, data)])
ax[2].set_ylabel("log(1 + training positives)")
ax[2].set_title(f"Spearman ρ = {gates['gate1_spearman']['rho']:.3f}", loc="right", fontsize=7, fontweight="semibold")
panel(ax[2], "c")

seg = []
for _, g in df.groupby("video_id"):
    if len(g) < L["min_days_for_curve"]:
        continue
    y = full_curve(g).values
    tr = roll3(y)
    pk = int(np.argmax(tr))
    below = np.where(tr[pk:] < thr * tr[pk])[0]
    end = pk + int(below[0]) if len(below) else len(tr)
    if pk + 1 < end < len(y):
        seg.append((y[: pk + 1].mean(), y[pk + 1: end].mean(), y[end:].mean()))
seg = np.array(seg)
bp = ax[3].boxplot([seg[:, 0], seg[:, 1], seg[:, 2]], showfliers=False, patch_artist=True, widths=0.55,
                   medianprops=dict(color="black", lw=1))
for patch, p in zip(bp["boxes"], PH):
    patch.set(facecolor=phase_colors[p], edgecolor=PALETTE["neutral_dark"], lw=0.6, alpha=0.85)
ax[3].set_xticks([1, 2, 3], [NAME[p] for p in PH])
ax[3].set_ylabel("Mean play progress in the segment")
dunn = gates["gate2_phases_differ"]["all"]["dunn"]
ax[3].set_title(f"Kruskal–Wallis {fp(gates['gate2_phases_differ']['all']['kruskal_p'])}\n"
                f"Dunn–Holm: G–D {fp(dunn['growth_vs_decline']['p_holm'])}, "
                f"M–D {fp(dunn['mature_vs_decline']['p_holm'])}", loc="right", fontsize=5.5)
panel(ax[3], "d")
fig.tight_layout()
fig.savefig(OUT / "fig4_lifecycle.png")
plt.close(fig)

# ════════════════════════════════════════════════════════════
# Fig. 5 · resultados preliminares (solo semillas de calibración)
# ════════════════════════════════════════════════════════════
curves = {}
for m in T["models"]:
    logs = [pd.read_csv(f) for s in T["calibration_seeds"]
            if (f := P["logs_dir"] / f"{m}_seed{s}.csv").exists()]
    if logs:
        curves[m] = logs
if not curves:
    print("Aún no hay corridas de calibración terminadas: se omite la Fig. 5.")
else:
    LBL = {"mf": "MF-BPR", "lightgcn": "LightGCN"}
    LS = {"mf": "-", "lightgcn": "--"}
    MODEL_COLORS = {"mf": PALETTE["growth"], "lightgcn": PALETTE["decline"]}
    pop = report["sanity"]["ndcg_popularity"]
    fig, axs = plt.subplots(2, 2, figsize=(FULL, 4.4), sharex=True)
    ax = axs.ravel()
    spec = [("val_ndcg", f"NDCG@{K} (validation)"), ("test_ndcg", f"NDCG@{K} (test)"),
            ("test_coverage", f"Catalog coverage@{K} (test)"), ("spectral_ratio", r"$\sigma_1^2 / \sum_k \sigma_k^2$")]
    for a, (colname, ylab), letter in zip(ax, spec, "abcd"):
        for m, logs in curves.items():
            M = np.stack([lg[colname].values for lg in logs])
            ep = logs[0].epoch.values
            col = MODEL_COLORS.get(m, PALETTE["neutral_dark"])
            a.plot(ep, M.mean(0), color=col, ls=LS[m], lw=1.3, label=f"{LBL[m]} (n={len(logs)} seeds)")
            if len(logs) > 1:
                a.fill_between(ep, M.min(0), M.max(0), color=col, alpha=0.15, lw=0)
        if colname == "test_ndcg":
            a.axhline(pop, color="#7f8c8d", lw=0.9, ls="-.", label=f"Most-liked baseline ({pop:.3f})")
        a.set_ylabel(ylab)
        panel(a, letter)
    for a in ax[2:]:
        a.set_xlabel("Epoch")
    h0, l0 = ax[0].get_legend_handles_labels()
    h1, l1 = ax[1].get_legend_handles_labels()
    extra = [(h, l) for h, l in zip(h1, l1) if l not in l0]
    fig.legend(h0 + [e[0] for e in extra], l0 + [e[1] for e in extra], frameon=False,
               ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout()
    fig.savefig(OUT / "fig5_preliminary.png")
    plt.close(fig)

    # números para el texto (tabla corta de la sección de resultados preliminares)
    rows = []
    for m, logs in curves.items():
        for ep in (10, 50, 100, 200):
            if ep <= len(logs[0]):
                r = pd.concat([lg[lg.epoch == ep] for lg in logs])
                rows.append({"model": LBL[m], "epoch": ep, "seeds": len(logs),
                             **r[["val_ndcg", "test_ndcg", "test_gini", "test_coverage",
                                  "spectral_ratio"]].mean().round(4).to_dict()})
    pd.DataFrame(rows).to_csv(OUT / "table_preliminary.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))

print("Figuras en", OUT)