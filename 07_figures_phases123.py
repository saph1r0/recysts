"""
07_figures_phases123.py · figuras que justifican las decisiones de las fases 1–3.

ENTRA : dataset.npz, phases.csv, 02_phase_gates.json, small_matrix.csv, item_daily_features.csv
SALE  : results/figA_datos_popularidad.png   por qué popularidad = positivos (fases 1–2)
        results/figB_ciclo_de_vida.png       cómo se ve el ciclo de vida y cómo se asigna la fase
        results/figC_validacion_fase.png     las puertas: la fase no es popularidad y las fases difieren
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import load_config, load_json, ndcg_recall_at_k

cfg = load_config()
P, L, K = cfg["paths"], cfg["lifecycle"], cfg["training"]["k"]
d = np.load(P["processed_dir"] / "dataset.npz")
gates = load_json(P["results_dir"] / "02_phase_gates.json")
phases = pd.read_csv(P["processed_dir"] / "phases.csv")
COL = {"growth": "#1D9E75", "mature": "#EF9F27", "decline": "#D85A30", "unknown": "#B4B2A9"}
NAME = {"growth": "Crecimiento", "mature": "Madurez", "decline": "Declive", "unknown": "Sin fase"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# ════════════════════════════════════════════════════════════
# Figura A · fases 1–2: qué es "popular" y el efecto de la duración
# ════════════════════════════════════════════════════════════
test_users, test_items = d["test_users"], d["test_items"]
col = {it: c for c, it in enumerate(test_items)}
t = pd.Series(d["test_i"]).groupby(d["test_u"]).apply(lambda s: {col[i] for i in s})
truth = [t.get(u, set()) for u in test_users]


def ndcg_rank(score):
    top = np.tile(np.argsort(-score[test_items])[:K], (len(test_users), 1))
    return np.nanmean(ndcg_recall_at_k(top, truth, K)[0])


rng = np.random.default_rng(0)
rand = np.nanmean(ndcg_recall_at_k(
    np.stack([rng.choice(len(test_items), K, replace=False) for _ in test_users]), truth, K)[0])
base = {"Aleatorio": rand,
        "Popularidad\npor exposición": ndcg_rank(d["exposure"]),
        "Popularidad\npor positivos": ndcg_rank(d["pos_count"])}

s = pd.read_csv(P["raw_dir"] / "small_matrix.csv", usecols=["video_duration", "watch_ratio"])
s["pos"] = s.watch_ratio > cfg["data"]["positive_watch_ratio"]
s["q"], edges = pd.qcut(s.video_duration / 1000, 5, retbins=True)
rate = s.groupby("q", observed=True).pos.mean()
labels = [f"{edges[i]:.0f}–{edges[i+1]:.0f}s" for i in range(5)]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bars = ax[0].bar(list(base), list(base.values()), color=["#B4B2A9", "#B4B2A9", "#534AB7"])
for b, v in zip(bars, base.values()):
    ax[0].text(b.get_x() + b.get_width() / 2, v, f"{v:.3f}", ha="center", va="bottom")
ax[0].set_ylabel(f"NDCG@{K} en la small matrix")
ax[0].set_title("(a) Baselines: aleatorio vs dos definiciones\nde popularidad")
ax[1].bar(labels, rate.values * 100, color="#D85A30")
for i, v in enumerate(rate.values * 100):
    ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom")
ax[1].set_xlabel("Duración del video (quintiles)")
ax[1].set_ylabel("% de pares positivos (watch ratio > 2)")
ax[1].set_title("(b) Tasa de positivos según duración del video")
fig.tight_layout()
fig.savefig(P["results_dir"] / "figA_datos_popularidad.png", dpi=200)
plt.close(fig)

# ════════════════════════════════════════════════════════════
# Figura B · fase 3: la curva de vida y cómo se asigna la fase
# ════════════════════════════════════════════════════════════
df = pd.read_csv(P["raw_dir"] / "item_daily_features.csv")
df["day"] = pd.to_datetime(df.date.astype(str), format="%Y%m%d")
df["upload"] = pd.to_datetime(df.upload_dt, errors="coerce")
if "play_progress" in df.columns:
    df["progress"] = df.play_progress
else:
    df["progress"] = df.play_duration / (df.play_cnt * df.video_duration).replace(0, np.nan)
df = df.dropna(subset=["upload", "progress"])
df["age"] = (df.day - df.upload).dt.days
df = df[(df.age >= 0) & (df.upload >= pd.Timestamp(L["window_start"]))]
ref = pd.Timestamp(gates["reference_date"])

agg = df[df.age <= 30].groupby("age").progress
med, q1, q3 = agg.median(), agg.quantile(0.25), agg.quantile(0.75)


def roll3(y):
    return pd.Series(y).rolling(3, center=True, min_periods=1).mean().values


fig, ax = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1, 1.35]})
ax[0].fill_between(med.index, q1, q3, color="#B4B2A9", alpha=0.35, label="Rango intercuartil")
ax[0].plot(med.index, med, color="black", lw=1.5, label="Mediana")
ax[0].axvline(7, ls=":", color="gray")
ax[0].text(7.4, ax[0].get_ylim()[1] * 0.97, f"{gates['gate3_share_peak_within_7_days']:.0%} con pico\nen ≤ 7 días",
           va="top", fontsize=9)
ax[0].set_xlabel("Días desde la subida")
ax[0].set_ylabel("Play progress")
ax[0].set_title("(a) Curva de vida de los videos de KuaiRec")
ax[0].legend(frameon=False, fontsize=8, loc="lower left")

n_before = df[df.day <= ref].groupby("video_id").size().rename("n_days")
lab = phases.merge(n_before, on="video_id")
lab = lab[lab.n_days >= L["min_days_for_curve"]]
thr = L["mature_threshold"]
for k, ph in enumerate(["growth", "mature", "decline"]):
    cand = lab[lab.phase == ph]
    if cand.empty:
        continue
    vid = cand.sample(1, random_state=3).video_id.iloc[0]
    g = df[df.video_id == vid].sort_values("age")
    before, after = g[g.day <= ref], g[g.day > ref]
    y = roll3(before.progress.values)
    ax[1].plot(before.age, y, color=COL[ph], lw=2, label=f"{NAME[ph]} (video {vid})")
    ax[1].plot(after.age, roll3(after.progress.values), color=COL[ph], lw=1, alpha=0.35)
    pk = int(np.argmax(y))
    ax[1].scatter(before.age.iloc[pk], y[pk], color=COL[ph], zorder=3, marker="^", s=40)
    ax[1].hlines(thr * y[pk], before.age.iloc[pk], before.age.iloc[-1], colors=COL[ph], linestyles="--", lw=0.8)
    ax[1].scatter(before.age.iloc[-1], y[-1], color=COL[ph], edgecolor="black", zorder=4, s=35)
ax[1].set_xlabel("Días desde la subida")
ax[1].set_ylabel("Play progress (media móvil 3 días)")
ax[1].set_title(f"(b) Asignación de fase en la fecha de referencia ({ref.date()})\n"
                f"▲ pico · -- {thr:.0%} del pico · ● hoy · tenue = futuro (no se usa)")
ax[1].legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(P["results_dir"] / "figB_ciclo_de_vida.png", dpi=200)
plt.close(fig)

# ════════════════════════════════════════════════════════════
# Figura C · fase 3: las puertas de validación
# ════════════════════════════════════════════════════════════
order = ["growth", "mature", "decline"]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
dist = phases.phase.value_counts().reindex(order + ["unknown"]).fillna(0)
ax[0].bar([NAME[p] for p in dist.index], dist.values, color=[COL[p] for p in dist.index])
for i, v in enumerate(dist.values):
    ax[0].text(i, v, f"{int(v):,}", ha="center", va="bottom")
ax[0].set_ylabel("Videos")
ax[0].set_title("(a) Distribución de fases")

sub = phases[phases.phase.isin(order)]
ax[1].boxplot([sub[sub.phase == p].log_exposure for p in order], showfliers=False, patch_artist=True,
              boxprops=dict(facecolor="white"), medianprops=dict(color="black"))
ax[1].set_xticks([1, 2, 3], [NAME[p] for p in order])
rho = gates["gate1_spearman"]["rho"]
ax[1].set_ylabel("log(1 + positivos en train)")
ax[1].set_title(f"(b) Popularidad por fase\nSpearman ρ = {rho:.3f} (umbral |ρ| < {L['gate_max_abs_spearman']})")

# play progress por segmento de la curva completa (réplica de la Tabla 1 de LHRL)
seg = []
for vid, g in df.groupby("video_id"):
    if len(g) < L["min_days_for_curve"]:
        continue
    s_ = g.set_index("age").progress.sort_index()
    y = s_.reindex(range(int(s_.index.min()), int(s_.index.max()) + 1)).interpolate().values
    tr = roll3(y)
    pk = int(np.argmax(tr))
    below = np.where(tr[pk:] < thr * tr[pk])[0]
    end = pk + int(below[0]) if len(below) else len(tr)
    if pk + 1 < end < len(y):
        seg.append((y[: pk + 1].mean(), y[pk + 1: end].mean(), y[end:].mean()))
seg = np.array(seg)
ax[2].boxplot([seg[:, 0], seg[:, 1], seg[:, 2]], showfliers=False,
              patch_artist=True, boxprops=dict(facecolor="white"), medianprops=dict(color="black"))
ax[2].set_xticks([1, 2, 3], [NAME[p] for p in order])
dunn = gates["gate2_phases_differ"]["all"]["dunn"]
ax[2].set_ylabel("Play progress medio en el tramo")
ax[2].set_title("(c) Play progress por tramo de la curva\n"
                f"Dunn-Holm: C–D p={dunn['growth_vs_decline']['p_holm']:.1e}, "
                f"M–D p={dunn['mature_vs_decline']['p_holm']:.1e}", fontsize=9)
fig.tight_layout()
fig.savefig(P["results_dir"] / "figC_validacion_fase.png", dpi=200)
plt.close(fig)
print("Figuras guardadas en", P["results_dir"])
