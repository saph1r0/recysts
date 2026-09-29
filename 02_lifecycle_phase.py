"""
02_lifecycle_phase.py · FASE 3 · fase del ciclo de vida (definición LHRL).

ENTRA : item_daily_features.csv + dataset.npz (fecha de referencia, exposición)
SALE  : data/processed/phases.csv
        results/02_phase_gates.json  (las pruebas que deciden si H3/H4 siguen)

Idea (Lu et al., AAAI-26):
  · la "vitalidad" de un video = play progress (cuánto de él ve la gente), NO vistas
  · se mira contra los días desde la subida
  · Growth  = antes del pico
    Mature  = entre el pico y la inflexión (la caída más empinada)
    Decline = después de la inflexión
  · la fase se calcula en la fecha de referencia usando SOLO datos hasta esa fecha

Puertas (si fallan, H3/H4 se reportan solo como descriptivo):
  1) |Spearman(fase, log exposición)| < 0.30   → la fase ya no es popularidad
  2) Kruskal-Wallis + Dunn-Holm: Decline < Growth y Decline < Mature
  3) % de videos con pico en ≤ 7 días, para comparar con el 92.9% de LHRL
"""
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.seasonal import STL

from common import load_config, save_json, holm

cfg = load_config()
P, L = cfg["paths"], cfg["lifecycle"]
data = np.load(P["processed_dir"] / "dataset.npz")
item_map = pd.read_csv(P["processed_dir"] / "item_map.csv")
exposure = data["popularity"]   # popularidad usada en todo el proyecto (config: popularity_by)

ref = pd.Timestamp(L["reference_date"]) if L["reference_date"] else \
    pd.to_datetime(float(data["reference_ts"]), unit="s").normalize()
window_start = pd.Timestamp(L["window_start"])
print(f"Fecha de referencia para la fase: {ref.date()}")

# ── play progress diario ─────────────────────────────────────
df = pd.read_csv(P["raw_dir"] / "item_daily_features.csv")
df["day"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
df["upload"] = pd.to_datetime(df["upload_dt"], errors="coerce")
if "play_progress" in df.columns:
    df["progress"] = df["play_progress"]
else:
    df["progress"] = df["play_duration"] / (df["play_cnt"] * df["video_duration"]).replace(0, np.nan)
df = df.dropna(subset=["progress", "upload"])
df = df[df.video_id.isin(item_map.video_id)]
df["age"] = (df.day - df.upload).dt.days
df = df[df.age >= 0]
print(f"play progress: mediana={df.progress.median():.3f} (si ≫1 revisa unidades ms/s)")


def smooth(y: np.ndarray, period: int) -> np.ndarray:
    """Media móvil de 3 días. STL se descartó para ubicar el pico: su tendencia
    en el último día (justo la fecha de referencia) es poco confiable."""
    if L.get("smoothing", "roll3") == "stl" and len(y) >= 2 * period + 1:
        return STL(y, period=period, robust=True).fit().trend
    return pd.Series(y).rolling(3, center=True, min_periods=1).mean().values


def peak_and_inflection(trend: np.ndarray) -> tuple[int, int]:
    """Devuelve (pico, fin de la madurez). Madurez = días tras el pico en que la
    curva sigue en >= mature_threshold × pico ("estabilidad relativa", LHRL)."""
    peak = int(np.argmax(trend))
    below = np.where(trend[peak:] < L["mature_threshold"] * trend[peak])[0]
    end = peak + int(below[0]) if len(below) else len(trend)
    return peak, end


def curve(g: pd.DataFrame) -> np.ndarray:
    s = g.set_index("age")["progress"].sort_index()
    s = s.reindex(range(int(s.index.min()), int(s.index.max()) + 1)).interpolate()
    return s.values


rows, segments = [], []
for vid, g in df.groupby("video_id"):
    censored = bool(g.upload.iloc[0] < window_start)       # subió antes de que empiece el registro
    g_ref = g[g.day <= ref]                                 # SIN mirar el futuro
    phase, peak, infl = "unknown", np.nan, np.nan
    if len(g_ref) >= L["min_days_for_curve"] and not censored:
        y = curve(g_ref)
        t = smooth(y, L["stl_period"])
        peak, infl = peak_and_inflection(t)
        now = len(t) - 1
        phase = "growth" if now <= peak else ("mature" if now < infl else "decline")
    # curva completa (toda la ventana) solo para las pruebas descriptivas de la puerta 2 y 3
    if len(g) >= L["min_days_for_curve"] and not censored:
        y_full = curve(g)
        t_full = smooth(y_full, L["stl_period"])
        pk, inf_ = peak_and_inflection(t_full)
        segments.append({"video_id": vid, "peak_day": pk,
                         "growth": y_full[: pk + 1].mean(),
                         "mature": y_full[pk + 1: inf_].mean() if inf_ > pk + 1 else np.nan,
                         "decline": y_full[inf_:].mean() if inf_ < len(y_full) else np.nan})
    rows.append({"video_id": vid, "phase": phase, "censored": censored,
                 "peak_day": peak, "mature_end_day": infl})

ph = item_map.merge(pd.DataFrame(rows), on="video_id", how="left")
ph["phase"] = ph["phase"].fillna("unknown")
ph["censored"] = ph["censored"].fillna(False)
ph["log_exposure"] = np.log1p(exposure[ph.i.values])
ph.to_csv(P["processed_dir"] / "phases.csv", index=False)

gates = {"reference_date": str(ref.date()),
         "distribution": ph.phase.value_counts().to_dict(),
         "censored_videos": int(ph.censored.sum())}

# ── Puerta 1: fase ≠ popularidad ─────────────────────────────
lab = ph[ph.phase != "unknown"]
order = lab.phase.map({"growth": 0, "mature": 1, "decline": 2})
rho, p_rho = stats.spearmanr(order, lab.log_exposure) if lab.phase.nunique() > 1 else (np.nan, np.nan)
gates["gate1_spearman"] = {"rho": float(rho), "p": float(p_rho),
                           "pass": bool(abs(rho) < L["gate_max_abs_spearman"])}


# ── Puerta 2: fases estadísticamente distintas (réplica LHRL) ─
def dunn_holm(groups: dict) -> dict:
    names = list(groups)
    allv = np.concatenate([groups[n] for n in names])
    ranks = stats.rankdata(allv)
    N = len(allv)
    _, counts = np.unique(allv, return_counts=True)
    tie = 1 - (counts ** 3 - counts).sum() / (N ** 3 - N)
    mean_rank, start = {}, 0
    for n in names:
        mean_rank[n] = ranks[start: start + len(groups[n])].mean()
        start += len(groups[n])
    raw, diff = {}, {}
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            a, b = names[a_i], names[b_i]
            se = np.sqrt(tie * N * (N + 1) / 12 * (1 / len(groups[a]) + 1 / len(groups[b])))
            z = (mean_rank[a] - mean_rank[b]) / se
            raw[f"{a}_vs_{b}"] = float(2 * stats.norm.sf(abs(z)))
            diff[f"{a}_vs_{b}"] = float(np.median(groups[a]) - np.median(groups[b]))
    adj = holm(raw)
    return {k: {"p_holm": adj[k], "median_diff": diff[k]} for k in raw}


seg = pd.DataFrame(segments).dropna()
seg = seg.merge(item_map, on="video_id")
seg["popular"] = ~data["longtail"][seg.i.values]
gate2 = {}
for label, sub in [("all", seg), ("popular", seg[seg.popular]), ("longtail", seg[~seg.popular])]:
    if len(sub) < 10:
        continue
    groups = {k: sub[k].values for k in ("growth", "mature", "decline")}
    kw = stats.kruskal(*groups.values())
    dunn = dunn_holm(groups)
    gate2[label] = {"n_videos": int(len(sub)), "kruskal_p": float(kw.pvalue), "dunn": dunn}
ok_all = gate2.get("all", {})
gates["gate2_phases_differ"] = gate2
gates["gate2_pass"] = bool(
    ok_all and ok_all["kruskal_p"] < 1e-3
    and ok_all["dunn"]["growth_vs_decline"]["median_diff"] > 0
    and ok_all["dunn"]["growth_vs_decline"]["p_holm"] < 0.01
    and ok_all["dunn"]["mature_vs_decline"]["median_diff"] > 0
    and ok_all["dunn"]["mature_vs_decline"]["p_holm"] < 0.01)

# ── Puerta 3: descriptivo comparable con LHRL ────────────────
gates["gate3_share_peak_within_7_days"] = float((seg.peak_day <= 6).mean()) if len(seg) else np.nan
gates["gate3_reference_LHRL"] = 0.929
gates["H3_H4_enabled"] = bool(gates["gate1_spearman"]["pass"] and gates["gate2_pass"])

save_json(gates, P["results_dir"] / "02_phase_gates.json")
print("Distribución de fases:", gates["distribution"])
print(f"Puerta 1 (Spearman) ρ={rho:.3f} → {'PASA' if gates['gate1_spearman']['pass'] else 'FALLA'}")
print(f"Puerta 2 (KW + Dunn) → {'PASA' if gates['gate2_pass'] else 'FALLA'}")
print(f"Puerta 3: {gates['gate3_share_peak_within_7_days']:.1%} con pico ≤ 7 días (LHRL: 92.9%)")
print(f"H3/H4 {'habilitadas' if gates['H3_H4_enabled'] else 'solo descriptivas'}")
