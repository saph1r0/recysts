"""
04_stopping_rules.py · FASE 5 · reglas de parada sobre las curvas guardadas.

ENTRA : results/logs/{modelo}_seed{s}.csv   (fase 4)
SALE  : results/04_calibration.json  umbrales fijados SOLO con semillas de calibración
        results/04_stops.csv         dónde para cada regla y qué modelo queda
        results/04_sweep.csv         barrido de τ (para el frente de Pareto)

Reglas:
  full      entrena hasta el máximo (costo máximo)
  patience  early stopping estándar: para si NDCG de validación no mejora en p épocas
            y se queda con la mejor época
  ges       Spillo et al. 2025: AER = Δ NDCG / Δ emisiones; para si AER < n
            durante más de k épocas seguidas (umbrales del paper)
  ges_norm  lo mismo, pero con precisión y costo normalizados a [0,1]
            (la solución que Spillo deja como trabajo futuro) → ablación
  faer      ganancia normalizada de precisión + λ · ganancia normalizada de equidad,
            por unidad de costo normalizado → propuesta

Para comparar con justicia, ges_norm y faer se calibran al MISMO presupuesto de
épocas (budget_fraction × épocas de patience), usando solo semillas 0–2.
"""
import numpy as np
import pandas as pd

from common import load_config, save_json

cfg = load_config()
P, T, S = cfg["paths"], cfg["training"], cfg["stopping"]
CALIB, EVAL = T["calibration_seeds"], T["evaluation_seeds"]
REPORT = ["test_ndcg", "test_recall", "test_gini", "test_aplt", "test_arp",
          "test_coverage", "spectral_ratio"]


def load(model, seed):
    f = P["logs_dir"] / f"{model}_seed{seed}.csv"
    return pd.read_csv(f) if f.exists() else None


# ── motor común: parar tras más de k épocas seguidas bajo el umbral ──
def stop_when_low(score: np.ndarray, threshold: float, k: int) -> int:
    """score[e] corresponde a la época e+1 (score[0] se ignora: no hay Δ)."""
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


def cost_series(df):
    if df["cum_emissions_kg"].notna().all():
        return df["cum_emissions_kg"].values, "emissions_kg"
    return df["cum_train_seconds"].values, "train_seconds_proxy"


def rule_ges(df, n, k):
    v = df.val_ndcg.values
    e, unit = cost_series(df)
    aer = np.full(len(v), np.inf)
    aer[1:] = np.diff(v) / np.maximum(np.diff(e), 1e-18)
    return stop_when_low(aer, n, k), unit


def norm_consts(logs):
    """Constantes de normalización tomadas SOLO de las semillas de calibración."""
    acc = [d.val_ndcg.values for d in logs]
    fair = [1 - d.val_gini.values for d in logs]           # equidad: 1 − Gini (↑ mejor)
    return {"acc_min": float(np.mean([a.min() for a in acc])),
            "acc_max": float(np.mean([a.max() for a in acc])),
            "fair_min": float(np.mean([f.min() for f in fair])),
            "fair_max": float(np.mean([f.max() for f in fair]))}


def rule_normalized(df, c, tau, k, lam):
    E = len(df)
    acc = (df.val_ndcg.values - c["acc_min"]) / max(c["acc_max"] - c["acc_min"], 1e-12)
    fair = ((1 - df.val_gini.values) - c["fair_min"]) / max(c["fair_max"] - c["fair_min"], 1e-12)
    gain = np.diff(acc, prepend=np.nan) + lam * np.diff(fair, prepend=np.nan)
    score = gain * E                                       # Δ costo normalizado = 1/E por época
    return stop_when_low(score, tau, k)


def row(df, model, seed, split, rule, param, stop, used, extra=None):
    r = {"model": model, "seed": seed, "split": split, "rule": rule, "param": param,
         "stop_epoch": int(stop), "used_epoch": int(used),
         "epochs_saved_frac": 1 - stop / len(df),
         "train_seconds": float(df.cum_train_seconds.iloc[stop - 1]),
         "energy_kwh": float(df.cum_energy_kwh.iloc[stop - 1])}
    r.update({m: float(df[m].iloc[used - 1]) for m in REPORT})
    if extra:
        r.update(extra)
    return r


rows, sweep, calib = [], [], {}
for model in T["models"]:
    cal_logs = [d for s in CALIB if (d := load(model, s)) is not None]
    if not cal_logs:
        print(f"  {model}: sin logs de calibración, se omite")
        continue
    c = norm_consts(cal_logs)

    # presupuesto objetivo = fracción de las épocas que usa patience
    pat_epochs = np.mean([rule_patience(d.val_ndcg.values, S["patience"])[0] for d in cal_logs])
    target = S["budget_fraction"] * pat_epochs

    def calibrate(lam):
        """Bisección en escala log: la parada es monótona en τ (τ mayor → para antes)."""
        def mean_ep(tau):
            return np.mean([rule_normalized(d, c, tau, S["tolerance"], lam) for d in cal_logs])
        lo, hi = np.log10(S["tau_search"][0]), np.log10(S["tau_search"][1])
        best_tau, best_gap = None, np.inf
        for _ in range(40):
            mid = (lo + hi) / 2
            ep = mean_ep(10 ** mid)
            if abs(ep - target) < best_gap:
                best_tau, best_gap = float(10 ** mid), abs(ep - target)
            if ep > target:      # para demasiado tarde → subir τ
                lo = mid
            else:
                hi = mid
        return best_tau

    calib[model] = {"norm_constants": c, "patience_epochs_calib": float(pat_epochs),
                    "target_epochs": float(target),
                    "tau_ges_norm": calibrate(0.0),
                    "tau_faer": calibrate(S["faer_lambda"]),
                    "faer_lambda": S["faer_lambda"], "tolerance": S["tolerance"]}
    cm = calib[model]
    print(f"{model}: objetivo ≈ {target:.1f} épocas | τ ges_norm={cm['tau_ges_norm']:.4g} "
          f"τ faer={cm['tau_faer']:.4g}")

    for split, seeds in (("calib", CALIB), ("eval", EVAL)):
        for seed in seeds:
            df = load(model, seed)
            if df is None:
                continue
            E = len(df)
            rows.append(row(df, model, seed, split, "full", "", E, E))
            st, used = rule_patience(df.val_ndcg.values, S["patience"])
            rows.append(row(df, model, seed, split, "patience", f"p={S['patience']}", st, used))
            for n in S["ges"]["thresholds"]:
                for k in S["ges"]["tolerances"]:
                    st, unit = rule_ges(df, n, k)
                    is_main = (n == S["ges"]["main"]["threshold"] and k == S["ges"]["main"]["tolerance"])
                    rows.append(row(df, model, seed, split, "ges" if is_main else "ges_grid",
                                    f"n={n},k={k}", st, st,
                                    {"ges_cost_unit": unit, "ges_triggered": st < E}))
            st = rule_normalized(df, c, cm["tau_ges_norm"], S["tolerance"], 0.0)
            rows.append(row(df, model, seed, split, "ges_norm", f"tau={cm['tau_ges_norm']:.4g}", st, st))
            st = rule_normalized(df, c, cm["tau_faer"], S["tolerance"], S["faer_lambda"])
            rows.append(row(df, model, seed, split, "faer", f"tau={cm['tau_faer']:.4g}", st, st))
            for tau in np.geomspace(*S["tau_search"], S["sweep_points"]):   # barrido para el Pareto (descriptivo)
                for rule, lam in (("ges_norm", 0.0), ("faer", S["faer_lambda"])):
                    st = rule_normalized(df, c, tau, S["tolerance"], lam)
                    sweep.append(row(df, model, seed, split, rule, float(tau), st, st))

stops = pd.DataFrame(rows)
stops.to_csv(P["results_dir"] / "04_stops.csv", index=False)
pd.DataFrame(sweep).to_csv(P["results_dir"] / "04_sweep.csv", index=False)
save_json(calib, P["results_dir"] / "04_calibration.json")

summary = (stops[(stops.split == "eval") & stops.rule.isin(["full", "patience", "ges", "ges_norm", "faer"])]
           .groupby(["model", "rule"])[["stop_epoch", "test_ndcg", "test_gini", "test_aplt"]].mean())
print(summary.round(4).to_string())
g = stops[stops.rule.isin(["ges", "ges_grid"])]
if len(g):
    print(f"GES se activó (paró antes del máximo) en {g.ges_triggered.mean():.0%} de las corridas "
          f"(unidad de costo: {g.ges_cost_unit.iloc[0]})")
