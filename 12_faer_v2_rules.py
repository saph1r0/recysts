"""
12_faer_v2_rules.py · Estudio 2 · calibración y reglas de parada (FAER v2).

ENTRA : results/logs_v2/{modelo}_seed{s}.csv   (03_train_log.py --v2)
SALE  : results/12_calibration.json   α*, τ y constantes, fijados SOLO con semillas de calibración
        results/12_stops.csv          dónde para cada regla y qué métricas de prueba quedan

Reglas (todas leen solo validación para decidir). Las reglas FAER (v1, v2 y ablaciones)
comparten una salvaguarda: no pueden parar antes del pico del Gini de validación.
  full         200 épocas, sin corrección
  patience     early stopping estándar, sin corrección
  faer_v1      FAER original (sin corrección, sin suavizado), recalibrado con las semillas 0–9
  faer_v2      FAER sobre listas corregidas con α* y señales suavizadas (w épocas, causal)
  budget_r     CONTROL CLAVE: época fija = presupuesto, con corrección α*, sin regla
  ── descriptivas ──
  v2_nosmooth  faer_v2 sin suavizado          v2_noalpha  faer_v2 sin corrección (α = 0)
  budget       época fija = presupuesto, sin corrección
  patience_r   época de patience con corrección α*
"""
import numpy as np
import pandas as pd

from common import load_config, save_json
from faer_v2 import alpha_tag

cfg = load_config()
P, T, S, V = cfg["paths"], cfg["training"], cfg["stopping"], cfg["faer_v2"]
LOGS = P["logs_v2_dir"]
CAL, EVS, ALPHAS, W = V["calibration_seeds"], V["evaluation_seeds"], V["alphas"], V["smooth_window"]
K, LAM = S["tolerance"], S["faer_lambda"]
TEST = ["test_ndcg", "test_recall", "test_gini", "test_coverage", "test_aplt", "test_arp"]


def load(model, seed):
    f = LOGS / f"{model}_seed{seed}.csv"
    return pd.read_csv(f) if f.exists() else None


def stop_when_low(score, threshold, k):            # idéntica a 04_stopping_rules.py
    run = 0
    for e in range(1, len(score)):
        run = run + 1 if score[e] < threshold else 0
        if run > k:
            return e + 1
    return len(score)


def rule_patience(v, p):                           # idéntica a 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


def vcols(alpha):
    """Columnas de validación: alpha=None → las originales (FAER v1 exacto)."""
    if alpha is None:
        return "val_ndcg", "val_gini"
    tg = alpha_tag(alpha)
    return f"val_ndcg_{tg}", f"val_gini_{tg}"


def tcol(metric, alpha):
    return metric if alpha is None else f"{metric}_{alpha_tag(alpha)}"


def norm_consts(logs, alpha):
    a_col, g_col = vcols(alpha)
    acc = [d[a_col].values for d in logs]
    fair = [1 - d[g_col].values for d in logs]
    return {"acc_min": float(np.mean([a.min() for a in acc])), "acc_max": float(np.mean([a.max() for a in acc])),
            "fair_min": float(np.mean([f.min() for f in fair])), "fair_max": float(np.mean([f.max() for f in fair]))}


def faer_stop(df, c, alpha, w, tau):
    a_col, g_col = vcols(alpha)
    acc = (df[a_col] - c["acc_min"]) / max(c["acc_max"] - c["acc_min"], 1e-12)
    fair = ((1 - df[g_col]) - c["fair_min"]) / max(c["fair_max"] - c["fair_min"], 1e-12)
    if w > 1:                                       # media móvil CAUSAL: solo épocas pasadas
        acc = acc.rolling(w, min_periods=1).mean()
        fair = fair.rolling(w, min_periods=1).mean()
    gain = np.diff(acc.values, prepend=np.nan) + LAM * np.diff(fair.values, prepend=np.nan)
    score = gain * len(df)
    # salvaguarda común (anexo): no se puede parar antes del pico del Gini de validación del
    # modelo sin corregir; antes de ese pico el modelo aún es casi aleatorio y su Gini bajo es falso
    warm = int(np.argmax(df.val_gini.values))
    score[: warm + 1] = np.inf
    return stop_when_low(score, tau, K)


def calibrate(logs, c, alpha, w, target):
    """Bisección en log τ (τ mayor → para antes), solo con semillas de calibración."""
    def mean_ep(tau):
        return np.mean([faer_stop(d, c, alpha, w, tau) for d in logs])
    lo, hi = np.log10(S["tau_search"][0]), np.log10(S["tau_search"][1])
    best_tau, best_gap = None, np.inf
    for _ in range(40):
        mid = (lo + hi) / 2
        ep = mean_ep(10 ** mid)
        if abs(ep - target) < best_gap:
            best_tau, best_gap = float(10 ** mid), abs(ep - target)
        if ep > target:
            lo = mid
        else:
            hi = mid
    return best_tau, float(mean_ep(best_tau))


def row(df, model, seed, split, rule, stop, used, alpha, extra=None):
    r = {"model": model, "seed": seed, "split": split, "rule": rule,
         "alpha": np.nan if alpha is None else alpha, "stop_epoch": int(stop), "used_epoch": int(used),
         "epochs_saved_frac": 1 - stop / len(df),
         "energy_kwh": float(df.cum_energy_kwh.iloc[stop - 1]),
         "train_seconds": float(df.cum_train_seconds.iloc[stop - 1])}
    for m in TEST:
        col = tcol(m, alpha)
        r[m] = float(df[col].iloc[used - 1]) if col in df else np.nan
    r.update(extra or {})
    return r


rows, calib = [], {}
for model in V["models"]:
    cal = [d for s in CAL if (d := load(model, s)) is not None]
    if len(cal) < len(CAL):
        print(f"  AVISO {model}: hay {len(cal)} de {len(CAL)} semillas de calibración")
    if not cal:
        continue

    # control: con α = 0 la validación debe coincidir con la original
    gap = max(float((d.val_ndcg - d[vcols(0.0)[0]]).abs().max()) for d in cal) if 0.0 in ALPHAS else np.nan
    if gap > 1e-6:
        print(f"  AVISO {model}: α=0 difiere de la validación original en {gap:.2e} (empates en el top-K)")

    # presupuesto: 50% de las épocas de patience (calibración)
    pat = {i: rule_patience(d.val_ndcg.values, S["patience"]) for i, d in enumerate(cal)}
    target = S["budget_fraction"] * np.mean([p[0] for p in pat.values()])
    budget_ep = int(round(target))

    # α*: en la época que usa patience, menor Gini de validación con NDCG ≥ ndcg_keep × α=0
    table = {}
    for a in ALPHAS:
        a_col, g_col = vcols(a)
        table[a] = {"val_ndcg": float(np.mean([d[a_col].iloc[pat[i][1] - 1] for i, d in enumerate(cal)])),
                    "val_gini": float(np.mean([d[g_col].iloc[pat[i][1] - 1] for i, d in enumerate(cal)]))}
    floor = V["ndcg_keep"] * table[0.0]["val_ndcg"]
    ok = [a for a in ALPHAS if table[a]["val_ndcg"] >= floor]
    a_star = min(ok, key=lambda a: table[a]["val_gini"])

    consts = {"v1": norm_consts(cal, None), "a_star": norm_consts(cal, a_star), "a0": norm_consts(cal, 0.0)}
    specs = {  # regla: (constantes, α, ventana)
        "faer_v1": (consts["v1"], None, 1),
        "faer_v2": (consts["a_star"], a_star, W),
        "v2_nosmooth": (consts["a_star"], a_star, 1),
        "v2_noalpha": (consts["a0"], 0.0, W),
    }
    taus = {}
    for name, (c, a, w) in specs.items():
        taus[name], reached = calibrate(cal, c, a, w, target)
        taus[name + "_calib_mean_epochs"] = reached
        if abs(reached - target) > 2:
            print(f"  AVISO {model}/{name}: la calibración quedó en {reached:.1f} épocas (objetivo {target:.1f})")

    calib[model] = {"calibration_seeds": CAL, "target_epochs": float(target), "budget_epoch": budget_ep,
                    "alpha_star": a_star, "alpha_table_at_patience_epoch": {str(a): v for a, v in table.items()},
                    "ndcg_floor": floor, "taus": taus, "norm_constants": consts,
                    "smooth_window": W, "faer_lambda": LAM, "tolerance": K}
    print(f"{model}: presupuesto ≈ {target:.1f} épocas | α* = {a_star} | "
          + " ".join(f"τ {n}={taus[n]:.4g} ({taus[n + '_calib_mean_epochs']:.1f} ép.)" for n in specs))

    for split, seeds in (("calib", CAL), ("eval", EVS)):
        for seed in seeds:
            df = load(model, seed)
            if df is None:
                continue
            E = len(df)
            st, used = rule_patience(df.val_ndcg.values, S["patience"])
            rows += [row(df, model, seed, split, "full", E, E, None),
                     row(df, model, seed, split, "patience", st, used, None),
                     row(df, model, seed, split, "patience_r", st, used, a_star)]
            for name, (c, a, w) in specs.items():
                e = faer_stop(df, c, a, w, taus[name])
                rows.append(row(df, model, seed, split, name, e, e, a))
            b = min(budget_ep, E)
            rows += [row(df, model, seed, split, "budget_r", b, b, a_star),
                     row(df, model, seed, split, "budget", b, b, None)]

stops = pd.DataFrame(rows)
stops.to_csv(P["results_dir"] / "12_stops.csv", index=False)
save_json(calib, P["results_dir"] / "12_calibration.json")
show = ["full", "patience", "faer_v1", "faer_v2", "budget_r", "v2_nosmooth", "v2_noalpha", "budget", "patience_r"]
ev = stops[stops.split == "eval"]
if len(ev):
    print(ev[ev.rule.isin(show)].groupby(["model", "rule"])[["stop_epoch", "test_ndcg", "test_gini",
                                                            "test_coverage"]].mean().round(4).to_string())
else:
    print("Aún no hay semillas de evaluación: solo se fijó la calibración.")
