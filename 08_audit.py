"""
08_audit.py · auditoría de integridad de los resultados (SOLO LECTURA).

No entrena ni modifica nada. Para cada comprobación imprime OK / FALLA / AVISO
y guarda todo en results/08_audit.json.

  1. Datos       : son los de KuaiRec real y pasaron los controles de la fase 2
  2. Logs        : 26 corridas completas, sin NaN, coherentes con su meta y su .npy
  3. Entorno     : cada log corresponde a UNA fila de CodeCarbon, todas con el mismo Python
  4. Recálculo   : patience, la calibración y 04_stops.csv se reproducen desde los logs
  5. Sin fugas   : las reglas de parada y la calibración no leen métricas de prueba
  6. Preregistro : commiteado antes de la primera corrida y config.yaml sin cambios después

Uso:  python 08_audit.py
"""
import ast
import subprocess

import numpy as np
import pandas as pd

from common import ROOT, load_config, load_json, save_json

cfg = load_config()
P, T, S = cfg["paths"], cfg["training"], cfg["stopping"]
SEEDS = T["calibration_seeds"] + T["evaluation_seeds"]
E = T["max_epochs"]
out = []


def check(name, ok, detail="", level="FALLA"):
    status = "OK" if ok else level
    out.append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status:5s}] {name}" + (f"  · {detail}" if detail != "" else ""))


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


# ── 1. Datos ──────────────────────────────────────────────────
print("\n── 1. Datos ──")
rep = load_json(P["results_dir"] / "01_data_report.json")
check("Filas = Tabla 1 de Gao et al. (datos reales, no sintéticos)",
      rep["rows"] == {"big": 12_530_806, "small": 4_676_570}, rep["rows"])
check("raw_dir no apunta a datos sintéticos", "synthetic" not in str(P["raw_dir"]), P["raw_dir"])
check("Sin pares usuario-video repetidos entre train y test",
      rep["checks"]["train_test_overlap_pairs"] == 0)
check("Popularidad supera a aleatorio",
      rep["sanity"]["ndcg_popularity"] > rep["sanity"]["ndcg_random"],
      {k: round(v, 4) for k, v in rep["sanity"].items()})

# ── 2. Logs de entrenamiento ─────────────────────────────────
print("\n── 2. Logs de entrenamiento ──")
d = np.load(P["processed_dir"] / "dataset.npz")
n_test = len(d["test_users"])
cols = ["loss", "val_ndcg", "val_gini", "test_ndcg", "test_gini", "test_aplt", "spectral_ratio"]
logs, metas, fingerprints = {}, {}, {}
for m in T["models"]:
    for s in SEEDS:
        tag = f"{m}_seed{s}"
        f_csv, f_meta, f_npy = (P["logs_dir"] / f"{tag}{x}" for x in (".csv", "_meta.json", "_test_ndcg.npy"))
        if not (f_csv.exists() and f_meta.exists() and f_npy.exists()):
            check(tag, False, "faltan archivos")
            continue
        df, meta, arr = pd.read_csv(f_csv), load_json(f_meta), np.load(f_npy)
        problems = []
        if len(df) != E or not (df.epoch.values == np.arange(1, E + 1)).all():
            problems.append("épocas incompletas")
        if not np.isfinite(df[cols].values).all():
            problems.append("NaN/Inf en métricas")
        if not df.cum_train_seconds.is_monotonic_increasing:
            problems.append("tiempo acumulado no monótono")
        if (meta["model"], meta["seed"], meta["epochs"]) != (m, s, E):
            problems.append("meta.json no coincide con el nombre del archivo")
        if meta["config"] != T:
            diff = {k: (meta["config"].get(k), T[k]) for k in T if meta["config"].get(k) != T[k]}
            problems.append(f"config distinta a config.yaml: {diff}")
        if arr.shape != (E, n_test):
            problems.append(f".npy con forma {arr.shape}")
        elif not np.allclose(np.nanmean(arr, axis=1), df.test_ndcg.values, atol=1e-5):
            problems.append(".npy no coincide con test_ndcg del csv")
        check(tag, not problems, "; ".join(problems) or f"device={meta['device']}")
        logs[(m, s)], metas[(m, s)] = df, meta
        fingerprints[(m, s)] = tuple(df.val_ndcg.round(6).values[:30])

check(f"Hay {len(T['models']) * len(SEEDS)} corridas", len(logs) == len(T["models"]) * len(SEEDS), len(logs))
check("Todas las curvas son distintas entre sí (no hay archivos copiados)",
      len(set(fingerprints.values())) == len(fingerprints))
for m in T["models"]:
    devs = {metas[k]["device"] for k in metas if k[0] == m}
    check(f"{m}: mismo dispositivo en todas las semillas", len(devs) == 1, devs)

# ── 3. Entorno y energía ─────────────────────────────────────
print("\n── 3. Entorno y energía ──")
f_em = P["logs_dir"] / "emissions.csv"
first_run_start = None
if f_em.exists():
    em = pd.read_csv(f_em)
    em[["model", "seed"]] = em.project_name.str.extract(r"(\w+)_s(\d+)")
    em["seed"] = em.seed.astype(int)
    em["start"] = pd.to_datetime(em.timestamp) - pd.to_timedelta(em.duration, unit="s")
    matched, missing = [], []
    for (m, s), meta in metas.items():
        rows = em[(em.model == m) & (em.seed == s)]
        if meta.get("energy_kwh_total") is None:
            missing.append(f"{m}_s{s}")
            continue
        hit = rows[np.isclose(rows.energy_consumed, meta["energy_kwh_total"], rtol=1e-6)]
        if len(hit) == 1:
            matched.append(hit.index[0])
        else:
            missing.append(f"{m}_s{s}")
    check("Cada log tiene exactamente una fila de CodeCarbon que coincide en energía",
          not missing, missing or f"{len(matched)} coincidencias")
    used = em.loc[matched]
    pv = sorted(used.python_version.astype(str).unique())
    check("Todas las corridas que quedaron usan el mismo Python", len(pv) == 1, pv)
    discarded = em.drop(index=matched)
    check("Filas de CodeCarbon descartadas (documentar en el paper)", True,
          [f"{r.project_name} (Python {r.python_version})" for r in discarded.itertuples()] or "ninguna")
    if len(used):
        first_run_start = used.start.min()
        print(f"        primera corrida que quedó en los logs empezó: {first_run_start}")
else:
    check("emissions.csv existe", False, "sin CodeCarbon no se puede verificar el entorno", level="AVISO")

# ── 4. Recálculo desde los logs ──────────────────────────────
print("\n── 4. Recálculo desde los logs ──")


def rule_patience(v, p):                       # copia literal de 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


st = pd.read_csv(P["results_dir"] / "04_stops.csv")
bad = 0
for r in st[st.rule == "patience"].itertuples():
    df = logs.get((r.model, int(r.seed)))
    if df is not None and rule_patience(df.val_ndcg.values, S["patience"]) != (r.stop_epoch, r.used_epoch):
        bad += 1
check("Patience se reproduce desde los logs", bad == 0, f"{bad} discrepancias")

bad = 0
for r in st.itertuples():
    df = logs.get((r.model, int(r.seed)))
    if df is None:
        continue
    row = df.iloc[int(r.used_epoch) - 1]
    if not (np.isclose(row.test_gini, r.test_gini) and np.isclose(row.test_ndcg, r.test_ndcg)):
        bad += 1
check("Cada fila de 04_stops.csv sale del log en su época usada", bad == 0, f"{bad} de {len(st)} filas no coinciden")

cal = load_json(P["results_dir"] / "04_calibration.json")
for m in cal:
    cal_logs = [logs[(m, s)] for s in T["calibration_seeds"] if (m, s) in logs]
    pat = np.mean([rule_patience(df.val_ndcg.values, S["patience"])[0] for df in cal_logs])
    acc_max = np.mean([df.val_ndcg.max() for df in cal_logs])
    ok = np.isclose(pat, cal[m]["patience_epochs_calib"]) and np.isclose(acc_max, cal[m]["norm_constants"]["acc_max"])
    check(f"{m}: calibración recalculada SOLO con semillas {T['calibration_seeds']}", ok,
          f"patience={pat:.2f} vs guardado={cal[m]['patience_epochs_calib']:.2f}")

# ── 5. Sin fugas del conjunto de prueba ──────────────────────
print("\n── 5. Sin fugas del conjunto de prueba ──")
src = (ROOT / "04_stopping_rules.py").read_text()
fns = {n.name: ast.get_source_segment(src, n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
decide = ["stop_when_low", "rule_patience", "cost_series", "rule_ges", "norm_consts", "rule_normalized", "calibrate"]
leak = [f for f in decide if f in fns and "test_" in fns[f]]
check("Reglas de parada y calibración no leen métricas test_*", not leak, leak or "solo usan val_*")
check("La calibración usa solo CALIB", "for s in CALIB" in src)

# ── 6. Preregistro y cambios posteriores ─────────────────────
print("\n── 6. Preregistro ──")
pre = (ROOT / "PREREGISTRO.md").read_text()
check("PREREGISTRO.md tiene fecha y commit rellenados", "____" not in pre, level="AVISO")
fmt = ["--format=%h %ad", "--date=format-local:%Y-%m-%dT%H:%M:%S"]
added = git("log", "--diff-filter=A", *fmt, "--", "PREREGISTRO.md")
if not added:
    check("PREREGISTRO.md está commiteado", False, "no aparece en git")
else:
    h, when = added.splitlines()[-1].split()
    when = pd.Timestamp(when)
    check("PREREGISTRO.md está commiteado", True, f"{h} el {when}")
    if first_run_start is not None:
        check("Preregistro commiteado ANTES de la primera corrida", when < first_run_start,
              f"preregistro {when} · primera corrida {first_run_start}")
    later_cfg = git("log", *fmt, f"{h}..HEAD", "--", "config.yaml")
    check("config.yaml sin cambios después del preregistro", not later_cfg, later_cfg or "")
    later_py = git("log", *fmt, "--format=%h %ad %s", f"{h}..HEAD", "--", "*.py")
    check("Cambios de código después del preregistro (revisar y documentar)", not later_py,
          later_py or "", level="AVISO")
dirty = git("status", "--porcelain")
check("Repositorio sin cambios sin commitear", not dirty, dirty or "", level="AVISO")

save_json(out, P["results_dir"] / "08_audit.json")
n = pd.Series([o["status"] for o in out]).value_counts().to_dict()
print(f"\nResumen: {n}  → results/08_audit.json")
