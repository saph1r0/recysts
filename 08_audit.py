"""
08_audit.py · auditoría de integridad de los resultados (SOLO LECTURA).

No entrena ni modifica nada. Para cada comprobación imprime su estado y guarda todo en
results/08_audit.json.

  OK          la comprobación pasa
  FALLA       los resultados no son confiables hasta arreglarlo
  DESVIACIÓN  el protocolo registrado no se siguió al pie de la letra: hay que declararlo en el artículo
  AVISO       algo que revisar o documentar, sin efecto sobre los números

ESTUDIO 1 (PREREGISTRO.md)
  1. Datos       : son los de KuaiRec real y pasaron los controles de la fase 2
  2. Logs        : 26 corridas completas, sin NaN, coherentes con su meta y su .npy
  3. Entorno     : cada log corresponde a UNA fila de CodeCarbon, todas con el mismo Python
  4. Recálculo   : patience, la calibración y 04_stops.csv se reproducen desde los logs
  5. Sin fugas   : las reglas de parada y la calibración no leen métricas de prueba
  6. Preregistro : commiteado antes de la primera corrida y parámetros sin cambios después

ESTUDIO 2 (PREREGISTRO_ANEXO_FAERv2.md)
  7. Logs        : 20 corridas de MF en logs_v2/, con las columnas de cada α
  8. Entorno     : igual que el punto 3
  9. Recálculo   : presupuesto, α*, 12_stops.csv y H5–H6 se reproducen desde los logs
 10. Sin fugas   : las reglas y la calibración de 12_faer_v2_rules.py no leen métricas de prueba
 11. Anexo       : commiteado antes de las semillas 20–29; código y calibración fijados antes de ellas

ESTUDIO 3 (PREREGISTRO_ANEXO_ESTUDIO3.md)
 12. Logs        : 85 corridas de selección y 50 de evaluación en logs_v3/, completas y coherentes
 13. Entorno     : una fila de CodeCarbon por corrida, sin solapamientos, mismo Python; corridas
                   interrumpidas por reposo y su re-medición de energía
 14. Recálculo   : B2, la selección y H8 se reproducen desde los logs; bpr reproduce el Estudio 1
 15. Sin fugas   : la selección (14_study3_select.py, study3.py) no lee métricas de prueba
 16. Anexo       : anexo y selección commiteados antes de las semillas 30–39; código sin cambios

ESTUDIO 4 (PREREGISTRO_ANEXO_ESTUDIO4.md) · réplica en KuaiRand-Pure
 17. Datos       : md5 publicado, tope del 1% (enmienda 1) y dataset.npz coherente con el informe
 18. Logs        : 10 corridas completas de MF, coherentes con su meta; la piloto sin columnas de prueba
 19. Entorno     : una fila de CodeCarbon por corrida, sin solapamientos ni duraciones anómalas
 20. Recálculo   : Patience, H10 y H11 se reproducen desde los logs
 21. Anexo       : commiteado antes de descargar los datos; enmienda y código fijados antes de las semillas 40–49

Uso:  python 08_audit.py
"""
import ast
import subprocess

import numpy as np
import pandas as pd
import yaml

from common import ROOT, load_config, load_json, save_json

cfg = load_config()
P, T, S, V = cfg["paths"], cfg["training"], cfg["stopping"], cfg["faer_v2"]
SEEDS = T["calibration_seeds"] + T["evaluation_seeds"]
E = T["max_epochs"]
out = []


def check(name, ok, detail="", level="FALLA"):
    status = "OK" if ok else level
    out.append({"check": name, "status": status, "detail": str(detail)})
    print(f"[{status:10s}] {name}" + (f"  · {detail}" if detail != "" else ""))


def git(*args):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


FMT = ["--format=%h %ad", "--date=format-local:%Y-%m-%dT%H:%M:%S"]


def commits(path, *rev):
    """[(hash, fecha)] de los commits que tocan `path`, del más antiguo al más nuevo."""
    txt = git("log", "--reverse", *FMT, *rev, "--", path) or ""
    return [(h, pd.Timestamp(w)) for h, w in (line.split() for line in txt.splitlines())]


def last_before(path, when):
    """Último commit que toca `path` antes del instante `when` (None si no hay)."""
    prev = [c for c in commits(path) if when is None or c[1] < when]
    return prev[-1] if prev else None


def rule_patience(v, p):                       # copia literal de 04_stopping_rules.py
    best, best_ep = -np.inf, 1
    for e, x in enumerate(v, start=1):
        if x > best:
            best, best_ep = x, e
        elif e - best_ep >= p:
            return e, best_ep
    return len(v), best_ep


d = np.load(P["processed_dir"] / "dataset.npz")
n_test = len(d["test_users"])
BASE_COLS = ["loss", "val_ndcg", "val_gini", "test_ndcg", "test_gini", "test_aplt", "spectral_ratio"]


def check_logs(logs_dir, models, seeds, cols, prefix=""):
    """Corridas completas, sin NaN y coherentes con su meta.json y su .npy."""
    logs, metas, fingerprints = {}, {}, {}
    for m in models:
        for s in seeds:
            tag = f"{m}_seed{s}"
            f_csv, f_meta, f_npy = (logs_dir / f"{tag}{x}" for x in (".csv", "_meta.json", "_test_ndcg.npy"))
            if not (f_csv.exists() and f_meta.exists() and f_npy.exists()):
                check(prefix + tag, False, "faltan archivos")
                continue
            df, meta, arr = pd.read_csv(f_csv), load_json(f_meta), np.load(f_npy)
            problems = []
            if len(df) != E or not (df.epoch.values == np.arange(1, E + 1)).all():
                problems.append("épocas incompletas")
            missing = [c for c in cols if c not in df]
            if missing:
                problems.append(f"faltan columnas: {missing[:4]}")
            elif not np.isfinite(df[cols].values).all():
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
            check(prefix + tag, not problems, "; ".join(problems) or f"device={meta['device']}")
            logs[(m, s)], metas[(m, s)] = df, meta
            fingerprints[(m, s)] = tuple(df.val_ndcg.round(6).values[:30])
    n = len(models) * len(seeds)
    check(f"{prefix}Hay {n} corridas", len(logs) == n, len(logs))
    check(f"{prefix}Todas las curvas son distintas entre sí (no hay archivos copiados)",
          len(set(fingerprints.values())) == len(fingerprints))
    for m in models:
        devs = {metas[k]["device"] for k in metas if k[0] == m}
        check(f"{prefix}{m}: mismo dispositivo en todas las semillas", len(devs) == 1, devs)
    return logs, metas


def check_energy(logs_dir, metas, prefix=""):
    """Cada log ↔ una fila de CodeCarbon. Devuelve {(modelo, semilla): (inicio, fin)}."""
    f_em = logs_dir / "emissions.csv"
    if not f_em.exists():
        check(f"{prefix}emissions.csv existe", False, "sin CodeCarbon no se puede verificar el entorno",
              level="AVISO")
        return {}
    em = pd.read_csv(f_em)
    em[["model", "seed"]] = em.project_name.str.extract(r"(\w+)_s(\d+)")
    em["seed"] = em.seed.astype(int)
    em["end"] = pd.to_datetime(em.timestamp)
    em["start"] = em.end - pd.to_timedelta(em.duration, unit="s")
    matched, missing, when = [], [], {}
    for (m, s), meta in metas.items():
        rows = em[(em.model == m) & (em.seed == s)]
        if meta.get("energy_kwh_total") is None:
            missing.append(f"{m}_s{s}")
            continue
        hit = rows[np.isclose(rows.energy_consumed, meta["energy_kwh_total"], rtol=1e-6)]
        if len(hit) == 1:
            matched.append(hit.index[0])
            when[(m, s)] = (hit.start.iloc[0], hit.end.iloc[0])
        else:
            missing.append(f"{m}_s{s}")
    check(f"{prefix}Cada log tiene exactamente una fila de CodeCarbon que coincide en energía",
          not missing, missing or f"{len(matched)} coincidencias")
    used = em.loc[matched]
    pv = sorted(used.python_version.astype(str).unique())
    check(f"{prefix}Todas las corridas que quedaron usan el mismo Python", len(pv) == 1, pv)
    discarded = em.drop(index=matched)
    check(f"{prefix}Filas de CodeCarbon descartadas (documentar en el paper)", True,
          [f"{r.project_name} (Python {r.python_version}, {r.duration:.0f} s)" for r in discarded.itertuples()]
          or "ninguna")
    return when


def no_test_leak(path, decide, block=None):
    """Las funciones que deciden (y, si se indica, un bloque del módulo) no nombran métricas de prueba."""
    src = (ROOT / path).read_text()
    fns = {n.name: ast.get_source_segment(src, n) for n in ast.walk(ast.parse(src))
           if isinstance(n, ast.FunctionDef)}
    absent = [f for f in decide if f not in fns]
    leak = [f for f in decide if f in fns and "test_" in fns[f]]
    if block:
        a, b = src.find(block[0]), src.find(block[1])
        segment = src[a:b] if 0 <= a < b else None
        if segment is None:
            absent.append("bloque de calibración")
        elif any(w in segment for w in ("test_", "tcol(", "EVS")):
            leak.append("bloque de calibración")
    return src, leak, absent


def prereg(path, first_run, what):
    """Versión registrada = último commit del archivo antes de la primera corrida que protege."""
    reg = last_before(path, first_run)
    if reg is None:
        check(f"{path} commiteado ANTES de {what}", False,
              f"primer commit: {(commits(path) or [('—', 'nunca')])[0]} · primera corrida: {first_run}")
        return None
    h, when = reg
    check(f"{path} commiteado ANTES de {what}", True, f"{h} el {when} · primera corrida {first_run}")
    now, then = (ROOT / path).read_text().splitlines(), (git("show", f"{h}:{path}") or "").splitlines()
    changed = [a for a, b in zip(now, then) if a != b] if len(now) == len(then) else ["(cambió el número de líneas)"]
    body = [line for line in changed if not line.startswith("Fecha:")]
    check(f"{path}: el texto es el registrado en {h} (solo cambia la línea Fecha/Commit)", not body, body[:3] or "")
    check(f"{path} tiene fecha y commit rellenados", "____" not in "\n".join(now), level="AVISO")
    return h


# ══════════════════════════════════════════════════════════════
#  ESTUDIO 1
# ══════════════════════════════════════════════════════════════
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
logs, metas = check_logs(P["logs_dir"], T["models"], SEEDS, BASE_COLS)

# ── 3. Entorno y energía ─────────────────────────────────────
print("\n── 3. Entorno y energía ──")
when1 = check_energy(P["logs_dir"], metas)
first_run_start = min((a for a, _ in when1.values()), default=None)
if first_run_start is not None:
    print(f"        primera corrida que quedó en los logs empezó: {first_run_start}")

# ── 4. Recálculo desde los logs ──────────────────────────────
print("\n── 4. Recálculo desde los logs ──")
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
src, leak, absent = no_test_leak("04_stopping_rules.py", ["stop_when_low", "rule_patience", "cost_series",
                                                          "rule_ges", "norm_consts", "rule_normalized", "calibrate"])
check("Reglas de parada y calibración no leen métricas test_*", not leak and not absent,
      leak or absent or "solo usan val_*")
check("La calibración usa solo CALIB", "for s in CALIB" in src)

# ── 6. Preregistro y cambios posteriores ─────────────────────
print("\n── 6. Preregistro ──")
h1 = prereg("PREREGISTRO.md", first_run_start, "la primera corrida")
if h1:
    # solo los parámetros registrados: los Estudios 2 a 6 añadieron cada uno su propio bloque
    then = yaml.safe_load(git("show", f"{h1}:config.yaml"))
    now = yaml.safe_load((ROOT / "config.yaml").read_text())
    for c in (then, now):
        for block in ("faer_v2", "study3", "study4", "study5", "study6"):
            c.pop(block, None)
        for path in ("logs_v2_dir", "logs_v3_dir", "logs_v5_dir"):
            c["paths"].pop(path, None)
    diff = sorted(k for k in set(then) | set(now) if then.get(k) != now.get(k))
    check("config.yaml: parámetros del Estudio 1 sin cambios después del preregistro", not diff, diff or "")
    later_py = git("log", "--format=%h %ad %s", "--date=format-local:%Y-%m-%dT%H:%M:%S", f"{h1}..HEAD", "--", "*.py")
    check("Cambios de código después del preregistro (revisar y documentar)", not later_py,
          later_py or "", level="AVISO")

# ══════════════════════════════════════════════════════════════
#  ESTUDIO 2 · FAER v2
# ══════════════════════════════════════════════════════════════
P2 = "E2 · "
CAL2, EVS2 = V["calibration_seeds"], V["evaluation_seeds"]
TAGS = [f"a{int(round(a * 100)):03d}" for a in V["alphas"]]          # como faer_v2.alpha_tag
V2_COLS = BASE_COLS + [f"{c}_{t}" for t in TAGS for c in ("val_ndcg", "val_gini", "test_ndcg", "test_gini")]

# ── 7. Logs ───────────────────────────────────────────────────
print("\n── 7. Estudio 2 · logs ──")
logs2, metas2 = check_logs(P["logs_v2_dir"], V["models"], CAL2 + EVS2, V2_COLS, P2)
if 0.0 in V["alphas"] and logs2:
    gap = max(float((df[c] - df[f"{c}_a000"]).abs().max()) for df in logs2.values()
              for c in ("val_ndcg", "val_gini", "test_ndcg", "test_gini"))
    check(f"{P2}α = 0 da las mismas métricas que sin corregir", gap < 1e-4, f"diferencia máxima {gap:.2e} (empates en el top-K)",
          level="AVISO")
shared = [k for k in logs2 if k in logs]
if shared:
    gap = max(float((logs[k][c] - logs2[k][c]).abs().max()) for k in shared for c in BASE_COLS)
    check(f"{P2}Las semillas repetidas reproducen las curvas del Estudio 1", gap < 1e-4,
          f"{len(shared)} corridas ({', '.join(f'{m}_s{s}' for m, s in shared)}), diferencia máxima {gap:.2e}",
          level="AVISO")

# ── 8. Entorno y energía ─────────────────────────────────────
print("\n── 8. Estudio 2 · entorno y energía ──")
when2 = check_energy(P["logs_v2_dir"], metas2, P2)
cal_end = max((when2[k][1] for k in when2 if k[1] in CAL2), default=None)
first_eval_start = min((when2[k][0] for k in when2 if k[1] in EVS2), default=None)

# ── 9. Recálculo ─────────────────────────────────────────────
print("\n── 9. Estudio 2 · recálculo desde los logs ──")
st2 = pd.read_csv(P["results_dir"] / "12_stops.csv")
cal2 = load_json(P["results_dir"] / "12_calibration.json")
bad = 0
for r in st2[st2.rule == "patience"].itertuples():
    df = logs2.get((r.model, int(r.seed)))
    if df is not None and rule_patience(df.val_ndcg.values, S["patience"]) != (r.stop_epoch, r.used_epoch):
        bad += 1
check(f"{P2}Patience se reproduce desde los logs", bad == 0, f"{bad} discrepancias")

bad = 0
for r in st2.itertuples():
    df = logs2.get((r.model, int(r.seed)))
    if df is None:
        continue
    sfx = "" if pd.isna(r.alpha) else f"_a{int(round(r.alpha * 100)):03d}"
    row = df.iloc[int(r.used_epoch) - 1]
    if not (np.isclose(row[f"test_gini{sfx}"], r.test_gini) and np.isclose(row[f"test_ndcg{sfx}"], r.test_ndcg)):
        bad += 1
check(f"{P2}Cada fila de 12_stops.csv sale del log en su época usada y con su α", bad == 0,
      f"{bad} de {len(st2)} filas no coinciden")


def calibration_from(seed_logs):
    """Presupuesto y α* como en el anexo (punto 5), recalculados aparte de 12_faer_v2_rules.py."""
    pat = [rule_patience(df.val_ndcg.values, S["patience"]) for df in seed_logs]
    target = S["budget_fraction"] * np.mean([p[0] for p in pat])
    table = {a: (np.mean([df[f"val_ndcg_{t}"].iloc[p[1] - 1] for df, p in zip(seed_logs, pat)]),
                 np.mean([df[f"val_gini_{t}"].iloc[p[1] - 1] for df, p in zip(seed_logs, pat)]))
             for a, t in zip(V["alphas"], TAGS)}
    ok = [a for a in V["alphas"] if table[a][0] >= V["ndcg_keep"] * table[0.0][0]]
    return float(target), min(ok, key=lambda a: table[a][1])


for m in cal2:
    seed_logs = [logs2[(m, s)] for s in CAL2 if (m, s) in logs2]
    if len(seed_logs) < len(CAL2):
        check(f"{P2}{m}: calibración recalculada", False, f"solo hay {len(seed_logs)} de {len(CAL2)} logs")
        continue
    target, a_star = calibration_from(seed_logs)
    same = np.isclose(target, cal2[m]["target_epochs"]) and a_star == cal2[m]["alpha_star"]
    check(f"{P2}{m}: presupuesto y α* recalculados SOLO con semillas {CAL2[0]}–{CAL2[-1]}", same,
          f"presupuesto {target:.1f} · α* = {a_star} vs guardado {cal2[m]['target_epochs']:.1f} · "
          f"{cal2[m]['alpha_star']}")
    rules = [k for k in cal2[m]["taus"] if not k.endswith("_calib_mean_epochs")]
    off = {r: (float(st2[(st2.model == m) & (st2.split == "calib") & (st2.rule == r)].stop_epoch.mean()),
               cal2[m]["taus"][f"{r}_calib_mean_epochs"]) for r in rules}
    off = {r: v for r, v in off.items() if not np.isclose(*v)}
    check(f"{P2}{m}: cada τ gasta en calibración las épocas que dice 12_calibration.json", not off, off or "")

tests2 = load_json(P["results_dir"] / "13_tests.json")
ev2 = st2[st2.split == "eval"]
bad = []
for m, res in tests2.items():
    g = {r: ev2[(ev2.model == m) & (ev2.rule == r)].set_index("seed").test_gini
         for r in ("faer_v2", "faer_v1", "budget_r")}
    for name, other in (("H5_gini_v2_vs_v1", "faer_v1"), ("H6_gini_v2_vs_budget_r", "budget_r")):
        if not np.isclose((g["faer_v2"] - g[other]).mean(), res[name]["mean_diff"]):
            bad.append(f"{m}:{name}")
    if sorted(g["faer_v2"].index) != EVS2:
        bad.append(f"{m}: semillas {sorted(g['faer_v2'].index)}")
check(f"{P2}H5 y H6 de 13_tests.json salen de 12_stops.csv con las semillas {EVS2[0]}–{EVS2[-1]}", not bad, bad or "")

# ── 10. Sin fugas ────────────────────────────────────────────
print("\n── 10. Estudio 2 · sin fugas del conjunto de prueba ──")
_, leak, absent = no_test_leak("12_faer_v2_rules.py",
                               ["stop_when_low", "rule_patience", "vcols", "norm_consts", "faer_stop", "calibrate"],
                               block=('for model in V["models"]:', "for split, seeds in"))
check(f"{P2}Reglas, α* y τ no leen métricas test_* ni semillas de evaluación", not leak and not absent,
      leak or absent or "solo usan val_* de las semillas de calibración")

# ── 11. Anexo de preregistro ─────────────────────────────────
print("\n── 11. Estudio 2 · anexo de preregistro ──")
if first_eval_start is None:
    check(f"{P2}Se conoce el inicio de las corridas de evaluación", False, "sin emissions.csv no hay fechas")
else:
    print(f"        calibración terminó: {cal_end} · primera semilla de evaluación empezó: {first_eval_start}")
    prereg("PREREGISTRO_ANEXO_FAERv2.md", first_eval_start, f"las semillas {EVS2[0]}–{EVS2[-1]}")
    check(f"{P2}Las semillas de calibración terminaron antes de empezar las de evaluación",
          cal_end is not None and cal_end < first_eval_start, f"{cal_end} < {first_eval_start}")

    # parámetros y código fijados antes de las semillas de evaluación
    reg_cfg = last_before("config.yaml", first_eval_start)
    then = yaml.safe_load(git("show", f"{reg_cfg[0]}:config.yaml")) if reg_cfg else {}
    frozen = {k: then.get(k) for k in ("faer_v2", "stopping", "training", "evaluation")}
    diff = [k for k, v in frozen.items() if v != cfg[k]]
    check(f"{P2}config.yaml: parámetros del anexo sin cambios desde antes de las semillas de evaluación",
          reg_cfg is not None and not diff, diff or f"fijados en {reg_cfg[0]} el {reg_cfg[1]}")
    # el código no cambió entre el registro y el commit de los resultados del Estudio 2
    code = ["03_train_log.py", "faer_v2.py", "12_faer_v2_rules.py", "13_faer_v2_evaluate.py", "common.py", "models.py"]
    reg_code = [last_before(f, first_eval_start) for f in code]
    closed = commits("results/13_tests.json")[0][0]             # commit que guardó los resultados
    moved = [f for f, c in zip(code, reg_code) if c is None or git("diff", "--stat", c[0], closed, "--", f)]
    check(f"{P2}Código de entrenamiento, reglas y pruebas sin cambios entre el registro y los resultados ({closed})",
          not moved, moved or f"último cambio: {max(c[1] for c in reg_code)}")
    later = [f for f in code if git("diff", "--stat", closed, "--", f)]
    check(f"{P2}Ese código tampoco cambió después (los cambios del Estudio 3 deben dejarlo igual por defecto)",
          not later, later or "", level="AVISO")

    # ¿la calibración que se usó es la que quedó commiteada antes de evaluar?
    reg_cal = last_before("results/12_calibration.json", first_eval_start)
    if reg_cal is None:
        check(f"{P2}La calibración usada quedó commiteada antes de las semillas de evaluación", False,
              "12_calibration.json no estaba en git antes de evaluar", level="DESVIACIÓN")
    else:
        old = yaml.safe_load(git("show", f"{reg_cal[0]}:results/12_calibration.json"))
        diff = {m: {k: (old.get(m, {}).get(k), cal2[m][k]) for k in ("target_epochs", "alpha_star")
                    if old.get(m, {}).get(k) != cal2[m][k]} for m in cal2}
        diff = {m: v for m, v in diff.items() if v}
        done = sorted(k[1] for k in when2 if k[1] in CAL2 and when2[k][1] < reg_cal[1])
        check(f"{P2}La calibración usada es la commiteada antes de las semillas de evaluación", not diff,
              f"el commit {reg_cal[0]} ({reg_cal[1]}) se hizo con {len(done)} de {len(CAL2)} semillas de "
              f"calibración terminadas {done}; (commiteado, usado) = {diff}. La calibración usada se reproduce "
              "desde los logs de calibración, que terminaron antes de evaluar (ver comprobaciones anteriores)."
              if diff else f"{reg_cal[0]} el {reg_cal[1]}", level="DESVIACIÓN")

# ══════════════════════════════════════════════════════════════
#  ESTUDIO 3 · PRUEBA DE FRONTERA
# ══════════════════════════════════════════════════════════════
from study3 import selection_runs, evaluation_runs, run_tag, hp_tag, grid, frontier_row

P3 = "E3 · "
S3 = cfg["study3"]
LOGS3, RERUN3 = P["logs_v3_dir"], P["results_dir"] / "logs_v3_energy_rerun"
sel_now = load_json(P["results_dir"] / "14_selection.json")
RUNS3 = {"select": selection_runs(S3), "eval": evaluation_runs(S3, sel_now)}


def tag3(k):
    """(variante, hp ya formateado, semilla) → nombre de la corrida."""
    return f"{k[0]}_hp{k[1]}_seed{k[2]}"


# ── 12. Logs ──────────────────────────────────────────────────
print("\n── 12. Estudio 3 · logs ──")
logs3, metas3, bad = {}, {}, []
for block, runs in RUNS3.items():
    for v, hp, sd in runs:
        tag = run_tag(v, hp, sd)
        f_csv, f_meta, f_npy = (LOGS3 / f"{tag}{x}" for x in (".csv", "_meta.json", "_test_ndcg.npy"))
        if not (f_csv.exists() and f_meta.exists()):
            bad.append(f"{tag}: faltan archivos")
            continue
        df, meta = pd.read_csv(f_csv), load_json(f_meta)
        probs = []
        if len(df) != E or not np.isfinite(df[BASE_COLS].values).all():
            probs.append("épocas incompletas o NaN")
        st3 = meta.get("study3", {})
        if (st3.get("variant"), hp_tag(st3.get("hp"))) != (v, hp_tag(hp)) or meta["seed"] != sd:
            probs.append("meta.json no coincide con el nombre")
        if meta["config"] != T:
            probs.append("config de entrenamiento distinta a config.yaml")
        if st3.get("l2_reg") != (0.0 if v in S3["no_l2"] else T["l2_reg"]):
            probs.append(f"l2_reg = {st3.get('l2_reg')}")
        if f_npy.exists() and not np.allclose(np.nanmean(np.load(f_npy), axis=1), df.test_ndcg.values, atol=1e-5):
            probs.append(".npy no coincide con test_ndcg")
        if probs:
            bad.append(f"{tag}: {'; '.join(probs)}")
        logs3[(v, hp_tag(hp), sd)], metas3[(v, hp_tag(hp), sd)] = df, meta
n3 = {b: len(r) for b, r in RUNS3.items()}
check(f"{P3}{n3['select']} corridas de selección y {n3['eval']} de evaluación, completas y coherentes con su meta",
      not bad and len(logs3) == sum(n3.values()), bad[:5] or f"{len(logs3)} corridas")

# ── 13. Entorno y energía ────────────────────────────────────
print("\n── 13. Estudio 3 · entorno y energía ──")
em3 = pd.read_csv(LOGS3 / "emissions.csv")
em3["end"] = pd.to_datetime(em3.timestamp)
em3["start"] = em3.end - pd.to_timedelta(em3.duration, unit="s")
missing, rowof = [], {}
for k, meta in metas3.items():
    hit = em3[(em3.project_name == tag3(k).replace("_seed", "_s")) &
              np.isclose(em3.energy_consumed, meta["energy_kwh_total"] or -1, rtol=1e-6)]
    if len(hit) == 1:
        rowof[k] = hit.index[0]
    else:
        missing.append(tag3(k))
check(f"{P3}Cada corrida tiene exactamente una fila de CodeCarbon que coincide en energía", not missing,
      missing[:5] or f"{len(rowof)} coincidencias")
used3 = em3.loc[list(rowof.values())].sort_values("start")
overl = int((used3.start.values[1:] < used3.end.values[:-1]).sum())
check(f"{P3}Las corridas no se solapan (un solo entrenamiento a la vez)", overl == 0, f"{overl} solapamientos")
pv3 = sorted(used3.python_version.astype(str).unique())
check(f"{P3}Todas las corridas usan el mismo Python", len(pv3) == 1, pv3)
ev_keys = [(v, hp_tag(hp), sd) for v, hp, sd in RUNS3["eval"]]
dur = em3.loc[[rowof[k] for k in ev_keys if k in rowof]].set_index(pd.Index([k for k in ev_keys if k in rowof]))
slow = [tag3(k) for k, r in dur.iterrows() if r.duration > 1.5 * dur.duration.median()]
rerun = [t for t in slow if (RERUN3 / f"{t}.csv").exists()]
check(f"{P3}Corridas de evaluación con duración anómala (reposo del equipo)", not slow,
      f"{slow}: métricas oficiales sin cambios; energía re-medida en {RERUN3.name}/ para {rerun}" if slow else "",
      level="DESVIACIÓN")
gaps = {}
for t in rerun:
    a3, b3 = pd.read_csv(LOGS3 / f"{t}.csv"), pd.read_csv(RERUN3 / f"{t}.csv")
    gaps[t] = float(np.abs(a3[BASE_COLS].values - b3[BASE_COLS].values).max())
if gaps:
    check(f"{P3}La re-medición de energía reproduce las métricas originales", all(g < 1e-4 for g in gaps.values()),
          {t: f"{g:.1e}" for t, g in gaps.items()} | ({"nota": "ReSN no es determinista en la GPU: dos corridas "
                                                        "de la misma semilla divergen desde la época 2"}
                                                       if any(g >= 1e-4 for g in gaps.values()) else {}),
          level="AVISO")

# ── 14. Recálculo ────────────────────────────────────────────
print("\n── 14. Estudio 3 · recálculo desde los logs ──")
B3 = S3["budget_epochs"]
SS = S3["selection_seeds"]
bpr3 = {sd: logs3[("bpr", "none", sd)] for sd in SS}
b2 = int(np.argmax(np.mean([bpr3[sd].val_ndcg.values for sd in SS], axis=0))) + 1
check(f"{P3}B2 se reproduce desde los logs de selección", b2 == sel_now["budget2_epochs"], f"{b2} vs {sel_now['budget2_epochs']}")
g_bpr = np.mean([bpr3[sd].val_gini.iloc[B3 - 1] for sd in SS])
chosen3 = {}
for v in S3["candidates"]:
    rows3 = []
    for hp in grid(S3, v):
        fr3 = [frontier_row(logs3[(v, hp_tag(hp), sd)], bpr3[sd], B3, "val") for sd in SS]
        rows3.append((hp, np.mean([f["rel"] for f in fr3]), np.mean([f["gini"] for f in fr3])))
    elig = [r for r in rows3 if r[2] < g_bpr]
    win = [r for r in elig if r[1] > 0]
    pick = max(win or elig, key=lambda r: (r[1], -r[2])) if elig else min(rows3, key=lambda r: r[2])
    chosen3[v] = pick[0]
same = all(hp_tag(chosen3[v]) == hp_tag(sel_now["chosen"][v]) for v in chosen3)
check(f"{P3}La selección se reproduce desde los logs (solo validación, semillas {SS[0]}–{SS[-1]})", same,
      {v: (hp_tag(chosen3[v]), hp_tag(sel_now["chosen"][v])) for v in chosen3})
t3 = load_json(P["results_dir"] / "15_tests.json")
bad = []
for v in S3["candidates"]:
    d3 = np.mean([logs3[(v, hp_tag(sel_now["chosen"][v]), sd)].test_gini.iloc[B3 - 1]
                  - logs3[("bpr", "none", sd)].test_gini.iloc[B3 - 1] for sd in S3["evaluation_seeds"]])
    if not np.isclose(d3, t3["B"]["H8"][v]["mean_diff"]):
        bad.append(v)
check(f"{P3}H8 de 15_tests.json sale de los logs de evaluación", not bad, bad or "")
gap = max(float(np.abs(logs[("mf", sd)][BASE_COLS].values - logs3[("bpr", "none", sd)][BASE_COLS].values).max())
          for sd in SS if ("mf", sd) in logs)
check(f"{P3}bpr reproduce las curvas del Estudio 1 en las semillas compartidas", gap < 1e-4, f"diferencia máxima {gap:.1e}",
      level="AVISO")

# ── 15. Sin fugas ────────────────────────────────────────────
print("\n── 15. Estudio 3 · sin fugas del conjunto de prueba ──")
leak3 = [f for f in ("14_study3_select.py", "study3.py") if "test_" in (ROOT / f).read_text()]
check(f"{P3}La selección no nombra ninguna columna test_*", not leak3, leak3 or "14_study3_select.py y study3.py solo usan val_*")

# ── 16. Anexo y selección fijados antes de evaluar ──────────
print("\n── 16. Estudio 3 · anexo de preregistro ──")
ev_rows = em3.loc[[rowof[k] for k in ev_keys if k in rowof]]
sel_rows = em3.loc[[rowof[(v, hp_tag(hp), sd)] for v, hp, sd in RUNS3["select"] if (v, hp_tag(hp), sd) in rowof]]
first_eval3, first_sel3 = ev_rows.start.min(), sel_rows.start.min()
print(f"        primera corrida de selección: {first_sel3} · primera de evaluación: {first_eval3}")
prereg("PREREGISTRO_ANEXO_ESTUDIO3.md", first_sel3, "la primera corrida de selección")
reg_sel = last_before("results/14_selection.json", first_eval3)
if reg_sel is None:
    check(f"{P3}14_selection.json commiteado antes de las semillas 30–39", False, "no estaba en git", level="FALLA")
else:
    old3 = yaml.safe_load(git("show", f"{reg_sel[0]}:results/14_selection.json"))
    keys = ("chosen", "budget_epochs", "budget2_epochs")
    check(f"{P3}La selección usada es la commiteada antes de las semillas 30–39",
          all(old3[k] == sel_now[k] for k in keys), f"{reg_sel[0]} el {reg_sel[1]} · primera evaluación {first_eval3}")
code3 = ["models.py", "study3.py", "14_study3_select.py", "15_study3_evaluate.py", "common.py"]
moved3 = [f for f in code3 if (c := last_before(f, first_eval3)) is None or git("diff", "--stat", c[0], "--", f)]
check(f"{P3}Modelos, selección y pruebas sin cambios desde antes de las semillas 30–39", not moved3, moved3 or "")
later3 = git("log", "--format=%h %ad %s", "--date=format-local:%Y-%m-%dT%H:%M:%S",
             f"--since={first_eval3.isoformat()}", "--", "03_train_log.py")
check(f"{P3}Cambios de 03_train_log.py después de empezar la evaluación (solo opciones nuevas; revisar)", not later3,
      later3 or "", level="AVISO")

# ══════════════════════════════════════════════════════════════
#  ESTUDIO 4 · RÉPLICA EN KUAIRAND-PURE
# ══════════════════════════════════════════════════════════════
from scipy import stats as _stats

P4 = "E4 · "
S4 = cfg["study4"]
LOGS4, SEEDS4 = ROOT / S4["logs_dir"], S4["evaluation_seeds"]
rep4 = load_json(P["results_dir"] / "18_data_report.json")
t4 = load_json(P["results_dir"] / "20_tests.json")

# ── 17. Datos ─────────────────────────────────────────────────
print("\n── 17. Estudio 4 · datos ──")
check(f"{P4}md5 del archivo descargado = el publicado en Zenodo", rep4["md5"]["observed"] == S4["archive_md5"],
      rep4["md5"]["observed"])
arch4 = ROOT / S4["raw_dir"] / S4["archive"]
if arch4.exists():
    import hashlib
    check(f"{P4}El archivo local sigue teniendo ese md5", hashlib.md5(arch4.read_bytes()).hexdigest() == S4["archive_md5"])
n_test4 = rep4["sizes"]["test_users_in_random_log"]
no_rows4 = rep4["checks"]["test_users_without_any_train_interaction"]
check(f"{P4}Usuarios de prueba sin ninguna interacción de entrenamiento ≤ {S4['max_excluded_test_users']:.0%} (enmienda 1)",
      no_rows4 <= S4["max_excluded_test_users"] * n_test4, f"{no_rows4} de {n_test4}")
d4 = np.load(ROOT / S4["processed_dir"] / "dataset.npz")
sz = rep4["sizes"]
same4 = (len(d4["train_u"]) == sz["train_pos"] and len(d4["val_u"]) == sz["val_pos"]
         and len(d4["test_users"]) == sz["test_users_with_history"] and len(d4["test_ndcg_users"]) == sz["test_users_with_positive"]
         and int(d4["test_pos"].sum()) == sz["test_positive_pairs"])
check(f"{P4}dataset.npz coincide con el informe de datos", same4,
      f"positivo {rep4['positive']['used']} · Gini sobre {sz['test_users_with_history']} usuarios · NDCG sobre {sz['test_users_with_positive']}")
tr_pairs = set(zip(d4["train_u"], d4["train_i"]))
check(f"{P4}Ningún par de entrenamiento está entre los candidatos de prueba",
      not any((u, i) in tr_pairs for u, i in zip(d4["test_u"], d4["test_i"])))

# ── 18. Logs ──────────────────────────────────────────────────
print("\n── 18. Estudio 4 · logs ──")
logs4, metas4, bad = {}, {}, []
cols4 = ["loss", "val_ndcg", "val_gini", "test_ndcg", "test_gini", "test_coverage", "spectral_ratio"]
for sd in SEEDS4:
    f_csv, f_meta = LOGS4 / f"mf_seed{sd}.csv", LOGS4 / f"mf_seed{sd}_meta.json"
    if not (f_csv.exists() and f_meta.exists()):
        bad.append(f"semilla {sd}: faltan archivos"); continue
    df, meta = pd.read_csv(f_csv), load_json(f_meta)
    if len(df) != E or not np.isfinite(df[cols4].values).all():
        bad.append(f"semilla {sd}: épocas incompletas o NaN")
    if meta["config"] != T or meta["seed"] != sd or meta.get("positive_used") != rep4["positive"]["used"]:
        bad.append(f"semilla {sd}: meta.json no coincide")
    f_npy = LOGS4 / f"mf_seed{sd}_test_ndcg.npy"
    if f_npy.exists() and not np.allclose(np.load(f_npy).mean(axis=1), df.test_ndcg.values, atol=1e-5):
        bad.append(f"semilla {sd}: .npy no coincide con test_ndcg")
    logs4[sd], metas4[sd] = df, meta
check(f"{P4}{len(SEEDS4)} corridas completas y coherentes con su meta", not bad and len(logs4) == len(SEEDS4), bad or f"{len(logs4)} corridas")
pil = ROOT / "results/timing_v4" / f"mf_seed{S4['pilot_seed']}.csv"
if pil.exists():
    check(f"{P4}La semilla piloto no guardó ninguna métrica de prueba",
          not [c for c in pd.read_csv(pil).columns if c.startswith("test_")])

# ── 19. Entorno y energía ────────────────────────────────────
print("\n── 19. Estudio 4 · entorno y energía ──")
em4 = pd.read_csv(LOGS4 / "emissions.csv")
em4["end"] = pd.to_datetime(em4.timestamp)
em4["start"] = em4.end - pd.to_timedelta(em4.duration, unit="s")
rows4, miss4 = {}, []
for sd, meta in metas4.items():
    hit = em4[(em4.project_name == f"kr_mf_s{sd}") & np.isclose(em4.energy_consumed, meta["energy_kwh_total"] or -1, rtol=1e-6)]
    (rows4.__setitem__(sd, hit.index[0]) if len(hit) == 1 else miss4.append(sd))
check(f"{P4}Cada corrida tiene exactamente una fila de CodeCarbon que coincide en energía", not miss4, miss4 or f"{len(rows4)} coincidencias")
u4 = em4.loc[list(rows4.values())].sort_values("start")
check(f"{P4}Las corridas no se solapan y usan el mismo Python",
      int((u4.start.values[1:] < u4.end.values[:-1]).sum()) == 0 and u4.python_version.astype(str).nunique() == 1,
      sorted(u4.python_version.astype(str).unique()))
slow4 = u4[u4.duration > 1.5 * u4.duration.median()].project_name.tolist()
check(f"{P4}Ninguna corrida con duración anómala (reposo)", not slow4, slow4 or f"mediana {u4.duration.median():.0f} s",
      level="DESVIACIÓN")
first_eval4 = u4.start.min()

# ── 20. Recálculo ────────────────────────────────────────────
print("\n── 20. Estudio 4 · recálculo desde los logs ──")
rho4, d11 = [], []
for sd, df in logs4.items():
    ps = int(np.argmax(df.val_gini.values))
    rho4.append(_stats.spearmanr(df.epoch.values[ps:], df.test_gini.values[ps:])[0])
    _, used = rule_patience(df.val_ndcg.values, S["patience"])
    d11.append(df.test_gini.iloc[used - 1] - df.test_gini.iloc[-1])
check(f"{P4}H10 (ρ por semilla) y H11 (Gini Patience − Full) se reproducen desde los logs",
      np.isclose(np.median(rho4), t4["H10"]["rho_median"]) and np.isclose(np.mean(d11), t4["H11"]["mean_diff_patience_minus_full"]),
      f"mediana ρ = {np.median(rho4):+.4f} · ΔGini = {np.mean(d11):+.4f}")

# ── 21. Anexo ─────────────────────────────────────────────────
print("\n── 21. Estudio 4 · anexo de preregistro ──")
if arch4.exists():
    downloaded = pd.Timestamp.fromtimestamp(arch4.stat().st_mtime)      # hora local de la descarga
    first4 = commits("PREREGISTRO_ANEXO_ESTUDIO4.md")
    check(f"{P4}Anexo commiteado antes de descargar KuaiRand-Pure", bool(first4) and first4[0][1] < downloaded,
          f"{first4[0][0]} el {first4[0][1]} · descarga {downloaded}" if first4 else "no está en git")
prereg("PREREGISTRO_ANEXO_ESTUDIO4.md", first_eval4, "las semillas 40–49 (versión con la enmienda 1)")
code4 = ["18_prepare_kuairand.py", "19_train_kuairand.py", "20_study4_evaluate.py", "study4.py", "models.py", "common.py"]
moved4 = [f for f in code4 if (c := last_before(f, first_eval4)) is None or git("diff", "--stat", c[0], "--", f)]
check(f"{P4}Código de datos, entrenamiento y pruebas sin cambios desde antes de las semillas 40–49", not moved4, moved4 or "")

# ══════════════════════════════════════════════════════════════
#  ESTUDIO 5 · FAER-S
# ══════════════════════════════════════════════════════════════
P5, S5 = "E5 · ", cfg["study5"]
LOGS5, SEEDS5 = P["logs_v5_dir"], S5["evaluation_seeds"]
f_t5 = P["results_dir"] / "22_tests.json"
if not f_t5.exists():
    print("\n── 22-24. Estudio 5 ──")
    check(f"{P5}Resultados del Estudio 5", False, "aún no hay 22_tests.json", level="AVISO")
else:
    from faer_s import faer_s
    t5 = load_json(f_t5)
    # ── 22. Logs y energía ───────────────────────────────────
    print("\n── 22. Estudio 5 · logs y energía ──")
    logs5, metas5 = check_logs(LOGS5, S5["models"], SEEDS5, BASE_COLS, P5)
    when5 = check_energy(LOGS5, metas5, P5)
    first_eval5 = min(w[0] for w in when5.values()) if when5 else None
    stray = sorted(f.name for f in LOGS5.glob("*_seed*.csv")
                   if int(f.stem.split("seed")[1]) not in SEEDS5)
    check(f"{P5}logs_v5/ solo tiene semillas 50–59", not stray, stray or "")

    # ── 23. Recálculo ────────────────────────────────────────
    print("\n── 23. Estudio 5 · recálculo desde los logs ──")
    dg, same = [], []
    for (m, sd), df in logs5.items():
        r = faer_s(df, S["patience"], S5["ndcg_floor"], S5["weights"]["accuracy"], S5["weights"]["fairness"])
        dg.append(df.test_gini.iloc[r["faer_s_epoch"] - 1] - df.test_gini.iloc[r["patience_epoch"] - 1])
        same.append(r["faer_s_epoch"] <= r["stop_epoch"])
    check(f"{P5}H12 (ΔGini FAER-S − Patience) se reproduce desde los logs",
          bool(dg) and np.isclose(np.mean(dg), t5["H12"]["mean_diff"]), f"ΔGini = {np.mean(dg) if dg else np.nan:+.5f}")
    check(f"{P5}FAER-S nunca usa épocas que Patience no entrenó (misma energía)", all(same))
    _, leak5, absent5 = no_test_leak("faer_s.py", ["rule_patience", "select_checkpoint", "faer_s"])
    check(f"{P5}La regla FAER-S no lee métricas de prueba", not leak5 and not absent5, leak5 or absent5 or "")

    # ── 24. Anexo ────────────────────────────────────────────
    print("\n── 24. Estudio 5 · anexo de preregistro ──")
    prereg("PREREGISTRO_ANEXO_ESTUDIO5.md", first_eval5, "las semillas 50–59")
    code5 = ["faer_s.py", "03_train_log.py", "models.py", "common.py"]
    moved5 = [f for f in code5 if (c := last_before(f, first_eval5)) is None or git("diff", "--stat", c[0], "--", f)]
    check(f"{P5}Regla y entrenamiento sin cambios desde antes de las semillas 50–59", not moved5, moved5 or "")
    cfg_reg = last_before("config.yaml", first_eval5)
    if cfg_reg:
        old5 = yaml.safe_load(git("show", f"{cfg_reg[0]}:config.yaml") or "{}").get("study5")
        check(f"{P5}Bloque study5 de config.yaml igual al registrado", old5 == S5, cfg_reg[0])

# ══════════════════════════════════════════════════════════════
#  ESTUDIO 6 · acoplamiento carbono–equidad
# ══════════════════════════════════════════════════════════════
P6, S6 = "E6 · ", cfg["study6"]
f_t6 = P["results_dir"] / "23_tests.json"
print("\n── 25. Estudio 6 · intensidades y anexo ──")
src099 = (ROOT / "099_country_carbon.py").read_text()
a099 = src099.index("{", src099.index("CI_G = {"))
ci099 = {iso: g for iso, g in ast.literal_eval(src099[a099: src099.index("}", a099) + 1]).values()}
check(f"{P6}Intensidades de config.yaml = las de 099_country_carbon.py", ci099 == S6["carbon_intensity_g_per_kwh"])
if not f_t6.exists():
    check(f"{P6}Resultados del Estudio 6", False, "aún no hay 23_tests.json", level="AVISO")
else:
    t6 = load_json(f_t6)
    out6 = (ROOT / "results/23_per_seed_country.csv")
    first_read6 = pd.Timestamp.fromtimestamp(out6.stat().st_mtime) if out6.exists() else None
    reg6 = last_before("PREREGISTRO_ANEXO_ESTUDIO6.md", first_read6)
    check(f"{P6}Anexo commiteado antes de los resultados por país (23_per_seed_country.csv)", reg6 is not None,
          f"{reg6[0]} el {reg6[1]} · resultados {first_read6}" if reg6 else "")
    if reg6:
        old6 = yaml.safe_load(git("show", f"{reg6[0]}:config.yaml") or "{}").get("study6")
        check(f"{P6}Bloque study6 de config.yaml igual al registrado", old6 == S6, reg6[0])
        moved6 = [f for f in ["23_study6_country.py"] if git("diff", "--stat", reg6[0], "--", f)]
        check(f"{P6}23_study6_country.py sin cambios desde el anexo", not moved6, moved6 or "")

    # ── 26. Recálculo de H14 desde los logs (conjunto principal) ──
    print("\n── 26. Estudio 6 · recálculo ──")
    pr = S6["primary"]
    rhos = []
    for sd in pr["seeds"]:
        df = pd.read_csv(ROOT / pr["logs"] / f"{pr['model']}_seed{sd}.csv")
        st = []
        for iso, g in S6["carbon_intensity_g_per_kwh"].items():
            kg = df.cum_energy_kwh.values * g / 1000.0
            aer = np.full(len(df), np.inf)
            aer[1:] = np.diff(df.val_ndcg.values) / np.maximum(np.diff(kg), 1e-18)
            run, stop = 0, len(df)
            for e in range(1, len(aer)):
                run = run + 1 if aer[e] < S6["ges"]["threshold"] else 0
                if run > S6["ges"]["tolerance"]:
                    stop = e + 1
                    break
            st.append((g, stop))
        if len({s for _, s in st}) > 1:
            rhos.append(_stats.spearmanr(*zip(*st))[0])
    med = float(np.median(rhos)) if rhos else np.nan
    check(f"{P6}H14 (mediana de ρ(CI, parada de GES)) se reproduce desde los logs",
          (not rhos and t6["primary_kuairec"]["H14"]["n_evaluable"] == 0) or np.isclose(med, t6["primary_kuairec"]["H14"]["median"]),
          f"mediana ρ = {med:+.3f} sobre {len(rhos)} semillas evaluables")

dirty = git("status", "--porcelain")
print("\n── Repositorio ──")
check("Repositorio sin cambios sin commitear", not dirty, dirty or "", level="AVISO")

save_json(out, P["results_dir"] / "08_audit.json")
n = pd.Series([o["status"] for o in out]).value_counts().to_dict()
print(f"\nResumen: {n}  → results/08_audit.json")
