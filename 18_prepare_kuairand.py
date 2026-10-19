"""
18_prepare_kuairand.py · Estudio 4 · datos de KuaiRand-Pure (PREREGISTRO_ANEXO_ESTUDIO4.md, sección 2).

ENTRA : {study4.raw_dir}/KuaiRand-Pure.tar.gz   (se comprueba el md5 ANTES de todo)
        {study4.raw_dir}/**/log_standard_*_pure.csv, log_random_*_pure.csv   (ya extraídos)
SALE  : {study4.processed_dir}/dataset.npz
        results/18_data_report.json   conteos, md5 y qué positivo se usó

  · entrenamiento y validación: bitácoras normales, solo is_rand = 0
  · prueba: bitácora aleatoria
  · positivo: play_time_ms / duration_ms > 2; si en la prueba queda < 1 positivo por usuario de
    prueba (usuarios con historial, antes de otras exclusiones), TODO el estudio usa long_view = 1
  · validación: último 10% temporal de los positivos de cada usuario
  · usuarios de prueba sin NINGUNA interacción de entrenamiento: si son > 1%, se detiene (enmienda 1)
  · usuarios de prueba sin positivos de entrenamiento: fuera de todas las métricas, sin tope (enmienda 1)
  · usuarios sin positivos en la prueba: fuera SOLO del NDCG (Gini y cobertura usan a todos)
  · pares de prueba que están entre los positivos de entrenamiento: fuera de la prueba

Uso:  python 18_prepare_kuairand.py
"""
import hashlib
import sys

import numpy as np
import pandas as pd

from common import ROOT, load_config, save_json

cfg = load_config()
P, D, S4 = cfg["paths"], cfg["data"], cfg["study4"]
RAW, OUT = ROOT / S4["raw_dir"], ROOT / S4["processed_dir"]
OUT.mkdir(parents=True, exist_ok=True)
report = {"checks": {}}

# ── 0. integridad: md5 antes de leer nada ─────────────────────
arch = RAW / S4["archive"]
if not arch.exists():
    sys.exit(f"Falta {arch}. Descárgalo de {S4['archive_url']}")
h = hashlib.md5()
with open(arch, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
report["md5"] = {"expected": S4["archive_md5"], "observed": h.hexdigest()}
if h.hexdigest() != S4["archive_md5"]:
    save_json(report, P["results_dir"] / "18_data_report.json")
    sys.exit(f"md5 distinto: {h.hexdigest()} ≠ {S4['archive_md5']}. El estudio no sigue (anexo, sección 2).")
print(f"md5 OK: {h.hexdigest()}")


def find(pattern):
    hits = sorted(RAW.rglob(pattern))
    if not hits:
        sys.exit(f"No encuentro {pattern} dentro de {RAW} (¿falta extraer el .tar.gz?)")
    return hits


COLS = ["user_id", "video_id", "time_ms", "play_time_ms", "duration_ms", "long_view", "is_rand"]
std_files, rnd_files = find("log_standard_*_pure.csv"), find("log_random_*_pure.csv")
std = pd.concat([pd.read_csv(f, usecols=COLS) for f in std_files], ignore_index=True)
rnd = pd.concat([pd.read_csv(f, usecols=COLS) for f in rnd_files], ignore_index=True)
report["files"] = {f.name: int(len(pd.read_csv(f, usecols=["user_id"]))) for f in std_files + rnd_files}
report["rows"] = {"standard": int(len(std)), "random": int(len(rnd))}

# limpieza (anexo, sección 2)
report["checks"]["standard_rows_is_rand_1_dropped"] = int((std.is_rand != 0).sum())
std = std[std.is_rand == 0]
report["checks"]["random_rows_is_rand_not_1"] = int((rnd.is_rand != 1).sum())
for name, df in (("standard", std), ("random", rnd)):
    report["checks"][f"{name}_rows_duration_le_0_dropped"] = int((df.duration_ms <= 0).sum())
std, rnd = std[std.duration_ms > 0].copy(), rnd[rnd.duration_ms > 0].copy()

users = np.union1d(std.user_id.unique(), rnd.user_id.unique())
items = np.union1d(std.video_id.unique(), rnd.video_id.unique())
u_map, i_map = {u: k for k, u in enumerate(users)}, {i: k for k, i in enumerate(items)}
for df in (std, rnd):
    df["u"], df["i"] = df.user_id.map(u_map), df.video_id.map(i_map)
n_users, n_items = len(users), len(items)


def positive(df, kind):
    return (df.play_time_ms / df.duration_ms > S4["positive_watch_ratio"]) if kind == "ratio" else (df.long_view == 1)


def build(kind):
    """Todo el estudio con una definición de positivo. Un par es positivo si alguna fila lo es."""
    sp = std[positive(std, kind)]
    pairs = sp.groupby(["u", "i"], as_index=False).time_ms.min().sort_values(["u", "time_ms"])
    rank_from_end = pairs.groupby("u").cumcount(ascending=False)
    n_pos = pairs.groupby("u")["i"].transform("size")
    is_val = (rank_from_end < np.floor(n_pos * D["val_fraction"]).astype(int)) & (n_pos >= 2)
    train, val = pairs[~is_val], pairs[is_val]
    train_pairs = set(zip(train.u, train.i))
    # prueba: un par por (usuario, video) mostrado al azar; positivo si alguna fila lo es
    r = rnd.assign(pos=positive(rnd, kind)).groupby(["u", "i"], as_index=False).pos.max()
    in_train = np.fromiter(((u, i) in train_pairs for u, i in zip(r.u, r.i)), bool, len(r))
    r = r[~in_train]
    hist = set(train.u)
    r_hist = r[r.u.isin(hist)]
    test_users_all = np.sort(rnd.u.unique())
    users_hist = np.array([u for u in test_users_all if u in hist])
    mean_pos = float(r_hist.groupby("u").pos.sum().reindex(users_hist, fill_value=0).mean()) if len(users_hist) else 0.0
    return {"train": train, "val": val, "test": r_hist, "test_users_all": test_users_all,
            "users_hist": users_hist, "mean_test_pos": mean_pos, "test_pairs_in_train_removed": int(in_train.sum()),
            "pos_rate_standard": float(positive(std, kind).mean()), "pos_rate_random": float(positive(rnd, kind).mean())}


main = build("ratio")
report["positive"] = {"primary": f"play_time_ms / duration_ms > {S4['positive_watch_ratio']}",
                      "primary_mean_test_pos_per_user": main["mean_test_pos"],
                      "threshold": S4["min_mean_test_pos_per_user"]}
if main["mean_test_pos"] < S4["min_mean_test_pos_per_user"]:
    kind, B = "long_view", build("long_view")
    report["positive"]["used"] = "long_view"
    report["positive"]["reason"] = (f"con el principal hay {main['mean_test_pos']:.3f} positivos por usuario de "
                                    f"prueba (< {S4['min_mean_test_pos_per_user']}): se aplica el respaldo")
else:
    kind, B = "ratio", main
    report["positive"]["used"] = "ratio"
    report["positive"]["reason"] = f"con el principal hay {main['mean_test_pos']:.3f} positivos por usuario de prueba"

# ── exclusiones (anexo, sección 2) ────────────────────────────
# enmienda 1: el tope del 1% se aplica a quien no tiene NINGUNA interacción de entrenamiento (detecta errores)
no_rows = int((~np.isin(B["test_users_all"], std.u.unique())).sum())
missing = len(B["test_users_all"]) - len(B["users_hist"])
report["checks"]["test_users_without_any_train_interaction"] = no_rows
report["checks"]["test_users_without_train_positives_excluded"] = int(missing)
if no_rows > S4["max_excluded_test_users"] * len(B["test_users_all"]):
    save_json(report, P["results_dir"] / "18_data_report.json")
    sys.exit(f"{no_rows} de {len(B['test_users_all'])} usuarios de prueba no tienen ninguna interacción de "
             f"entrenamiento (> {S4['max_excluded_test_users']:.0%}): el anexo dice que el estudio se detiene aquí.")
test = B["test"]
users_with_pos = np.sort(test.loc[test.pos, "u"].unique())
ndcg_ok = len(users_with_pos) >= S4["ndcg_min_users"]

# ── popularidad y salida ──────────────────────────────────────
train, val = B["train"], B["val"]
pos_count = np.bincount(train.i, minlength=n_items).astype(float)
longtail = pos_count < np.quantile(pos_count, 1 - D["popular_top_fraction"])
overlap = len(set(zip(train.u, train.i)) & set(zip(test.u, test.i)))
assert overlap == 0, "Hay pares de entrenamiento en la prueba"

np.savez_compressed(
    OUT / "dataset.npz", n_users=n_users, n_items=n_items,
    train_u=train.u.values, train_i=train.i.values, train_ts=train.time_ms.values / 1000.0,
    val_u=val.u.values, val_i=val.i.values,
    test_users=B["users_hist"],                                   # Gini y cobertura: todos con historial
    test_ndcg_users=users_with_pos,                               # NDCG: solo los que tienen positivos
    test_u=test.u.values, test_i=test.i.values, test_pos=test.pos.values.astype(bool),   # candidatos aleatorios
    pos_count=pos_count, popularity=pos_count, longtail=longtail, pop_norm=pos_count / max(pos_count.max(), 1))

n_hist = len(B["users_hist"])
report["sizes"] = {"n_users": n_users, "n_items": n_items, "train_pos": int(len(train)), "val_pos": int(len(val)),
                   "test_users_in_random_log": int(len(B["test_users_all"])),
                   "test_users_with_history": int(n_hist),
                   "test_users_with_positive": int(len(users_with_pos)),
                   "test_candidate_pairs": int(len(test)), "test_positive_pairs": int(test.pos.sum()),
                   "test_positives_per_user_with_history": float(test.pos.sum() / n_hist) if n_hist else 0.0,
                   "test_candidates_per_user_with_history": float(len(test) / n_hist) if n_hist else 0.0,
                   "longtail_share_of_items": float(longtail.mean())}
report["positive_rate"] = {"standard": B["pos_rate_standard"], "random": B["pos_rate_random"]}
report["checks"]["test_pairs_in_train_removed"] = B["test_pairs_in_train_removed"]
report["checks"]["train_test_overlap_pairs"] = int(overlap)
report["ndcg"] = {"floor_users": S4["ndcg_min_users"], "users_with_positive": int(len(users_with_pos)),
                  "test_ndcg_confirmatory": bool(ndcg_ok),
                  "note": "" if ndcg_ok else "menos de 500 usuarios con positivos: NDCG de prueba solo descriptivo"}
save_json(report, P["results_dir"] / "18_data_report.json")

print(f"Positivo usado: {report['positive']['used']} · {report['positive']['reason']}")
for k, v in report["sizes"].items():
    print(f"  {k}: {v:,.3f}" if isinstance(v, float) else f"  {k}: {v:,}")
print(f"  tasa de positivos: normal={B['pos_rate_standard']:.4f} aleatoria={B['pos_rate_random']:.4f}")
print(f"  usuarios de prueba sin ninguna interacción de entrenamiento: {no_rows} (tope "
      f"{S4['max_excluded_test_users']:.0%} = {S4['max_excluded_test_users'] * len(B['test_users_all']):.0f})")
print(f"  usuarios de prueba sin positivos de entrenamiento, excluidos de todas las métricas: {missing}")
print(f"  NDCG de prueba {'confirmatorio' if ndcg_ok else 'SOLO DESCRIPTIVO (piso de 500 no alcanzado)'}")
print("→ results/18_data_report.json")
