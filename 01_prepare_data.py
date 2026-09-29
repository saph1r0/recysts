"""
01_prepare_data.py · FASES 1 y 2 · datos y protocolo.

ENTRA : big_matrix.csv y small_matrix.csv (KuaiRec, Gao et al. 2022)
SALE  : data/processed/dataset.npz  (train / val / test + popularidad)
        results/01_data_report.json (todas las comprobaciones)

Protocolo:
  · positivo = watch_ratio > 2 (definición de los autores de KuaiRec)
  · entrenar con big_matrix, probar con small_matrix (casi 100% observada)
  · validación = último 10% (por tiempo) de los positivos de cada usuario del train
  · popular = 20% superior de videos por exposición en big_matrix (como LHRL)
"""
import numpy as np
import pandas as pd

from common import load_config, save_json, ndcg_recall_at_k

cfg = load_config()
P, D = cfg["paths"], cfg["data"]
K = cfg["training"]["k"]
report = {"checks": {}}

# ── Fase 1 · cargar ───────────────────────────────────────────
cols = ["user_id", "video_id", "timestamp", "watch_ratio"]
big = pd.read_csv(P["raw_dir"] / "big_matrix.csv", usecols=cols)
small = pd.read_csv(P["raw_dir"] / "small_matrix.csv", usecols=cols)
report["rows"] = {"big": len(big), "small": len(small)}
print(f"big_matrix: {len(big):,} filas | small_matrix: {len(small):,} filas")
if len(big) != 12_530_806 or len(small) != 4_676_570:
    print("  AVISO: no coincide con la Tabla 1 de Gao et al. (12,530,806 / 4,676,570). "
          "Normal si usas datos sintéticos; si son los reales, revisa la descarga.")

# ── Fase 2 · binarizar ────────────────────────────────────────
thr = D["positive_watch_ratio"]
big_pos = big[big.watch_ratio > thr].copy()
small_pos = small[small.watch_ratio > thr].copy()
report["positive_rate"] = {"big": float((big.watch_ratio > thr).mean()),
                           "small": float((small.watch_ratio > thr).mean())}

# índices compactos (los ids de small están contenidos en big)
users = np.union1d(big.user_id.unique(), small.user_id.unique())
items = np.union1d(big.video_id.unique(), small.video_id.unique())
u_map = {u: k for k, u in enumerate(users)}
i_map = {i: k for k, i in enumerate(items)}
for df in (big, small, big_pos, small_pos):
    df["u"] = df.user_id.map(u_map)
    df["i"] = df.video_id.map(i_map)
n_users, n_items = len(users), len(items)

# ── validación temporal por usuario ───────────────────────────
big_pos["timestamp"] = big_pos["timestamp"].fillna(-np.inf)   # sin fecha => pasado
big_pos = big_pos.sort_values(["u", "timestamp"])
rank_from_end = big_pos.groupby("u").cumcount(ascending=False)
n_pos = big_pos.groupby("u")["i"].transform("size")
n_val = np.floor(n_pos * D["val_fraction"]).astype(int)
is_val = (rank_from_end < n_val) & (n_pos >= 2)
train, val = big_pos[~is_val], big_pos[is_val]

# fecha de referencia para la fase del ciclo de vida = donde empieza la validación
val_ts = val.loc[np.isfinite(val.timestamp), "timestamp"]
reference_ts = float(val_ts.quantile(0.05)) if len(val_ts) else float(train.timestamp.max())
reference_date = pd.to_datetime(reference_ts, unit="s").strftime("%Y-%m-%d")
report["reference_date"] = reference_date

# ── prueba: small matrix ──────────────────────────────────────
test_items = np.sort(small.i.unique())                   # catálogo de prueba (3,327 en real)
test_users = np.sort(small.u.unique())                   # 1,411 en real

# ── popularidad por exposición en big_matrix ─────────────────
exposure = np.bincount(big.i, minlength=n_items).astype(float)       # veces mostrado
pos_count = np.bincount(train.i, minlength=n_items).astype(float)    # veces que gustó (train)
popularity = pos_count if D.get("popularity_by", "positives") == "positives" else exposure
cut = np.quantile(popularity, 1 - D["popular_top_fraction"])
longtail = popularity < cut
pop_norm = popularity / popularity.max()
report["popularity_by"] = D.get("popularity_by", "positives")
report["spearman_exposure_vs_positives"] = float(pd.Series(exposure).corr(pd.Series(pos_count), method="spearman"))

# ── comprobaciones (si alguna falla, el script se detiene) ────
train_pairs = set(zip(train.u, train.i))
overlap = sum((u, i) in train_pairs for u, i in zip(small.u, small.i))
report["checks"]["train_test_overlap_pairs"] = int(overlap)
assert overlap == 0, "Hay pares usuario-video repetidos entre train y test"

users_with_train = set(train.u)
missing = [u for u in test_users if u not in users_with_train]
report["checks"]["test_users_without_train"] = len(missing)
report["checks"]["test_users_excluded"] = [int(users[u]) for u in missing]   # user_id original
assert len(missing) <= 0.01 * len(test_users), \
    f"{len(missing)} usuarios de prueba sin positivos en train (>1%): revisar el protocolo"
if missing:
    print(f"  Se excluyen {len(missing)} usuario(s) de prueba sin positivos en el train "
          f"(user_id={report['checks']['test_users_excluded']}); queda registrado en el reporte.")
    test_users = np.array([u for u in test_users if u in users_with_train])
    small_pos = small_pos[small_pos.u.isin(test_users)]

report["sizes"] = {"n_users": n_users, "n_items": n_items,
                   "train_pos": len(train), "val_pos": len(val),
                   "test_users": len(test_users), "test_items": len(test_items),
                   "test_pos": len(small_pos),
                   "longtail_share_of_items": float(longtail.mean())}

# ── baselines de cordura sobre la prueba ─────────────────────
pos_by_user = small_pos.groupby("u")["i"].apply(set)
col_of = {it: c for c, it in enumerate(test_items)}
truth = [{col_of[i] for i in pos_by_user.get(u, set())} for u in test_users]
rng = np.random.default_rng(0)
pop_rank = np.argsort(-popularity[test_items])[:K]
top_pop = np.tile(pop_rank, (len(test_users), 1))
top_rand = np.stack([rng.choice(len(test_items), K, replace=False) for _ in test_users])
nd_pop, _ = ndcg_recall_at_k(top_pop, truth, K)
nd_rand, _ = ndcg_recall_at_k(top_rand, truth, K)
report["sanity"] = {"ndcg_popularity": float(np.nanmean(nd_pop)),
                    "ndcg_random": float(np.nanmean(nd_rand))}
if report["sanity"]["ndcg_popularity"] <= report["sanity"]["ndcg_random"]:
    print("  AVISO: Popularidad no supera a Aleatorio; revisa la definición de positivo.")

np.savez_compressed(
    P["processed_dir"] / "dataset.npz",
    train_u=train.u.values, train_i=train.i.values,
    val_u=val.u.values, val_i=val.i.values,
    test_u=small_pos.u.values, test_i=small_pos.i.values,
    test_users=test_users, test_items=test_items,
    exposure=exposure, pos_count=pos_count, popularity=popularity,
    longtail=longtail, pop_norm=pop_norm,
    n_users=n_users, n_items=n_items, reference_ts=reference_ts,
    train_ts=train.timestamp.values,
)
pd.DataFrame({"video_id": items, "i": np.arange(n_items)}).to_csv(
    P["processed_dir"] / "item_map.csv", index=False)
save_json(report, P["results_dir"] / "01_data_report.json")
print(f"OK · train={len(train):,} val={len(val):,} test_pos={len(small_pos):,} "
      f"| NDCG@{K} pop={report['sanity']['ndcg_popularity']:.4f} "
      f"rand={report['sanity']['ndcg_random']:.4f} | fecha ref={reference_date}")
