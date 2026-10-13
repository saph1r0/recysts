"""
14_study3_select.py · Estudio 3 · selección de hiperparámetros y presupuesto secundario.

ENTRA : results/logs_v3/{variante}_hp{valor}_seed{s}.csv   (solo semillas de selección)
SALE  : results/14_selection.json   B, B2 y el valor elegido de cada método

Regla (anexo, sección 6). Solo se leen columnas de VALIDACIÓN y solo las semillas de selección:
  1. Para cada valor de la grilla y cada semilla: r = (NDCG del método en la época B − NDCG de bpr
     cuando bpr alcanza el mismo Gini) / ese NDCG de bpr. Es la frontera de bpr en validación.
  2. Elegibles: valores con Gini medio en la época B menor que el de bpr.
  3. Se elige el elegible con mayor r medio, si es positivo. Empates: menor Gini.
  4. Si ningún elegible tiene r medio positivo, se elige el elegible más cercano a la frontera
     (mayor r medio) y se declara.                                          (enmienda 1 del anexo)
  5. Si no hay ningún elegible, se elige el de menor Gini medio y se declara. (enmienda 1 del anexo)
B2 = época del máximo del NDCG de validación medio de bpr.

Si falta alguna corrida de selección o alguna está incompleta, NO se escribe nada: así no se
puede commitear una selección hecha con datos parciales.

Uso:  python 14_study3_select.py
"""
import numpy as np

from common import load_config, save_json
from study3 import grid, hp_tag, run_tag, load_log, frontier_row

cfg = load_config()
P, T, S3 = cfg["paths"], cfg["training"], cfg["study3"]
LOGS, E, B = P["logs_v3_dir"], T["max_epochs"], S3["budget_epochs"]
SEEDS = S3["selection_seeds"]
COLS = ["val_ndcg", "val_gini"]

# ── todas las corridas de selección deben estar completas ─────
logs, missing = {}, []
for v in S3["arms"]:
    for hp in grid(S3, v):
        for s in SEEDS:
            df = load_log(LOGS, v, hp, s, epochs=E, cols=COLS)
            if df is None:
                missing.append(run_tag(v, hp, s))
            logs[(v, hp_tag(hp), s)] = df
if missing:
    raise SystemExit(f"Faltan o están incompletas {len(missing)} corridas de selección "
                     f"(se esperan {E} épocas): {missing[:8]}{' …' if len(missing) > 8 else ''}\n"
                     "No se escribió results/14_selection.json.")

bpr = {s: logs[("bpr", "none", s)] for s in SEEDS}
b2 = int(np.argmax(np.mean([bpr[s].val_ndcg.values for s in SEEDS], axis=0))) + 1
bpr_gini_b = float(np.mean([bpr[s].val_gini.iloc[B - 1] for s in SEEDS]))
bpr_ndcg_b = float(np.mean([bpr[s].val_ndcg.iloc[B - 1] for s in SEEDS]))

# ── cada valor de cada grilla frente a la frontera de validación de bpr ──
tables, chosen, rule = {}, {v: None for v in S3["arms"]}, {}
for v in S3["candidates"]:
    rows = []
    for hp in grid(S3, v):
        fr = [frontier_row(logs[(v, hp_tag(hp), s)], bpr[s], B, "val") for s in SEEDS]
        rows.append({"hp": hp,
                     "rel_frontier_mean": float(np.mean([f["rel"] for f in fr])),
                     "rel_frontier_per_seed": [f["rel"] for f in fr],
                     "val_gini_mean": float(np.mean([f["gini"] for f in fr])),
                     "val_ndcg_mean": float(np.mean([f["ndcg"] for f in fr])),
                     "bpr_epoch_same_gini_mean": float(np.mean([f["epoch_ref"] for f in fr])),
                     "seeds_beyond_frontier": int(sum(f["case"] == "beyond" for f in fr)),
                     "seeds_at_peak": int(sum(f["case"] == "at_peak" for f in fr))})
    for r in rows:
        r["eligible"] = bool(r["val_gini_mean"] < bpr_gini_b)
    eligible = [r for r in rows if r["eligible"]]
    winners = [r for r in eligible if r["rel_frontier_mean"] > 0]
    if winners:
        best = max(winners, key=lambda r: (r["rel_frontier_mean"], -r["val_gini_mean"]))
        rule[v] = "frontier"
    elif eligible:                               # ninguno supera la frontera: el más cercano a ella
        best = max(eligible, key=lambda r: (r["rel_frontier_mean"], -r["val_gini_mean"]))
        rule[v] = "fallback_closest_to_frontier"
    else:                                        # ninguno baja el Gini respecto a bpr
        best = min(rows, key=lambda r: r["val_gini_mean"])
        rule[v] = "fallback_min_gini_no_eligible"
    chosen[v] = best["hp"]
    tables[v] = rows

save_json({"selection_seeds": SEEDS, "max_epochs": E, "budget_epochs": B, "budget2_epochs": b2,
           "bpr_at_budget": {"val_gini_mean": bpr_gini_b, "val_ndcg_mean": bpr_ndcg_b},
           "hp_names": S3["hp_names"], "chosen": chosen, "rule": rule, "tables": tables},
          P["results_dir"] / "14_selection.json")

print(f"B = {B} épocas · B2 = {b2} épocas (pico del NDCG de validación medio de bpr)")
print(f"bpr en la época B: Gini de validación = {bpr_gini_b:.4f} · NDCG de validación = {bpr_ndcg_b:.4f}")
for v in S3["candidates"]:
    print(f"\n{v}  ({S3['hp_names'][v]})")
    for r in tables[v]:
        mark = " ← elegido" if r["hp"] == chosen[v] else ""
        print(f"  {hp_tag(r['hp']):>7s}  Gini={r['val_gini_mean']:.4f}  NDCG={r['val_ndcg_mean']:.4f}  "
              f"frontera={r['rel_frontier_mean']:+.2%}  elegible={'sí' if r['eligible'] else 'no'}"
              f"  fuera={r['seeds_beyond_frontier']}{mark}")
    if rule[v] == "fallback_closest_to_frontier":
        print("  AVISO: ningún valor superó la frontera de validación; se eligió el elegible más cercano (se declara).")
    if rule[v] == "fallback_min_gini_no_eligible":
        print("  AVISO: ningún valor baja el Gini respecto a bpr; se eligió el de menor Gini (se declara).")
print("\nRevisa y commitea results/14_selection.json ANTES de correr las semillas de evaluación.")
