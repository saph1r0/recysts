"""
15_study3_evaluate.py · Estudio 3 · pruebas preregistradas H8 y H9 (prueba de frontera).

ENTRA : results/logs_v3/*  (semillas de evaluación), results/14_selection.json
SALE  : results/15_tests.json            H8 (Holm entre los métodos), H9 y secundarias
        results/15_table.csv             una fila por brazo y presupuesto (tabla principal)
        results/15_frontier_per_seed.csv el detalle de la frontera por semilla

  H8  en la época B, el método tiene menor Gini@10 de prueba que bpr
  H9  frente a la frontera de bpr (su NDCG cuando alcanza el MISMO Gini), el NDCG de prueba del
      método no es inferior en más del margen: límite inferior del IC 95% bootstrap > −margen
  Éxito de un método = H8 y H9 a la vez, en la época B y con las métricas de prueba.

Secundarias (no deciden el éxito): H9 en validación, H8 y H9 en B2, prism frente a bpr_nol2,
bpr_nol2 frente a bpr, y cobertura, APLT, ARP y proporción espectral.

"Menor" exige p_Holm < α (Wilcoxon bilateral) Y diferencia media negativa, como en el Estudio 2.
"""
import numpy as np
import pandas as pd
from scipy import stats

from common import load_config, load_json, save_json, holm, bootstrap_ci
from study3 import hp_tag, run_tag, load_log, frontier_row, value_at

cfg = load_config()
P, T, S3, EV = cfg["paths"], cfg["training"], cfg["study3"], cfg["evaluation"]
LOGS, E = P["logs_v3_dir"], T["max_epochs"]
SEEDS, ARMS, CAND = S3["evaluation_seeds"], S3["arms"], S3["candidates"]
MARGIN = EV["ndcg_noninferiority_margin"]
sel = load_json(P["results_dir"] / "14_selection.json")
B, B2 = sel["budget_epochs"], sel["budget2_epochs"]
if B != S3["budget_epochs"]:
    raise SystemExit("El presupuesto de 14_selection.json no coincide con config.yaml.")
BUDGETS = {"B": B, "B2": B2}
SECOND = ["test_coverage", "test_aplt", "test_arp", "spectral_ratio"]
COLS = ["val_ndcg", "val_gini", "test_ndcg", "test_gini", "cum_train_seconds", "cum_energy_kwh"] + SECOND

logs, missing = {}, []
for v in ARMS:
    for s in SEEDS:
        df = load_log(LOGS, v, sel["chosen"].get(v), s, epochs=E, cols=[c for c in COLS if c != "cum_energy_kwh"])
        if df is None:
            missing.append(run_tag(v, sel["chosen"].get(v), s))
        logs[(v, s)] = df
if missing:
    raise SystemExit(f"Faltan o están incompletas {len(missing)} corridas de evaluación: {missing[:8]}")


def at(v, col, epoch):
    return pd.Series({s: float(logs[(v, s)][col].iloc[epoch - 1]) for s in SEEDS})


def paired(x: pd.Series, y: pd.Series) -> dict:
    diff = (x - y).values
    if np.allclose(diff, 0):
        return {"n": int(len(diff)), "mean_diff": float(diff.mean()), "p": 1.0, "ci95": [np.nan, np.nan]}
    return {"n": int(len(diff)), "mean_diff": float(diff.mean()), "p": float(stats.wilcoxon(diff).pvalue),
            "ci95": list(bootstrap_ci(diff, EV["bootstrap"], EV["alpha"]))}


def frontier(v, ref, epoch, split):
    """Frontera de `ref` vista desde el método `v`, por semilla, más el resumen de no inferioridad."""
    rows = []
    for s in SEEDS:
        r = frontier_row(logs[(v, s)], logs[(ref, s)], epoch, split)
        e_m = float(logs[(v, s)].cum_energy_kwh.iloc[epoch - 1])
        e_ref = value_at(logs[(ref, s)].cum_energy_kwh.values, r["epoch_ref"])
        rows.append({"arm": v, "reference": ref, "epoch": epoch, "split": split, "seed": s, **r,
                     "energy_kwh": e_m, "ref_energy_kwh": e_ref,
                     "energy_share_of_ref": e_m / e_ref if e_ref else np.nan})
    df = pd.DataFrame(rows)
    rel = df.rel.values
    lo, hi = bootstrap_ci(rel, EV["bootstrap"], EV["alpha"])
    summary = {"rel_diff_mean": float(rel.mean()), "ci95": [lo, hi], "margin": -MARGIN,
               "pass": bool(lo > -MARGIN),
               "seeds_beyond_frontier": int((df.case == "beyond").sum()),
               "seeds_at_peak": int((df.case == "at_peak").sum()),
               "ref_epoch_same_gini_mean": float(df.epoch_ref.mean()),
               "energy_share_of_ref_mean": float(df.energy_share_of_ref.mean())}
    return df, summary


results, detail = {}, []
for name, epoch in BUDGETS.items():
    r = {"epoch": epoch, "H8": {}, "H9": {}, "H9_validation": {}, "secondary": {}}
    for v in CAND:
        r["H8"][v] = paired(at(v, "test_gini", epoch), at("bpr", "test_gini", epoch))
        for key, split in (("H9", "test"), ("H9_validation", "val")):
            df, r[key][v] = frontier(v, "bpr", epoch, split)
            detail.append(df)
        r["secondary"][v] = {c: paired(at(v, c, epoch), at("bpr", c, epoch)) for c in SECOND}
    adj = holm({v: r["H8"][v]["p"] for v in CAND})
    for v in CAND:
        r["H8"][v]["p_holm"] = adj[v]
        r["H8"][v]["supported"] = bool(adj[v] < EV["alpha"] and r["H8"][v]["mean_diff"] < 0)
    # control: ¿el efecto de prism viene de la inicialización o de quitar l2_reg?
    ctrl = {"bpr_nol2_vs_bpr_gini": paired(at("bpr_nol2", "test_gini", epoch), at("bpr", "test_gini", epoch)),
            "prism_vs_bpr_nol2_gini": paired(at("prism", "test_gini", epoch), at("bpr_nol2", "test_gini", epoch))}
    for key, (v, ref) in {"bpr_nol2_vs_bpr_frontier": ("bpr_nol2", "bpr"),
                          "prism_vs_bpr_nol2_frontier": ("prism", "bpr_nol2")}.items():
        df, ctrl[key] = frontier(v, ref, epoch, "test")
        detail.append(df)
    r["control_bpr_nol2"] = ctrl
    r["success"] = {v: bool(r["H8"][v]["supported"] and r["H9"][v]["pass"]) for v in CAND}
    results[name] = r

out = {"budget_epochs": B, "budget2_epochs": B2, "evaluation_seeds": SEEDS, "chosen": sel["chosen"],
       "selection_rule": sel["rule"], "primary": "B", "success": results["B"]["success"], **results}
save_json(out, P["results_dir"] / "15_tests.json")
pd.concat(detail).to_csv(P["results_dir"] / "15_frontier_per_seed.csv", index=False)

# ── tabla principal: una fila por brazo y presupuesto ─────────
rows = []
for name, epoch in BUDGETS.items():
    for v in ARMS:
        row = {"budget": name, "epoch": epoch, "arm": v, "hp": hp_tag(sel["chosen"].get(v))}
        for c in ["test_ndcg", "test_gini"] + SECOND + ["val_ndcg", "val_gini"]:
            x = at(v, c, epoch)
            row[c], row[c + "_std"] = float(x.mean()), float(x.std())
        row["train_seconds"] = float(at(v, "cum_train_seconds", epoch).mean())
        row["energy_kwh"] = float(at(v, "cum_energy_kwh", epoch).mean())
        if v in CAND:
            h8, h9 = results[name]["H8"][v], results[name]["H9"][v]
            row.update({"gini_diff_vs_bpr": h8["mean_diff"], "H8_p_holm": h8["p_holm"],
                        "H8_supported": h8["supported"], "frontier_rel_ndcg": h9["rel_diff_mean"],
                        "frontier_ci_lo": h9["ci95"][0], "frontier_ci_hi": h9["ci95"][1],
                        "H9_pass": h9["pass"], "seeds_beyond_frontier": h9["seeds_beyond_frontier"],
                        "bpr_epoch_same_gini": h9["ref_epoch_same_gini_mean"],
                        "energy_share_of_bpr": h9["energy_share_of_ref_mean"],
                        "success": results[name]["success"][v]})
        rows.append(row)
pd.DataFrame(rows).to_csv(P["results_dir"] / "15_table.csv", index=False)

for name, epoch in BUDGETS.items():
    r = results[name]
    print(f"\n── presupuesto {name} = {epoch} épocas" + ("  (PRINCIPAL)" if name == "B" else "  (secundario)") + " ──")
    for v in CAND:
        h8, h9, hv = r["H8"][v], r["H9"][v], r["H9_validation"][v]
        print(f"  {v:7s} ({S3['hp_names'][v]} = {hp_tag(sel['chosen'][v])})")
        print(f"     H8  ΔGini = {h8['mean_diff']:+.4f}  p_Holm = {h8['p_holm']:.4f}  → "
              f"{'SE APOYA' if h8['supported'] else 'no se apoya'}")
        print(f"     H9  ΔNDCG frente a la frontera = {h9['rel_diff_mean']:+.2%}  "
              f"IC95 = [{h9['ci95'][0]:+.2%}, {h9['ci95'][1]:+.2%}]  → {'PASA' if h9['pass'] else 'FALLA'}"
              f"  · semillas fuera de la frontera: {h9['seeds_beyond_frontier']} de {len(SEEDS)}")
        print(f"     H9 en validación: {hv['rel_diff_mean']:+.2%}  → {'PASA' if hv['pass'] else 'FALLA'}"
              f"  · bpr alcanza ese Gini en la época {h9['ref_epoch_same_gini_mean']:.1f}"
              f"  · energía = {h9['energy_share_of_ref_mean']:.0%} de la de bpr")
        if name == "B":
            print(f"     ÉXITO (H8 y H9): {'SÍ' if r['success'][v] else 'NO'}")
