"""
06_lifecycle_arms.py · FASE 5b (pregunta secundaria) · ¿la fase aporta algo real?

ENTRA : dataset.npz, phases.csv, 02_phase_gates.json
SALE  : results/06_arms.csv         métricas por brazo y semilla
        results/06_arms_tests.json  H4 con corrección de Holm

Escenario realista de "actualización barata":
  1) un MF base se entrena con el 75% más antiguo del train y se congela
  2) cada brazo adapta los ítems con los datos recientes (el 25% restante),
     todos con las mismas épocas y la misma tasa de aprendizaje

Brazos:
  A0  sin adaptador (solo se afinan los usuarios)
  A1  LoRA global de rango fijo
  A2  rango por fase: Growth > Mature > Decline (la idea original)
  A3  rango que favorece Mature (lo que aprende el agente de LHRL)
  A4  CONTROL: grupos aleatorios con los mismos tamaños y rangos que A2
  A5  CONTROL: LoRA global con ~el mismo número de parámetros que A2

H4 se acepta solo si A2 o A3 superan A LA VEZ a A4 y a A5 (NDCG por usuario, Holm).
"""
import argparse

import numpy as np
import pandas as pd
import torch
from scipy import stats

from common import (load_config, load_json, set_seed, save_json, holm,
                    ndcg_recall_at_k, fairness_metrics)
from models import MF, LoRAItems, pick_device, bpr_epoch, topk_masked, topk_catalog

cfg = load_config()
P, T, A = cfg["paths"], cfg["training"], cfg["arms"]
K = T["k"]
ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="prueba de humo: 2 semillas y pocas épocas")
QUICK = ap.parse_args().quick
if QUICK:
    A["seeds"], A["epochs"], T["max_epochs"] = A["seeds"][:2], 2, 3
device = pick_device(cfg["device"], "mf")
gates = load_json(P["results_dir"] / "02_phase_gates.json")
if not gates["H3_H4_enabled"]:
    print("AVISO: la fase no pasó las puertas de la fase 3. Los resultados son SOLO descriptivos.")

d = np.load(P["processed_dir"] / "dataset.npz")
n_users, n_items = int(d["n_users"]), int(d["n_items"])
phases = pd.read_csv(P["processed_dir"] / "phases.csv").sort_values("i")
NAMES = ["growth", "mature", "decline", "unknown"]
phase_group = phases.phase.map({n: k for k, n in enumerate(NAMES)}).values
sizes = {n: int((phase_group == k).sum()) for k, n in enumerate(NAMES)}
print("Ítems por fase:", sizes)

# ── partición temporal del train ──────────────────────────────
ts = d["train_ts"]
finite = np.isfinite(ts)
cut = np.quantile(ts[finite], A["base_time_fraction"])
old = ~finite | (ts <= cut)
base_u, base_i = d["train_u"][old], d["train_i"][old]
new_u, new_i = d["train_u"][~old], d["train_i"][~old]
seen_all = pd.Series(d["train_i"]).groupby(d["train_u"]).apply(np.array).to_dict()
seen_base = pd.Series(base_i).groupby(base_u).apply(np.array).to_dict()
val_truth_s = pd.Series(d["val_i"]).groupby(d["val_u"]).apply(set)
test_users, test_items = d["test_users"], d["test_items"]
col_of = {it: c for c, it in enumerate(test_items)}
tt = pd.Series(d["test_i"]).groupby(d["test_u"]).apply(lambda s: {col_of[i] for i in s})
test_truth = [tt.get(u, set()) for u in test_users]
test_phase = phase_group[test_items]


def train_base(seed):
    """MF base con early stopping estándar sobre la validación."""
    set_seed(seed)
    m = MF(n_users, n_items, T["embed_dim"]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=T["lr"])
    gen = np.random.default_rng(seed)
    u, i = torch.as_tensor(base_u), torch.as_tensor(base_i)
    best, best_state, wait = -1.0, None, 0
    for _ in range(T["max_epochs"]):
        bpr_epoch(m, opt, u, i, n_items, T["batch_size"], T["l2_reg"], gen, device)
        with torch.no_grad():
            Uf, Vf = (t.detach() for t in m.final())
        top = topk_masked(Uf, Vf, val_truth_s.index.values, seen_base, K, device)
        nd = np.nanmean(ndcg_recall_at_k(top, list(val_truth_s.values), K)[0])
        if nd > best:
            best, wait = nd, 0
            best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
        else:
            wait += 1
            if wait >= cfg["stopping"]["patience"]:
                break
    m.load_state_dict(best_state)
    return m


def arm_specs(seed):
    r = A["ranks"]
    a2 = {k: r[n] for k, n in enumerate(NAMES)}
    a3 = {k: A["ranks_a3"][n] for k, n in enumerate(NAMES)}
    params_a2 = sum(sizes[n] * a2[k] + a2[k] * T["embed_dim"] for k, n in enumerate(NAMES) if a2[k] > 0 and sizes[n] > 0)
    r5 = max(1, round(params_a2 / (n_items + T["embed_dim"])))
    shuffled = np.random.default_rng(seed).permutation(phase_group)   # mismos tamaños de grupo
    one = np.zeros(n_items, dtype=int)
    return {
        "A0_none": (one, {0: 0}),
        "A1_global": (one, {0: A["global_rank"]}),
        "A2_phase": (phase_group, a2),
        "A3_phase_mature": (phase_group, a3),
        "A4_random_groups": (shuffled, a2),
        "A5_global_matched": (one, {0: r5}),
    }


rows, user_ndcg = [], {}
for seed in A["seeds"]:
    base = train_base(seed)
    with torch.no_grad():
        bu, bv = base.final()
    for arm, (groups, ranks) in arm_specs(seed).items():
        set_seed(seed)
        m = LoRAItems(bu.detach(), bv.detach(), groups, ranks).to(device)
        opt = torch.optim.Adam(m.parameters(), lr=A["lr"])
        gen = np.random.default_rng(seed)
        u, i = torch.as_tensor(new_u), torch.as_tensor(new_i)
        for _ in range(A["epochs"]):
            bpr_epoch(m, opt, u, i, n_items, T["batch_size"], T["l2_reg"], gen, device)
        with torch.no_grad():
           Uf, Vf = (t.detach() for t in m.final())
        top = topk_catalog(Uf, Vf, test_users, test_items, K, device)
        nd, rc = ndcg_recall_at_k(top, test_truth, K)
        fair = fairness_metrics(top, len(test_items), d["longtail"][test_items], d["pop_norm"][test_items])
        share = {f"exposure_{n}": float((test_phase[top] == k).mean()) for k, n in enumerate(NAMES)}
        rows.append({"seed": seed, "arm": arm, "adapter_params": m.adapter_params(),
                     "test_ndcg": float(np.nanmean(nd)), "test_recall": float(np.nanmean(rc)),
                     **{f"test_{k}": v for k, v in fair.items()}, **share})
        user_ndcg.setdefault(arm, []).append(nd)
        print(f"  s{seed} {arm:18s} params={m.adapter_params():>8,} NDCG={np.nanmean(nd):.4f} "
              f"Gini={fair['gini']:.3f}")

arms = pd.DataFrame(rows)
arms.to_csv(P["results_dir"] / "06_arms.csv", index=False)

# control de parámetros: A2 = A4 exacto; A5 lo más cerca posible con rango entero
pa = arms.groupby("arm").adapter_params.first()
param_gap = float(abs(pa["A5_global_matched"] - pa["A2_phase"]) / max(pa["A2_phase"], 1))
assert pa["A2_phase"] == pa["A4_random_groups"], "A2 y A4 deben tener exactamente los mismos parámetros"

# ── H4: NDCG por usuario (promedio sobre semillas), Wilcoxon pareado + Holm ──
mean_user = {a: np.nanmean(np.stack(v), axis=0) for a, v in user_ndcg.items()}
raw, detail = {}, {}
for cand in ("A2_phase", "A3_phase_mature"):
    for ctrl in ("A4_random_groups", "A5_global_matched"):
        diff = mean_user[cand] - mean_user[ctrl]
        diff = diff[~np.isnan(diff)]
        p = stats.wilcoxon(diff).pvalue if len(diff) > 1 and not np.allclose(diff, 0) else 1.0
        raw[f"{cand}_vs_{ctrl}"] = float(p)
        detail[f"{cand}_vs_{ctrl}"] = {"mean_diff": float(diff.mean()), "p": float(p)}
adj = holm(raw)
for k in detail:
    detail[k]["p_holm"] = adj[k]
    detail[k]["wins"] = bool(adj[k] < cfg["evaluation"]["alpha"] and detail[k]["mean_diff"] > 0)
h4 = {cand: detail[f"{cand}_vs_A4_random_groups"]["wins"] and detail[f"{cand}_vs_A5_global_matched"]["wins"]
      for cand in ("A2_phase", "A3_phase_mature")}
save_json({"gates_passed": gates["H3_H4_enabled"], "phase_sizes": sizes,
           "adapter_params": pa.to_dict(), "A5_vs_A2_param_gap": param_gap,
           "comparisons": detail, "H4_supported": h4}, P["results_dir"] / "06_arms_tests.json")
print(arms.groupby("arm")[["adapter_params", "test_ndcg", "test_gini", "test_aplt"]].mean().round(4))
print(f"Diferencia de parámetros A5 vs A2: {param_gap:.1%} | H4: {h4}")
