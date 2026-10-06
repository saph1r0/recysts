"""
03_train_log.py · FASE 4 · entrenar UNA vez y registrarlo todo.

ENTRA : data/processed/dataset.npz
SALE  : results/logs/{modelo}_seed{s}.csv          una fila por época
        results/logs/{modelo}_seed{s}_test_ndcg.npy  NDCG@K de cada usuario de prueba por época
        results/logs/{modelo}_seed{s}_meta.json      energía total, tiempos, hiperparámetros

Idea clave: el modelo se entrena hasta max_epochs sin detenerse. Las reglas
de parada (fase 5) se aplican DESPUÉS sobre estas curvas, así todas ven la
misma trayectoria y no hay que reentrenar para cada regla.

Uso:
  python 03_train_log.py                      # todos los modelos y semillas de config
  python 03_train_log.py --model mf --seed 0  # una sola corrida
  python 03_train_log.py --epochs 5           # prueba rápida
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch

from common import (load_config, set_seed, save_json, ndcg_recall_at_k,
                    fairness_metrics, spectral_ratio)
from models import MF, LightGCN, norm_adj, pick_device, bpr_epoch, topk_masked, topk_catalog

cfg = load_config()
P, T = cfg["paths"], cfg["training"]
K = T["k"]

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=["mf", "lightgcn"])
ap.add_argument("--seed", type=int)
ap.add_argument("--epochs", type=int, default=T["max_epochs"])
ap.add_argument("--v2", action="store_true",
                help="Estudio 2: registra métricas con corrección (FAER v2) en logs_v2/")
args = ap.parse_args()
V2 = cfg["faer_v2"] if args.v2 else None
if V2:
    from faer_v2 import make_context, epoch_metrics
    P["logs_dir"] = P["logs_v2_dir"]          # logs del Estudio 2 separados del Estudio 1
    P["logs_dir"].mkdir(parents=True, exist_ok=True)


# ── datos ─────────────────────────────────────────────────────
d = np.load(P["processed_dir"] / "dataset.npz")
n_users, n_items = int(d["n_users"]), int(d["n_items"])
train_u, train_i = d["train_u"], d["train_i"]
test_users, test_items = d["test_users"], d["test_items"]
longtail, pop_norm = d["longtail"], d["pop_norm"]

train_items_of = pd.Series(train_i).groupby(train_u).apply(np.array).to_dict()
val_truth_s = pd.Series(d["val_i"]).groupby(d["val_u"]).apply(set)
val_users = val_truth_s.index.values
val_truth = list(val_truth_s.values)
col_of = {it: c for c, it in enumerate(test_items)}
test_truth_s = pd.Series(d["test_i"]).groupby(d["test_u"]).apply(lambda s: {col_of[i] for i in s})
test_truth = [test_truth_s.get(u, set()) for u in test_users]
v2ctx = make_context(d, val_users, val_truth, train_items_of, test_users, test_items,
                     test_truth, V2["alphas"], K) if V2 else None


def run(model_name: str, seed: int, epochs: int):
    set_seed(seed)
    device = pick_device(cfg["device"], model_name)
    if model_name == "mf":
        model = MF(n_users, n_items, T["embed_dim"])
    else:
        adj = norm_adj(n_users, n_items, train_u, train_i, device)
        model = LightGCN(n_users, n_items, T["embed_dim"], T["lightgcn_layers"], adj)
    model.to(device)
    lr = T.get("lr_by_model", {}).get(model_name, T["lr"])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=T["weight_decay"])
    gen = np.random.default_rng(seed)
    u_all = torch.as_tensor(train_u, dtype=torch.long)
    i_all = torch.as_tensor(train_i, dtype=torch.long)

    tracker = None
    if T["track_energy"]:
        try:
            from codecarbon import EmissionsTracker
            tracker = EmissionsTracker(project_name=f"{model_name}_s{seed}", log_level="error",
                                       output_dir=str(P["logs_dir"]), save_to_file=True)
            tracker.start()
        except Exception as e:                     # sin CodeCarbon se sigue, con aviso
            print(f"  CodeCarbon no disponible ({e}); se registra solo tiempo.")

    log, test_ndcg_users = [], []
    cum_train = 0.0
    t_run = time.perf_counter()
    for epoch in range(1, epochs + 1):
        # ── entrenamiento (BPR, un negativo uniforme por positivo) ──
        t0 = time.perf_counter()
        loss = bpr_epoch(model, opt, u_all, i_all, n_items, T["batch_size"], T["l2_reg"], gen, device)
        train_sec = time.perf_counter() - t0
        cum_train += train_sec

        # ── registro de la época ──
        model.eval()
        with torch.no_grad():
            Uf, Vf = (t.detach() for t in model.final())
        top_v = topk_masked(Uf, Vf, val_users, train_items_of, K, device)
        nd_v, rc_v = ndcg_recall_at_k(top_v, val_truth, K)
        fair_v = fairness_metrics(top_v, n_items, longtail, pop_norm)
        top_t = topk_catalog(Uf, Vf, test_users, test_items, K, device)
        nd_t, rc_t = ndcg_recall_at_k(top_t, test_truth, K)
        fair_t = fairness_metrics(top_t, len(test_items), longtail[test_items], pop_norm[test_items])
        test_ndcg_users.append(nd_t.astype(np.float32))
        row = {"epoch": epoch, "loss": loss,
               "train_seconds": train_sec, "cum_train_seconds": cum_train,
               "val_ndcg": np.nanmean(nd_v), "val_recall": np.nanmean(rc_v),
               **{f"val_{k}": v for k, v in fair_v.items()},
               "test_ndcg": np.nanmean(nd_t), "test_recall": np.nanmean(rc_t),
               **{f"test_{k}": v for k, v in fair_t.items()},
               "spectral_ratio": spectral_ratio(Uf.cpu().numpy(), Vf.cpu().numpy())}
        if V2:
            row.update(epoch_metrics(Uf, Vf, v2ctx, device))
        log.append(row)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"  [{model_name} s{seed}] ep {epoch:3d} loss={row['loss']:.4f} "
                  f"valNDCG={row['val_ndcg']:.4f} testGini={row['test_gini']:.3f} "
                  f"σ1²={row['spectral_ratio']:.3f} ({train_sec:.1f}s)")

    total_sec = time.perf_counter() - t_run
    energy_kwh = emissions_kg = None
    if tracker is not None:
        emissions_kg = tracker.stop()
        try:
            energy_kwh = float(tracker.final_emissions_data.energy_consumed)
        except Exception:
            energy_kwh = None

    df = pd.DataFrame(log)
    # Energía por época ∝ tiempo de entrenamiento (Wegmeth et al.: energía lineal con el tiempo).
    # Solo se asigna la fracción de la energía total que corresponde a entrenar (no a evaluar).
    if energy_kwh:
        train_share = cum_train / total_sec
        df["cum_energy_kwh"] = df.cum_train_seconds / cum_train * energy_kwh * train_share
        ci = T["carbon_intensity_kg_per_kwh"] or (emissions_kg / energy_kwh)
        df["cum_emissions_kg"] = df.cum_energy_kwh * ci
    else:
        df["cum_energy_kwh"] = np.nan
        df["cum_emissions_kg"] = np.nan

    tag = f"{model_name}_seed{seed}"
    df.to_csv(P["logs_dir"] / f"{tag}.csv", index=False)
    np.save(P["logs_dir"] / f"{tag}_test_ndcg.npy", np.stack(test_ndcg_users))
    save_json({"model": model_name, "seed": seed, "epochs": epochs, "device": str(device),
               "total_seconds": total_sec, "train_seconds": cum_train,
               "energy_kwh_total": energy_kwh, "emissions_kg_total": emissions_kg,
               "n_trainable_params": sum(p.numel() for p in model.parameters()),
               "config": T}, P["logs_dir"] / f"{tag}_meta.json")
    print(f"  guardado {tag}: {epochs} épocas en {total_sec/60:.1f} min")


if __name__ == "__main__":
    models = [args.model] if args.model else (V2["models"] if V2 else T["models"])
    seeds = [args.seed] if args.seed is not None else (
        V2["calibration_seeds"] + V2["evaluation_seeds"] if V2
        else T["calibration_seeds"] + T["evaluation_seeds"])
    for m in models:
        for s in seeds:
            run(m, s, args.epochs)
