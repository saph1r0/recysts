"""
19_train_kuairand.py · Estudio 4 · entrena MF-BPR en KuaiRand-Pure, UNA semilla por llamada.

ENTRA : {study4.processed_dir}/dataset.npz, results/18_data_report.json
SALE  : results/logs_v4/mf_seed{s}.csv (+ _meta.json, _test_ndcg.npy)
        o results/timing_v4/ con --timing

Igual que el Estudio 1: MF-BPR, mismos hiperparámetros, 200 épocas sin parar, registro por época
(métricas en study4.py). No modifica nada de los Estudios 1–3.

Protecciones (anexo, secciones 3 y 9):
  · la semilla piloto solo corre con --timing y pocas épocas (sin mirar su prueba)
  · las semillas de evaluación exigen --eval-confirmed, el anexo commiteado y sin cambios, el md5
    correcto en el reporte de datos, y no se repiten nunca

Uso:  python 19_train_kuairand.py --seed 0 --epochs 5 --timing
      python 19_train_kuairand.py --seed 40 --eval-confirmed      (lo lanza run_study4.sh)
"""
import argparse
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from common import ROOT, load_config, load_json, save_json, set_seed
from models import MF, pick_device, bpr_epoch
from study4 import make_context, epoch_metrics

cfg = load_config()
P, T, S4 = cfg["paths"], cfg["training"], cfg["study4"]
K = T["k"]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, default=T["max_epochs"])
ap.add_argument("--timing", action="store_true", help="semilla piloto: pocas épocas, guarda en results/timing_v4/")
ap.add_argument("--eval-confirmed", action="store_true", help="permiso explícito para una semilla de evaluación")
args = ap.parse_args()

LOGS = ROOT / ("results/timing_v4" if args.timing else S4["logs_dir"])
LOGS.mkdir(parents=True, exist_ok=True)
tag = f"mf_seed{args.seed}"

# ── protecciones ──────────────────────────────────────────────
rep = load_json(P["results_dir"] / "18_data_report.json")
if rep.get("md5", {}).get("observed") != S4["archive_md5"]:
    raise SystemExit("El reporte de datos no tiene el md5 correcto: corre 18_prepare_kuairand.py.")
if args.timing:
    if args.seed != S4["pilot_seed"] or args.epochs >= T["max_epochs"]:
        ap.error("--timing es solo para la semilla piloto y pocas épocas")
elif args.seed in S4["evaluation_seeds"]:
    if not args.eval_confirmed:
        raise SystemExit(f"La semilla {args.seed} es de EVALUACIÓN: una sola vez y con --eval-confirmed.")
    if args.epochs != T["max_epochs"]:
        raise SystemExit("Las semillas de evaluación se entrenan las 200 épocas.")
    if (LOGS / f"{tag}.csv").exists():
        raise SystemExit(f"{tag} ya existe: las semillas de evaluación NO se repiten.")
    annex = "PREREGISTRO_ANEXO_ESTUDIO4.md"
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", annex], cwd=ROOT, capture_output=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", annex], cwd=ROOT, capture_output=True, text=True)
    if tracked.returncode != 0 or dirty.stdout.strip():
        raise SystemExit(f"{annex} debe estar commiteado y sin cambios antes de evaluar.")
elif args.seed == S4["pilot_seed"]:
    raise SystemExit(f"La semilla piloto ({args.seed}) solo corre con --timing y pocas épocas.")
else:
    raise SystemExit(f"La semilla {args.seed} no es la piloto ({S4['pilot_seed']}) ni de evaluación "
                     f"({S4['evaluation_seeds'][0]}–{S4['evaluation_seeds'][-1]}).")

# ── datos y modelo ────────────────────────────────────────────
d = np.load(ROOT / S4["processed_dir"] / "dataset.npz")
n_users, n_items = int(d["n_users"]), int(d["n_items"])
set_seed(args.seed)
device = pick_device(cfg["device"], "mf")
ctx = make_context(d, K, device)
model = MF(n_users, n_items, T["embed_dim"]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=T.get("lr_by_model", {}).get("mf", T["lr"]),
                       weight_decay=T["weight_decay"])
gen = np.random.default_rng(args.seed)
u_all = torch.as_tensor(d["train_u"], dtype=torch.long)
i_all = torch.as_tensor(d["train_i"], dtype=torch.long)

tracker = None
if T["track_energy"]:
    try:
        from codecarbon import EmissionsTracker
        tracker = EmissionsTracker(project_name=f"kr_mf_s{args.seed}", log_level="error",
                                   output_dir=str(LOGS), save_to_file=True)
        tracker.start()
    except Exception as e:
        print(f"  CodeCarbon no disponible ({e}); se registra solo tiempo.")

log, user_ndcg, cum_train = [], [], 0.0
t_run = time.perf_counter()
for epoch in range(1, args.epochs + 1):
    t0 = time.perf_counter()
    loss = bpr_epoch(model, opt, u_all, i_all, n_items, T["batch_size"], T["l2_reg"], gen, device)
    train_sec = time.perf_counter() - t0
    cum_train += train_sec
    model.eval()
    with torch.no_grad():
        Uf, Vf = (t.detach() for t in model.final())
    m, nd_r = epoch_metrics(Uf, Vf, ctx, device)
    user_ndcg.append(nd_r)
    row = {"epoch": epoch, "loss": loss, "train_seconds": train_sec, "cum_train_seconds": cum_train, **m}
    log.append(row)
    if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
        # en la piloto no se imprime nada de prueba (anexo, sección 3)
        shown = "" if args.timing else f" testGini={row['test_gini']:.3f}"
        print(f"  [kuairand mf s{args.seed}] ep {epoch:3d} loss={loss:.4f} valNDCG={row['val_ndcg']:.4f}"
              f"{shown} ({train_sec:.1f}s)")

total_sec = time.perf_counter() - t_run
energy_kwh = emissions_kg = None
if tracker is not None:
    emissions_kg = tracker.stop()
    try:
        energy_kwh = float(tracker.final_emissions_data.energy_consumed)
    except Exception:
        energy_kwh = None

df = pd.DataFrame(log)
if energy_kwh:                                   # igual que 03_train_log.py
    df["cum_energy_kwh"] = df.cum_train_seconds / cum_train * energy_kwh * (cum_train / total_sec)
    ci = T["carbon_intensity_kg_per_kwh"] or (emissions_kg / energy_kwh)
    df["cum_emissions_kg"] = df.cum_energy_kwh * ci
else:
    df["cum_energy_kwh"] = np.nan
    df["cum_emissions_kg"] = np.nan
if args.timing:                                  # piloto: no se guarda nada de la prueba
    df = df[[c for c in df.columns if not c.startswith("test_")]]
else:
    np.save(LOGS / f"{tag}_test_ndcg.npy", np.stack(user_ndcg))
df.to_csv(LOGS / f"{tag}.csv", index=False)
save_json({"dataset": "KuaiRand-Pure", "model": "mf", "seed": args.seed, "epochs": args.epochs,
           "device": str(device), "total_seconds": total_sec, "train_seconds": cum_train,
           "energy_kwh_total": energy_kwh, "emissions_kg_total": emissions_kg,
           "positive_used": rep["positive"]["used"], "config": T}, LOGS / f"{tag}_meta.json")
print(f"  guardado {tag} en {LOGS.name}/: {args.epochs} épocas en {total_sec / 60:.1f} min")
