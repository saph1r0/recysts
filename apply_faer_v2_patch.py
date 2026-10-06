"""
apply_faer_v2_patch.py · aplica los cambios del Estudio 2 (FAER v2). Se corre UNA vez.

  · 03_train_log.py : agrega --v2 (registra métricas con corrección para cada α en logs_v2/)
                      Sin --v2 el comportamiento es EXACTAMENTE el de antes (Estudio 1).
  · config.yaml     : agrega paths.logs_v2_dir y la sección faer_v2 (valores del anexo)

Si algún punto de inserción no se encuentra, se detiene sin modificar nada.
Revisa después con:  git diff 03_train_log.py config.yaml
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
f03, fcfg = ROOT / "03_train_log.py", ROOT / "config.yaml"
src, cfg = f03.read_text(), fcfg.read_text()

if "--v2" in src or "faer_v2:" in cfg:
    raise SystemExit("El parche ya está aplicado. No se hizo nada.")

edits_03 = [
    ('ap.add_argument("--epochs", type=int, default=T["max_epochs"])\n',
     'ap.add_argument("--epochs", type=int, default=T["max_epochs"])\n'
     'ap.add_argument("--v2", action="store_true",\n'
     '                help="Estudio 2: registra métricas con corrección (FAER v2) en logs_v2/")\n'),
    ("args = ap.parse_args()\n",
     "args = ap.parse_args()\n"
     'V2 = cfg["faer_v2"] if args.v2 else None\n'
     "if V2:\n"
     "    from faer_v2 import make_context, epoch_metrics\n"
     '    P["logs_dir"] = P["logs_v2_dir"]          # logs del Estudio 2 separados del Estudio 1\n'
     '    P["logs_dir"].mkdir(parents=True, exist_ok=True)\n'),
    ("test_truth = [test_truth_s.get(u, set()) for u in test_users]\n",
     "test_truth = [test_truth_s.get(u, set()) for u in test_users]\n"
     "v2ctx = make_context(d, val_users, val_truth, train_items_of, test_users, test_items,\n"
     '                     test_truth, V2["alphas"], K) if V2 else None\n'),
    ("        log.append(row)\n",
     "        if V2:\n"
     "            row.update(epoch_metrics(Uf, Vf, v2ctx, device))\n"
     "        log.append(row)\n"),
    ('    models = [args.model] if args.model else T["models"]\n',
     '    models = [args.model] if args.model else (V2["models"] if V2 else T["models"])\n'),
    ('    seeds = [args.seed] if args.seed is not None else T["calibration_seeds"] + T["evaluation_seeds"]\n',
     '    seeds = [args.seed] if args.seed is not None else (\n'
     '        V2["calibration_seeds"] + V2["evaluation_seeds"] if V2\n'
     '        else T["calibration_seeds"] + T["evaluation_seeds"])\n'),
]
missing = [old.strip()[:70] for old, _ in edits_03 if src.count(old) != 1]
if missing:
    raise SystemExit("No encontré (o encontré repetidas) estas líneas en 03_train_log.py; "
                     "pega el archivo para adaptarlo:\n  " + "\n  ".join(missing))

anchor_cfg = "  logs_dir:"
if cfg.count(anchor_cfg) != 1:
    raise SystemExit("No encontré 'logs_dir:' en config.yaml")

for old, new in edits_03:
    src = src.replace(old, new)

lines = cfg.splitlines(keepends=True)
i = next(k for k, l in enumerate(lines) if l.startswith(anchor_cfg))
lines.insert(i + 1, "  logs_v2_dir:   results/logs_v2       # Estudio 2 (03_train_log.py --v2)\n")
cfg = "".join(lines).rstrip("\n") + """

# ── Estudio 2 · FAER v2 (PREREGISTRO_ANEXO_FAERv2.md) ────────
# Fijado en el anexo: NO cambiar después del commit del anexo.
faer_v2:
  models: [mf]                                    # LightGCN solo si hay tiempo (declarado)
  calibration_seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  evaluation_seeds: [20, 21, 22, 23, 24, 25, 26, 27, 28, 29]
  alphas: [0.0, 0.1, 0.25, 0.5, 1.0]              # α = 0 equivale a no corregir
  smooth_window: 5                                # media móvil causal de FAER v2
  ndcg_keep: 0.98                                 # α*: NDCG de validación ≥ 98% del de α = 0
"""

f03.write_text(src)
fcfg.write_text(cfg)
print("Parche aplicado a 03_train_log.py y config.yaml. Revisa: git diff 03_train_log.py config.yaml")
