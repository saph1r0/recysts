#!/usr/bin/env bash
# Pipeline completo. Ejecuta desde la carpeta del proyecto:  bash run_all.sh
set -e

# ── Estudio 1 (PREREGISTRO.md) ───────────────────────────────
python 01_prepare_data.py        # fases 1-2: datos y protocolo (se detiene si algo no cuadra)
python 02_lifecycle_phase.py     # fase 3: fase del ciclo de vida + puertas
python 03_train_log.py           # fase 4: 2 modelos × 13 semillas, hasta max_epochs
python 04_stopping_rules.py      # fase 5: reglas de parada sobre las curvas (segundos)
python 06_lifecycle_arms.py      # fase 5b: brazos A0–A5 (secundario)
python 05_evaluate.py            # fase 6: H1, H2, tabla y figuras
python 10_ges_energy_scale.py    # exploratorio: GES con otra escala de energía (figura R6)

# ── Estudio 2 (PREREGISTRO_ANEXO_FAERv2.md) ──────────────────
# Orden del anexo: primero calibración (semillas 0–9), commit de 12_calibration.json,
# y solo después las semillas de evaluación (20–29).
python 03_train_log.py --v2      # MF × 20 semillas, con las métricas de cada α
python 12_faer_v2_rules.py       # α*, τ y dónde para cada regla
python 13_faer_v2_evaluate.py    # H5, H6, H7

# ── Figuras y auditoría ──────────────────────────────────────
python 09_results_figures.py     # R1–R8 (PNG + PDF + CSV de cada figura)
python 08_audit.py               # integridad de los dos estudios → results/08_audit.json
