#!/usr/bin/env bash
# Pipeline completo. Ejecuta desde la carpeta del proyecto:  bash run_all.sh
set -e
python 01_prepare_data.py        # fases 1-2: datos y protocolo (se detiene si algo no cuadra)
python 02_lifecycle_phase.py     # fase 3: fase del ciclo de vida + puertas
python 03_train_log.py           # fase 4: 2 modelos × 13 semillas, hasta max_epochs
python 04_stopping_rules.py      # fase 5: reglas de parada sobre las curvas (segundos)
python 06_lifecycle_arms.py      # fase 5b: brazos A0–A5 (secundario)
python 05_evaluate.py            # fase 6: H1, H2, tabla y figuras
