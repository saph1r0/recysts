#!/usr/bin/env bash
# Prueba de humo con datos FALSOS (minutos). Hazla antes de usar los datos reales.
set -e
python 00_make_synthetic.py --out data/synthetic
sed -i.bak 's#raw_dir: .*#raw_dir:       data/synthetic#' config.yaml
python 01_prepare_data.py
python 02_lifecycle_phase.py
python 03_train_log.py --model mf --seed 0 --epochs 3
python 03_train_log.py --model lightgcn --seed 0 --epochs 3
python 06_lifecycle_arms.py --quick
python tests/make_fake_logs.py --epochs 80     # curvas falsas para probar fases 5-6 rápido
python 04_stopping_rules.py
python 05_evaluate.py
mv config.yaml.bak config.yaml
echo "Prueba de humo OK. Borra data/synthetic y results/ antes de las corridas reales."
