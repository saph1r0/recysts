#!/usr/bin/env bash
# Estudio 4 · semillas de evaluación de KuaiRand-Pure, UNA POR UNA y una sola vez.
#
#   CONFIRMO_EVALUACION=si bash run_study4.sh
#   (en segundo plano)  CONFIRMO_EVALUACION=si nohup caffeinate -dimsu bash run_study4.sh >> run_v4.log 2>&1 &
#
# Las corridas que ya existen se saltan. Antes de cada corrida comprueba que haya corriente.
set -u
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
case "$(which python)" in
  *envs/glpeft*) ;;
  *) echo "ERROR: python no es el del entorno glpeft ($(which python))"; exit 1 ;;
esac
[[ "${CONFIRMO_EVALUACION:-}" == "si" ]] || { echo "Falta CONFIRMO_EVALUACION=si (semillas de evaluación, una sola vez)"; exit 1; }
if pgrep -f "03_train_log.py|19_train_kuairand.py" > /dev/null; then echo "ERROR: ya hay un entrenamiento en marcha"; exit 1; fi

LOGS="$(python -c "from common import ROOT, load_config; print(ROOT / load_config()['study4']['logs_dir'])")"
SEEDS="$(python -c "from common import load_config; print(' '.join(map(str, load_config()['study4']['evaluation_seeds'])))")"
N=0; TOTAL=$(echo $SEEDS | wc -w | tr -d ' ')
for SEED in $SEEDS; do
  N=$((N + 1))
  if [[ -f "$LOGS/mf_seed${SEED}.csv" ]]; then echo "[$N/$TOTAL] semilla $SEED: ya existe, se salta"; continue; fi
  pmset -g batt | grep -q "AC Power" || { echo "ERROR: la Mac no está con corriente; se detiene antes de la semilla $SEED"; exit 1; }
  echo "[$N/$TOTAL] semilla $SEED  ($(date '+%H:%M:%S'))"
  python 19_train_kuairand.py --seed "$SEED" --eval-confirmed || exit 1
done
echo "Estudio 4 terminado: $TOTAL semillas."
