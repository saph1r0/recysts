#!/usr/bin/env bash
# Estudio 3 · lanza las corridas UNA POR UNA (nunca en paralelo: CodeCarbon mide la máquina entera).
#
#   bash run_study3.sh select                         # semillas de selección (0–4), todas las grillas
#   CONFIRMO_EVALUACION=si bash run_study3.sh eval    # semillas de evaluación (30–39): UNA sola vez
#
# Para dejarlo en segundo plano:
#   caffeinate -dimsu bash run_study3.sh select >> run_v3.log 2>&1 &
#
# Las corridas que ya existen se saltan, así que se puede relanzar si se corta.
set -u
BLOCK="${1:-}"
[[ "$BLOCK" == "select" || "$BLOCK" == "eval" ]] || { echo "uso: bash run_study3.sh select|eval"; exit 2; }

export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
case "$(which python)" in
  *envs/glpeft*) ;;
  *) echo "ERROR: python no es el del entorno glpeft ($(which python)). Haz: conda activate glpeft"; exit 1 ;;
esac
if pgrep -f "03_train_log.py" > /dev/null; then
  echo "ERROR: ya hay un entrenamiento en marcha. Solo uno a la vez."; exit 1
fi

EXTRA=""
if [[ "$BLOCK" == "eval" ]]; then
  [[ "${CONFIRMO_EVALUACION:-}" == "si" ]] || {
    echo "Las semillas de evaluación se corren UNA sola vez y con confirmación explícita:"
    echo "  CONFIRMO_EVALUACION=si bash run_study3.sh eval"; exit 1; }
  EXTRA="--eval-confirmed"
fi

RUNS="$(python study3.py --list "$BLOCK")" || exit 1
LOGS="$(python -c "from common import load_config; print(load_config()['paths']['logs_v3_dir'])")"
TOTAL="$(echo "$RUNS" | wc -l | tr -d ' ')"
N=0
while read -r VARIANT HP SEED; do
  N=$((N + 1))
  if [[ -f "$LOGS/${VARIANT}_hp${HP}_seed${SEED}.csv" ]]; then
    echo "[$N/$TOTAL] ${VARIANT} hp=${HP} semilla ${SEED}: ya existe, se salta"; continue
  fi
  echo "[$N/$TOTAL] ${VARIANT} hp=${HP} semilla ${SEED}  ($(date '+%H:%M:%S'))"
  if [[ "$HP" == "none" ]]; then
    python 03_train_log.py --study3 --variant "$VARIANT" --seed "$SEED" $EXTRA || exit 1
  else
    python 03_train_log.py --study3 --variant "$VARIANT" --hp "$HP" --seed "$SEED" $EXTRA || exit 1
  fi
done <<< "$RUNS"
echo "Bloque '$BLOCK' terminado: $TOTAL corridas."
