# GreenFair-KuaiRec

¿Entrenar menos vuelve más injusto al recomendador? Y si es así, ¿se puede evitar?

Proyecto nuevo, separado del anterior (`GreenLifePEFT-MRS`). Reutiliza de él solo lo que tenía una función real: STL, el Gini corregido, el modelo MF-BPR, la idea de GES y el LoRA por fase (ahora corregido).

## Fases y archivos

| Fase | Archivo | Entra | Sale |
|---|---|---|---|
| 1–2 Datos y protocolo | `01_prepare_data.py` | `big_matrix.csv`, `small_matrix.csv` | `dataset.npz`, `01_data_report.json` |
| 3 Ciclo de vida | `02_lifecycle_phase.py` | `item_daily_features.csv` | `phases.csv`, `02_phase_gates.json` |
| 4 Entrenar y registrar | `03_train_log.py` | `dataset.npz` | `logs/{modelo}_seed{s}.csv` + `.npy` |
| 5 Reglas de parada | `04_stopping_rules.py` | logs | `04_stops.csv`, `04_sweep.csv`, `04_calibration.json` |
| 5b Brazos A0–A5 | `06_lifecycle_arms.py` | `dataset.npz`, `phases.csv` | `06_arms.csv`, `06_arms_tests.json` |
| 6 Evaluación | `05_evaluate.py` | todo lo anterior | `05_tests.json`, `05_table.csv`, `fig1_*.png`, `fig2_*.png` |

Archivos de apoyo: `common.py` (métricas, una sola definición para todo el proyecto), `models.py` (MF, LightGCN, LoRA real), `config.yaml` (todos los parámetros).

## Cómo ejecutar

```bash
pip install -r requirements.txt
bash smoke_test.sh          # 1) prueba con datos falsos: debe terminar sin errores
# 2) copia los CSV reales de KuaiRec a data/kuairec/
# 3) escribe y commitea PREREGISTRO.md ANTES de este paso
bash run_all.sh
```

En Mac, CodeCarbon necesita permisos para leer `powermetrics`. Si en su log dice que estima con TDP en vez de medir, la energía no es real: arréglalo antes de las corridas finales.

## Controles que detienen el pipeline si algo está mal

- Pares repetidos entre train y test → error.
- Usuarios de prueba sin historial en train → error (el fallo del proyecto anterior).
- Popularidad no supera a Aleatorio → aviso.
- Fase correlacionada con popularidad (|ρ| ≥ 0.30) o fases no distinguibles → H3/H4 pasan a descriptivas.
- A2 y A4 con distinto número de parámetros → error.

## Reglas que no se rompen

- La small matrix nunca decide nada: solo se mira al final.
- Los umbrales se fijan con las semillas 0–2. Las semillas 10–19 solo se usan para reportar.
- `faer_lambda`, `budget_fraction`, `patience` y el margen de no inferioridad se fijan en el preregistro y no se cambian después de ver resultados.
- `00_make_synthetic.py` y `tests/make_fake_logs.py` generan datos FALSOS: solo sirven para probar que el código corre.
