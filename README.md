# GreenFair-KuaiRec

¿Entrenar menos vuelve más injusto al recomendador? Y si es así, ¿se puede evitar?

Proyecto nuevo, separado del anterior (`GreenLifePEFT-MRS`). Reutiliza de él solo lo que tenía una función real: STL, el Gini corregido, el modelo MF-BPR, la idea de GES y el LoRA por fase (ahora corregido).

| Estudio | Protocolo | Semillas | Resultado |
|---|---|---|---|
| 1 · reglas de parada | `PREREGISTRO.md` (commit `be9f7ff`, 2026-09-28) | calibración 0–2, evaluación 10–19 | Parar antes vuelve más injusto al modelo; ninguna regla lo evita |
| 2 · FAER v2 | `PREREGISTRO_ANEXO_FAERv2.md` (commit `9524731`, 2026-10-05) | calibración 0–9, evaluación 20–29 | FAER v2 no supera a FAER v1 ni a la corrección en época fija |

## Fases y archivos

### Estudio 1

| Fase | Archivo | Entra | Sale |
|---|---|---|---|
| 1–2 Datos y protocolo | `01_prepare_data.py` | `big_matrix.csv`, `small_matrix.csv` | `dataset.npz`, `01_data_report.json` |
| 3 Ciclo de vida | `02_lifecycle_phase.py` | `item_daily_features.csv` | `phases.csv`, `02_phase_gates.json` |
| 4 Entrenar y registrar | `03_train_log.py` | `dataset.npz` | `logs/{modelo}_seed{s}.csv` + `.npy` |
| 5 Reglas de parada | `04_stopping_rules.py` | logs | `04_stops.csv`, `04_sweep.csv`, `04_calibration.json` |
| 5b Brazos A0–A5 | `06_lifecycle_arms.py` | `dataset.npz`, `phases.csv` | `06_arms.csv`, `06_arms_tests.json` |
| 6 Evaluación | `05_evaluate.py` | todo lo anterior | `05_tests.json`, `05_table.csv`, `fig1_*.png`, `fig2_*.png` |
| Exploratorio | `10_ges_energy_scale.py` | logs (semillas 10–19) | `exploratory_ges_energy_scale.csv` (figura R6) |

### Estudio 2

| Paso | Archivo | Entra | Sale |
|---|---|---|---|
| Entrenar con corrección | `03_train_log.py --v2` (usa `faer_v2.py`) | `dataset.npz` | `logs_v2/mf_seed{s}.csv` con las métricas de cada α |
| Calibración y reglas | `12_faer_v2_rules.py` | logs_v2 | `12_calibration.json`, `12_stops.csv` |
| Pruebas H5–H7 | `13_faer_v2_evaluate.py` | `12_stops.csv` | `13_tests.json`, `13_table.csv` |

### Figuras y auditoría

| Archivo | Qué hace |
|---|---|
| `07_figures_phases123.py`, `08_paper_figures.py` | Figuras de datos, ciclo de vida y protocolo (fases 1–3) |
| `09_results_figures.py` | Figuras de resultados R1–R8 en `results/figures/` (PNG, PDF y el CSV de cada una). R8 es la del Estudio 2 |
| `08_audit.py` | Auditoría de solo lectura de los dos estudios → `results/08_audit.json` |

Archivos de apoyo: `common.py` (métricas, una sola definición para todo el proyecto), `models.py` (MF, LightGCN, LoRA real), `config.yaml` (todos los parámetros).

## Cómo ejecutar

```bash
pip install -r requirements.txt
bash smoke_test.sh          # 1) prueba con datos falsos del Estudio 1: debe terminar sin errores
# 2) copia los CSV reales de KuaiRec a data/kuairec/
# 3) escribe y commitea el preregistro ANTES de este paso
bash run_all.sh
```

En Mac, CodeCarbon necesita permisos para leer `powermetrics`. Si en su log dice que estima con TDP en vez de medir, la energía no es real: arréglalo antes de las corridas finales.

En git se versionan las curvas por época (`results/logs*/*.csv`, `*_meta.json`, `emissions.csv`). Los `.npy` con el NDCG por usuario (~50 MB) no: se regeneran con `03_train_log.py` y solo los usa la prueba por usuario de `05_evaluate.py`.

## Controles que detienen el pipeline si algo está mal

- Pares repetidos entre train y test → error.
- Usuarios de prueba sin historial en train → error (el fallo del proyecto anterior).
- Popularidad no supera a Aleatorio → aviso.
- Fase correlacionada con popularidad (|ρ| ≥ 0.30) o fases no distinguibles → H3/H4 pasan a descriptivas.
- A2 y A4 con distinto número de parámetros → error.

## Reglas que no se rompen

- La small matrix nunca decide nada: solo se mira al final.
- Estudio 1: los umbrales se fijan con las semillas 0–2; las semillas 10–19 solo se usan para reportar.
- Estudio 2: α* y τ se fijan con las semillas 0–9; las semillas 20–29 solo se usan para reportar.
- `faer_lambda`, `budget_fraction`, `patience`, el margen de no inferioridad y el bloque `faer_v2` se fijan en el preregistro y no se cambian después de ver resultados.
- `00_make_synthetic.py` y `tests/make_fake_logs.py` generan datos FALSOS: solo sirven para probar que el código corre.

## Desviaciones y aclaraciones del protocolo (declarar en el artículo)

`08_audit.py` las comprueba y las deja escritas en `results/08_audit.json`.

1. **Estudio 2 · la calibración usada no es la que quedó commiteada antes de evaluar.** El commit `2873b2e` ("calibración fijada (semillas 0-9)", 2026-10-05 23:41) se hizo cuando solo había terminado la semilla 0, y guardó α* = 0,25 y un presupuesto de 37,5 épocas. La calibración que se usó (α* = 0,5; 27,7 épocas) se calculó con las diez semillas el 2026-10-06 08:41, en la misma ejecución de `12_faer_v2_rules.py` que aplicó las reglas a las semillas 20–29. Lo que sí se puede verificar: las diez corridas de calibración terminaron a las 00:33, siete horas antes de que empezara la primera semilla de evaluación (07:44); el código de calibración no cambió desde el commit `f21b36f` (23:31 del día anterior); solo lee validación de las semillas 0–9; y la auditoría la recalcula desde esos logs y obtiene los mismos valores. La calibración estaba determinada antes de evaluar, pero no quedó registrada en git como exige el anexo.
2. **Estudio 1 · tasa de aprendizaje de LightGCN.** El texto de `PREREGISTRO.md` dice "lr 0.001" para los dos modelos; LightGCN se entrenó con 0,005 (`lr_by_model`), valor que ya estaba en el `config.yaml` del mismo commit de preregistro (`be9f7ff`). No cambió después; el texto era impreciso.
3. **Fecha y commit de los preregistros.** La línea `Fecha: ____ · Commit: ____` de ambos documentos se rellenó al cerrar los estudios, a partir del historial de git. Es la única línea que cambió respecto a la versión registrada (la auditoría lo comprueba).
4. **Estudio 1 · filas de CodeCarbon descartadas.** Dos corridas de prueba de `mf_s10` y `mf_s11` con Python 3.13 quedaron en `emissions.csv` y no se usan; las corridas reportadas son todas de Python 3.10.
5. **Estudio 2 · LightGCN no se corrió** (el anexo lo permite si se declara).
6. **Exploratorios, no preregistrados:** la sensibilidad de GES a la escala de energía (R6) y la parada con meta de equidad (R4).
