# GreenFair-KuaiRec

¿Entrenar menos vuelve más injusto al recomendador? Y si es así, ¿se puede evitar?

Proyecto nuevo, separado del anterior (`GreenLifePEFT-MRS`). Reutiliza de él solo lo que tenía una función real: STL, el Gini corregido, el modelo MF-BPR, la idea de GES y el LoRA por fase (ahora corregido).

| Estudio | Protocolo | Semillas | Resultado |
|---|---|---|---|
| 1 · reglas de parada | `PREREGISTRO.md` (commit `be9f7ff`, 2026-09-28) | calibración 0–2, evaluación 10–19 | Parar antes vuelve más injusto al modelo; ninguna regla lo evita |
| 2 · FAER v2 | `PREREGISTRO_ANEXO_FAERv2.md` (commit `9524731`, 2026-10-05) | calibración 0–9, evaluación 20–29 | FAER v2 no supera a FAER v1 ni a la corrección en época fija |
| 3 · prueba de frontera | `PREREGISTRO_ANEXO_ESTUDIO3.md` (commit `2c02476`, enmienda 1 en `2806c34`, 2026-10-13) | selección 0–4, evaluación 30–39 | PopNeg, ReSN y PRISM bajan el Gini a 28 épocas, pero ninguno supera la frontera energía–equidad de BPR (H9 falla en los tres; PRISM por poco) |
| 4 · réplica en KuaiRand-Pure | `PREREGISTRO_ANEXO_ESTUDIO4.md` (commit `e279422`, enmienda 1 en `f93c313`, 2026-10-18) | piloto 0 (solo tiempos), evaluación 40–49 | Se replica el hallazgo central: ρ(época, Gini) mediana −1,000 (H10) y Patience con +0,063 de Gini frente a Full (H11). Además, con prueba aleatoria la precisión no cae al entrenar |
| 5 · FAER-S (selección de checkpoint) | `PREREGISTRO_ANEXO_ESTUDIO5.md` (commit `3a22645`, 2026-11-30) | evaluación 50–59 (nuevas) | FAER-S baja el Gini −0,0012 [IC −0,0023, −0,0003] con la misma energía que Patience, pero H12 no llega a significancia (p = 0,0625: solo 5 de 10 semillas cambian de checkpoint). H13 pasa (NDCG −0,67%, IC [−1,24%, −0,19%]). En KuaiRand (ya observado): −0,0032, p = 0,008 |
| 6 · acoplamiento carbono–equidad | `PREREGISTRO_ANEXO_ESTUDIO6.md` (commit `9e3afff`, 2026-11-30) | 50–59 (principal), KuaiRand 40–49, KuaiRec 10–19 (exploratorio) | En MF de KuaiRec, H14–H15 no son evaluables (GES para igual en todos los países en 9 de 10 semillas: el costo por época de MF es muy pequeño para que el umbral dependa de la red). Donde el costo por época es mayor, la equidad sí depende del país: LightGCN (exploratorio) ρ = +0,97 y 0,053 más de Gini en Sudáfrica que en Noruega; KuaiRand ρ = +0,82, +0,016 (p_Holm = 0,0625, 6 evaluables). FAER, GES-norm y Patience son idénticos en los 16 países (H16) |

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

### Estudio 3

| Paso | Archivo | Entra | Sale |
|---|---|---|---|
| Entrenar una variante | `03_train_log.py --study3 --variant … --hp … --seed …` (lo lanza `run_study3.sh select|eval`) | `dataset.npz` | `logs_v3/{variante}_hp{valor}_seed{s}.csv` |
| Selección (semillas 0–4) | `14_study3_select.py` | logs_v3 (solo validación) | `14_selection.json` |
| H8 y H9 (semillas 30–39) | `15_study3_evaluate.py` | logs_v3, `14_selection.json` | `15_tests.json`, `15_table.csv`, `15_frontier_per_seed.csv` |
| Tabla para el artículo | `17_study3_paper_table.py` | lo anterior y `logs_v3_energy_rerun/` | `paper/table_study3.csv` / `.md`, `17_energy_sensitivity.csv` |

Apoyo: `study3.py` (nombres de corridas y la frontera de `bpr`), `tests/make_fake_logs_v3.py` (logs falsos para probar 14 y 15).

### Estudio 4

| Paso | Archivo | Entra | Sale |
|---|---|---|---|
| Datos | `18_prepare_kuairand.py` | `data/kuairand_pure/KuaiRand-Pure.tar.gz` (md5 verificado) y sus CSV | `data/processed_kuairand/dataset.npz`, `18_data_report.json` |
| Entrenar una semilla | `19_train_kuairand.py` (lo lanza `run_study4.sh`, que comprueba la corriente) | `dataset.npz` | `logs_v4/mf_seed{s}.csv` |
| H10 y H11 | `20_study4_evaluate.py` | logs_v4 | `20_tests.json`, `20_table.csv` |
| Tabla para el artículo | `21_study4_paper_table.py` | lo anterior | `paper/table_study4*.csv`, `paper/table_study4.md` |

Apoyo: `study4.py` (métricas por época: NDCG entre los videos aleatorios, Gini y cobertura sobre todo el catálogo), `tests/make_fake_kuairand.py` (KuaiRand falso para probar). KuaiRand-Pure se descarga de Zenodo (registro 10439422) y no se versiona; licencia CC BY-SA 4.0 según su `LICENSE` y la web, CC BY 4.0 según Zenodo.

### Estudio 5

| Paso | Archivo | Entra | Sale |
|---|---|---|---|
| Regla FAER-S | `faer_s.py` (`--selftest`) | un log por época | época de Patience y época elegida |
| Entrenar | `03_train_log.py --study5` (lo lanza `run_study5.sh`, que comprueba la corriente) | `dataset.npz` | `logs_v5/mf_seed{50..59}.csv` |
| H12 y H13 | `22_study5_evaluate.py` | logs_v5 (y logs_v4, descriptivo) | `22_tests.json`, `22_table.csv`, `22_per_seed.csv`, `22_price_country.csv`, `paper/table_study5.md` |

Apoyo: `tests/make_fake_logs_v5.py` (logs falsos para probar 22 y 23).

### Estudio 6

| Paso | Archivo | Entra | Sale |
|---|---|---|---|
| GES por país y H14–H16 | `23_study6_country.py` | logs_v5, logs_v4, logs (10–19), `04_calibration.json`, intensidades en `config.yaml → study6` | `23_tests.json`, `23_per_seed*.csv`, `figures/C7_carbon_fairness.*`, `paper/table_study6.md` |

El exploratorio previo es `099_country_carbon.py` (figuras en `results/country/`).

### Figuras y auditoría

| Archivo | Qué hace |
|---|---|
| `07_figures_phases123.py`, `08_paper_figures.py` | Figuras de datos, ciclo de vida y protocolo (fases 1–3) |
| `09_results_figures.py` | Figuras de resultados R1–R8 en `results/figures/` (PNG, PDF y el CSV de cada una). R8 es la del Estudio 2 |
| `08_audit.py` | Auditoría de solo lectura de los cuatro estudios → `results/08_audit.json` |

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
6. **Exploratorios, no preregistrados:** la sensibilidad de GES a la escala de energía (R6), la parada con meta de equidad (R4) y la regla GES del código publicado (`16_ges_code_version.py`).

### Estudio 3

7. **Enmienda 1 del anexo (antes de cualquier corrida de selección o evaluación).** La regla de respaldo de la selección pasó de "el de menor Gini" a "el elegible más cercano a la frontera", tras verla elegir siempre el valor más agresivo en la prueba con logs falsos. Está en la sección 12 del anexo (commit `2806c34`).
8. **Las corridas 49 y 50 de la evaluación se interrumpieron por reposo; sus métricas se mantienen; su energía se volvió a medir en una corrida separada, sin cambiar ningún test.** La Mac pasó a batería a las 19:56 del 2026-10-13 y entró en reposo durante `resn` semilla 39 (corrida 49) y `prism` semilla 39 (corrida 50); `caffeinate -s` solo impide el reposo con corriente. La energía se volvió a medir el 2026-10-17 con corriente, en `results/logs_v3_energy_rerun/` (opción `--energy-rerun`), y solo se usa en lo descriptivo, que se reporta en tres versiones (original, sin la semilla 39, con la re-medición; `17_energy_sensitivity.csv`). La re-medición de PRISM reproduce sus métricas (diferencia máxima 1,9×10⁻⁵); la de ReSN no (siguiente punto). Durante la re-medición había otras aplicaciones abiertas (navegador y Discord, ~50% de una CPU).
9. **ReSN no es determinista en la GPU.** Dos corridas de la misma semilla divergen desde la época 2 (comprobado también con una semilla de selección, sin reposo: diferencia 0,10 en la época 28). BPR y PRISM sí se reproducen (~10⁻⁹). Los resultados de ReSN son los de las corridas oficiales y su variabilidad entre semillas ya incluye esta fuente de azar.
10. **Advertencias de la selección.** `popneg` se eligió con β = 1 y las cinco semillas de selección "fuera de la frontera" (su ventaja en validación, +67,8% frente a +67,2% de β = 0,75, se midió contra `bpr` en la época 200). B2 = 82 es inestable: la curva de NDCG de validación de `bpr` es casi plana entre las épocas 45 y 100 y el pico por semilla va de la 37 a la 109.
11. **Alcance:** solo MF-BPR; las semillas 0–4 ya se habían usado para calibrar en los Estudios 1 y 2 (aquí solo eligen hiperparámetros, con validación); la small matrix ya se había observado.

### Estudio 4

12. **El positivo efectivo es `long_view`, no ratio > 2 como en KuaiRec.** Lo decidió la regla de respaldo registrada: con ratio > 2 quedaban 0,21 positivos por usuario de prueba (mínimo 1). La réplica estudia el mismo fenómeno con un positivo distinto.
13. **Enmienda 1 del anexo (exclusiones), decidida tras ver solo conteos de datos y antes de entrenar.** El tope del 1% pasó a aplicarse a los usuarios de prueba sin ninguna interacción de entrenamiento (226 de 27.285, 0,83%: pasa). Los 1.120 usuarios de prueba sin positivos de entrenamiento se excluyeron de todas las métricas de prueba, sin tope.
14. **Catálogo de 7.344 videos, no 7.551.** Los archivos tienen 7.583 videos; 239 solo aparecen en filas con `duration_ms ≤ 0`, que el anexo manda descartar (28.874 filas normales y 36.920 aleatorias).
15. **Misma plataforma que KuaiRec** (Kuaishou, mismo grupo de autores): la réplica cubre otros usuarios, otro periodo y otra forma de prueba, pero no otro dominio. Yahoo! R3 queda como trabajo futuro.
16. **La semilla piloto (0) solo se usó con `--timing`** (5 épocas, sin guardar ni mostrar métricas de prueba).

### Estudios 5 y 6

17. **Estudio 5 · el piso de 0,95 se eligió tras una simulación exploratoria con las semillas 10–19** (también se probó 0,98). Por eso la confirmación usa semillas nuevas (50–59). Con la regla principal, las semillas 10–19 daban −0,0006 (p = 0,125). Todo está declarado en el anexo.
18. **Estudio 5 · H12 no puede ser significativa si menos de 6 semillas cambian de checkpoint.** El Wilcoxon de 5 diferencias distintas de cero tiene p mínimo de 0,0625, y eso fue justo lo que pasó: 5 de 10 semillas, todas con menos Gini. No se cambia la conclusión: H12 no se cumple.
19. **Estudio 5 · LightGCN no se corrió** (el anexo lo declara).
20. **Estudio 5 · el log de entrenamiento imprime el Gini de prueba cada 10 épocas.** Algunas de esas líneas se vieron al comprobar el avance, antes de escribir el anexo del Estudio 6. Nunca se calculó una parada de GES antes de commitear ese anexo (la auditoría compara las horas).
21. **Estudio 6 · el resultado principal es "no evaluable", el caso previsto en el anexo.** Solo la semilla 50 tiene paradas distintas entre países (ρ = −0,80). La evidencia de que la equidad depende del país viene de conjuntos ya observados: LightGCN 10–19 y KuaiRand 40–49. Debe presentarse como exploratoria o secundaria, no como confirmada.
22. **`099_country_carbon.pY` se renombró a `.py`** (commit `3a22645`). `03_train_log.py` ganó la opción `--study5`; con las opciones por defecto no cambia nada (la auditoría lo avisa como "solo opciones nuevas").

