# Anexo de preregistro · Estudio 4 · réplica en KuaiRand-Pure

Fecha: 2026-10-17 · Commit: el que añade este archivo a git (lo identifica y lo verifica `08_audit.py`)
Preregistros anteriores: `be9f7ff` (Estudio 1), `9524731` (Estudio 2), `2c02476` y `2806c34` (Estudio 3).
Este anexo no modifica nada de ellos. Debe estar commiteado antes de descargar KuaiRand-Pure.

## 1. Por qué existe este anexo

El hallazgo central de los Estudios 1–3 es que, con MF-BPR en KuaiRec, la equidad depende casi solo
de cuántas épocas se entrena: el Gini de prueba baja de forma sostenida al entrenar, y parar antes
(Patience) deja más Gini que entrenar hasta el final (Full). El Estudio 4 comprueba si eso se repite
en un segundo conjunto de datos, con usuarios, periodo y forma de prueba distintos.

Se diseñó después de ver los Estudios 1–3. Por eso solo replica dos resultados ya conocidos, con
reglas fijadas aquí, y usa semillas nuevas.

**Limitación declarada:** KuaiRand-Pure es de la misma plataforma que KuaiRec (Kuaishou, mismo grupo
de autores). La réplica cubre otros usuarios, otro periodo y otra forma de prueba, pero no otro
dominio. Yahoo! R3 (música) queda como trabajo futuro.

## 2. Datos

**Fuente.** KuaiRand-Pure (Gao et al., "KuaiRand: An Unbiased Sequential Recommendation Dataset with
Randomly Exposed Videos", CIKM 2022, DOI 10.1145/3511808.3557624). Archivo `KuaiRand-Pure.tar.gz` del
registro de Zenodo 10439422.

- **Licencia.** La web oficial (kuairand.com) indica **CC BY-SA 4.0**; el registro de Zenodo indica
  **CC BY 4.0**. Se citan las dos y se respeta la más restrictiva (BY-SA).
- **Integridad.** md5 publicado: `0820331067a3784d9691136f772b35a7`. El md5 del archivo descargado se
  calcula y se guarda en el reporte de datos; si no coincide, el estudio no sigue.
- **Tamaños** según la web: 27.285 usuarios, 7.551 videos, 1.436.609 interacciones normales y
  1.186.059 aleatorias. Se reportan los tamaños reales tras cargar los archivos.

**Entrenamiento y validación.** Las dos bitácoras normales (`log_standard_4_08_to_4_21_pure.csv` y
`log_standard_4_22_to_5_08_pure.csv`), solo filas con `is_rand = 0`.

**Prueba.** `log_random_4_22_to_5_08_pure.csv`: exposiciones al azar con la reacción real.

**Positivo (principal).** `play_time_ms / duration_ms > 2`, el mismo criterio que en KuaiRec.
- Se descartan las filas con `duration_ms ≤ 0`.
- Si un par usuario–video aparece varias veces, es positivo si alguna de sus filas lo es.

**Positivo de respaldo, fijado ahora.** Si en la prueba aleatoria queda **menos de 1 positivo por
usuario de prueba en promedio**, todo el estudio (entrenamiento, validación y prueba) usa
`long_view = 1` como positivo. El promedio se calcula sobre los usuarios de prueba que tienen
historial de entrenamiento, antes de cualquier otra exclusión. La decisión la toma el script de
preparación de forma mecánica, antes de cualquier entrenamiento, y queda en el reporte de datos.

**Validación.** Último 10% temporal (por `time_ms`) de los positivos de entrenamiento de cada
usuario, como en KuaiRec.

**Popularidad.** Positivos en entrenamiento; el 20% de videos con más positivos es "popular".

**Exclusiones.**
- Usuarios de prueba que no aparecen en la bitácora de entrenamiento con **ninguna** interacción
  (filas normales con `is_rand = 0` y `duration_ms > 0`): si superan el 1% de los usuarios de prueba,
  el script se detiene. Este tope sirve para detectar errores. *(Enmienda 1.)*
- Usuarios de prueba sin positivos de entrenamiento (con el positivo vigente): se excluyen de
  **todas** las métricas de prueba (NDCG, Gini y cobertura), sin tope, y se reporta cuántos son. Se
  excluyen también del Gini porque, sin positivos, su vector no se entrena y sus listas serían casi
  aleatorias. *(Enmienda 1.)*
- Usuarios de prueba sin ningún positivo en la prueba aleatoria: se excluyen **solo del NDCG** (no
  tiene definición sin positivos). El Gini@10 y la cobertura se calculan sobre **todos** los usuarios
  de prueba con historial de entrenamiento (es decir, con positivos de entrenamiento), tengan o no
  positivos en la prueba: miden la exposición y
  no el acierto, y excluirlos sesgaría la equidad hacia los usuarios más activos. Así H10 y H11 no
  dependen de cuántos usuarios tienen positivos. Este grupo no tiene tope.
- **Piso para el NDCG de prueba:** si menos de 500 usuarios tienen al menos un positivo en la prueba
  (con el positivo que quede tras la regla de respaldo), el NDCG de prueba se reporta solo como
  descriptivo y se declara. H10 y H11 no cambian.
- Pares usuario–video que estén entre los positivos de entrenamiento: se quitan de la prueba.

## 3. Modelo y entrenamiento

MF-BPR con los mismos hiperparámetros del Estudio 1: dimensión 64, Adam, tasa 0,001, lote 8.192, un
negativo uniforme por positivo, `l2_reg` = 1e-4, 200 épocas sin parar, registro por época. No hay
calibración ni selección de hiperparámetros.

- **Semilla piloto:** solo `--timing` con pocas épocas, para comprobar que el código corre y medir
  tiempos. No se entrenan 200 épocas con ella ni se miran sus métricas de prueba.
- **Semillas de evaluación: 40–49**, nunca usadas. Se corren una sola vez, una a la vez, con el
  cargador conectado (se verifica con `pmset -g batt` antes de lanzar) y en el entorno `glpeft`.

## 4. Métricas de prueba (opción A)

- **NDCG@10 (principal de precisión):** para cada usuario se ordenan solo los videos que se le
  mostraron al azar (quitando los pares de entrenamiento) y se mide con sus positivos. Es el
  protocolo usual con pruebas aleatorias.
- **Gini@10 y cobertura (principales de equidad):** sobre el top-10 de todo el catálogo, ocultando
  los videos que cada usuario ya tiene entre sus positivos de entrenamiento, para **todos** los
  usuarios de prueba con historial de entrenamiento (sección 2).
- **Descriptivo:** NDCG@10 sobre el catálogo completo.
- APLT y ARP se registran como secundarias.

## 5. Reglas

- **Patience:** paciencia 10 sobre el NDCG de validación; se usa la mejor época vista.
- **Full:** época 200.

## 6. Hipótesis (semillas 40–49)

- **H10.** Para cada semilla s, ρ_s = Spearman entre la época y el Gini@10 de prueba, contando desde
  la época del máximo Gini de **validación** de esa semilla hasta la época 200. H10 se cumple si la
  mediana de los ρ_s es negativa y un Wilcoxon de una muestra (bilateral, frente a 0) sobre los 10
  valores es significativo. Así cada semilla aporta un solo valor (en el Estudio 1 se juntaron puntos
  que no eran independientes).
- **H11.** El Gini@10 de prueba en la época que usa Patience difiere del de Full (Wilcoxon pareado,
  bilateral, como H1). Se declara **replicada** solo si es significativa **y** va en la misma
  dirección que en KuaiRec: Patience con más Gini que Full.
- **Corrección:** Holm entre H10 y H11, α = 0,05.
- **Réplica del hallazgo central:** H10 y H11 replicadas a la vez.

## 7. Descriptivo (se reporta pase lo que pase)

- NDCG@10 (aleatorio y catálogo completo), Gini, cobertura, APLT y ARP de Patience y Full.
- Qué parte de la bajada del Gini de prueba ocurre antes y después del pico de NDCG de validación.
- La época del pico de NDCG en validación y en prueba (para ver si se repite que validación y prueba
  van en sentidos opuestos, como en KuaiRec).
- La proporción espectral σ₁²/Σσₖ² por época.
- Épocas, segundos y kWh de Patience y Full.
- Tasa de positivos en entrenamiento y en prueba, y qué positivo se usó (ratio > 2 o `long_view`).
- Siempre, en la tabla de datos: usuarios de prueba con historial de entrenamiento, usuarios con al
  menos un positivo en la prueba, positivos por usuario de prueba y si se aplicó el piso de 500.

## 8. Energía

CodeCarbon a nivel de máquina, como en los estudios anteriores; `OPENBLAS_NUM_THREADS=1` y
`VECLIB_MAXIMUM_THREADS=1`; un solo entrenamiento a la vez; cargador conectado. Si alguna corrida se
interrumpe por reposo, sus métricas se mantienen, se declara y su energía se vuelve a medir aparte,
como en el Estudio 3.

## 9. Orden de ejecución

1. Commit de este anexo.
2. Código y prueba con datos sintéticos. Sin la opción del Estudio 4, todo debe comportarse como antes.
3. Descarga, comprobación del md5 y preparación de datos (decide el positivo principal o el de
   respaldo).
4. Medición de tiempos con la semilla piloto (`--timing`).
5. Semillas 40–49, una sola vez.
6. Pruebas H10 y H11, figuras y auditoría.

## 10. Costo estimado

11 corridas de MF (1 piloto corta y 10 de 200 épocas), del orden de 3 minutos cada una: menos de una
hora. Se medirá con la piloto antes de lanzar las de evaluación.

## 11. Enmiendas

**Enmienda 1 (2026-10-18), a la sección 2 (exclusiones).**

*Texto registrado en el commit `e279422`:* "Usuarios de prueba sin positivos de entrenamiento: se
excluyen. Si superan el 1% de los usuarios de prueba, el script se detiene (el mismo tope que en
KuaiRec)."

*Por qué se cambia.* El tope venía de KuaiRec, donde los usuarios de prueba (small matrix) eran un
subconjunto de los de entrenamiento (big matrix): superarlo indicaba un error del código. En
KuaiRand las exposiciones aleatorias llegaron a todos los usuarios, también a los muy poco activos,
así que es esperable que algunos no tengan ningún positivo en el periodo normal. Es una propiedad de
los datos, no un error.

*Cuándo se decidió.* Después de ver solo conteos de datos, los de `results/18_data_report.json` y los
mismos conteos con el positivo de respaldo; antes de entrenar cualquier modelo o calcular cualquier
métrica de modelo. Los conteos que se vieron:

| | ratio > 2 | `long_view` (vigente) |
|---|---|---|
| Usuarios de prueba | 27.285 | 27.285 |
| Con positivos de entrenamiento | 9.950 | 26.165 |
| Sin positivos de entrenamiento | 17.335 (63,5%) | 1.120 (4,1%) |
| Con al menos un positivo en la prueba | 1.334 | 17.760 |
| Positivos de prueba por usuario con historial | 0,21 | 3,75 |
| Tasa de positivos (normal / aleatoria) | 1,2% / 0,3% | 33,7% / 8,7% |

Además: md5 correcto; 1.436.609 filas normales y 1.186.059 aleatorias; 28.874 y 36.920 filas con
`duration_ms ≤ 0` descartadas.

*Qué cambia.* El tope del 1% se mantiene con su propósito original (detectar errores) pero se aplica
a los usuarios de prueba que no aparecen en la bitácora de entrenamiento con ninguna interacción. Los
usuarios sin positivos de entrenamiento se excluyen de todas las métricas de prueba, sin tope, y se
reporta cuántos son.

*Limitación que se declara.* Por la regla de respaldo registrada (con ratio > 2 quedan 0,21
positivos por usuario de prueba), el positivo efectivo del Estudio 4 es `long_view` y no ratio > 2
como en KuaiRec. La réplica estudia el mismo fenómeno con un positivo distinto.

## 12. Qué se reporta pase lo que pase

Las dos hipótesis, las 10 semillas, el positivo usado, los usuarios excluidos y todo el descriptivo.
Si el hallazgo no se replica, ese es el resultado. Cualquier cambio posterior a este commit se
reporta como desviación del protocolo.
