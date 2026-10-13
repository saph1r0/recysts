# Anexo de preregistro · Estudio 3 · la prueba de frontera

Fecha: 2026-10-13 · Commit: el que añade este archivo a git (lo identifica y lo verifica `08_audit.py`)
Preregistros anteriores: `be9f7ff` (Estudio 1) y `9524731` (Estudio 2). Este anexo no modifica nada de ellos.
Debe estar commiteado antes de cualquier corrida con las semillas 30–39.

## 1. Por qué existe este anexo (transparencia)

Los Estudios 1 y 2 mostraron que decidir **cuándo** parar no mejora la equidad: todas las reglas
eligen un punto de la misma trayectoria. El Estudio 3 pregunta si cambiar **cómo** se entrena
permite entrenar poco sin volverse injusto.

Este diseño se escribió **después** de ver los Estudios 1 y 2 y de revisar sus anomalías
(`INCONSISTENCIAS.md`). Tres de ellas cambiaron el diseño y se declaran aquí:

| Hallazgo de los estudios anteriores | Decisión en el Estudio 3 |
|---|---|
| El NDCG de validación y el de prueba se mueven en sentidos opuestos: la small matrix premia la popularidad | No se compara el NDCG a presupuesto fijo. Se compara contra la frontera de `bpr` **al mismo Gini** (H9), y se reporta con NDCG de prueba y de validación |
| En el Estudio 1 "al mismo presupuesto" no se cumplió | El presupuesto es una época fija, igual para todos los brazos. No se afirma "mismo presupuesto" sin reportar épocas, segundos y kWh reales de cada brazo |
| La mayor parte de la mejora de equidad de `bpr` ocurre después de su pico de validación | Se añade un presupuesto secundario en ese pico (B2) y la figura lo marca |

Limitaciones conocidas de antemano: la small matrix ya se observó en los Estudios 1 y 2; las
semillas 0–4 ya se usaron para calibrar en ellos (aquí solo eligen hiperparámetros, con validación);
solo se estudia MF-BPR.

## 2. Datos y modelo

Idénticos a los Estudios 1 y 2: KuaiRec, entrenamiento con la big matrix, prueba con la small
matrix, positivo = watch_ratio > 2, misma validación temporal (último 10% por usuario), misma
definición de popularidad (positivos en entrenamiento).

- **Modelo:** MF-BPR, dimensión 64, Adam, tasa de aprendizaje 0,001, lote 8192, un negativo por
  positivo, 200 épocas sin parar, registro por época de validación y prueba (como el Estudio 1).
- **LightGCN queda fuera** por costo. Se declara como limitación.
- **Semillas de selección:** 0–4. **Semillas de evaluación:** 30–39, nunca usadas, corridas una sola vez.
- **Métricas:** NDCG@10 y Gini@10 (principales); cobertura, APLT, ARP y proporción espectral (secundarias).

## 3. Brazos

Todos comparten datos, modelo, optimizador, tasa de aprendizaje y número de épocas. Cada brazo
cambia una sola cosa respecto a `bpr`, salvo `prism`, que cambia dos (por eso existe `bpr_nol2`).

| Brazo | Qué cambia | Hiperparámetro y grilla |
|---|---|---|
| `bpr` | Nada: es el MF-BPR del Estudio 1 (negativos uniformes, `l2_reg` = 1e-4). Da la trayectoria de referencia | — |
| `bpr_nol2` | `l2_reg` = 0. **Control** de `prism`, no es un método candidato | — |
| `popneg` | Los negativos se muestrean según la popularidad | `beta_pop` ∈ {0,25; 0,5; 0,75; 1} |
| `resn` | Se suma el regularizador de ReSN a la pérdida | `lambda_resn` ∈ {1e-4; 1e-3; 1e-2; 1e-1; 0,5; 1; 5} |
| `prism` | Inicialización PRISM de los vectores de los videos y `l2_reg` = 0 | `alpha_prism` ∈ {0,25; 0,5; 0,75; 1} |

Las grillas no se cambian después de este commit.

### 3.1 `popneg` · negativos por popularidad

Probabilidad de elegir el video j como negativo: p(j) ∝ (pos_j + 1)^`beta_pop`, con pos_j = positivos
de j en entrenamiento. Un negativo por positivo, sin filtrar los positivos del usuario (igual que el
muestreo uniforme actual). Con `beta_pop` = 0 sería el muestreo uniforme de `bpr`.

Decisiones propias (no hay una fuente única):
- La forma p(j) ∝ popularidad^β y la grilla.
- El "+1", para que los videos sin positivos también puedan salir como negativos.

### 3.2 `resn` · regularizador de norma espectral

Fuente: Lin et al., WSDM 2025 (arXiv 2404.12008), ecuación 5, y su código
(https://github.com/LIN452/ReSN, commit `a190a07`, `src/models/recommenders.py`).

Pérdida de cada lote = BPR + `l2_reg` · L2 + `lambda_resn` · ‖U Vᵀ q‖², con

  q = sg( V Uᵀ e ) / ‖V Uᵀ e‖

donde U y V son los vectores de todos los usuarios y todos los videos, e es un vector de unos y
sg(·) indica que por q no pasa gradiente. Es la ecuación 5 del artículo:
‖U Vᵀ V Uᵀ e‖² / ‖V Uᵀ e‖². Se calcula con productos matriz-vector, sin construir la matriz de puntajes.

El artículo (sección 4.2) argumenta que con BPR el regularizador equivale a esta misma fórmula
cuando los vectores de los videos están centrados cerca del origen. Por eso se aplica tal cual.

Decisiones propias:
- **Puntajes crudos.** El artículo penaliza "antes de la función de activación"; el código de los
  autores aplica una sigmoide. Se sigue el artículo.
- **Sin gradiente en q** (`stop_gradient`). Está en el código, no en el artículo. Se sigue el código.
- **Todos los usuarios en cada lote.** El código usa un lote de usuarios; la ecuación, todos.
- **Base distinta a la de los autores.** Ellos entrenan con error cuadrático, 4 negativos y
  dimensión 256; aquí, BPR, 1 negativo y dimensión 64. La grilla de `lambda_resn` es la del
  apéndice C.2 del artículo, sin cambios, aunque su escala no está garantizada para esta pérdida.

### 3.3 `prism` · inicialización que codifica la popularidad

Fuente: Loveland et al., KDD 2025 (arXiv 2505.11318), ecuación 4 y sección 5.1. No se encontró
código oficial.

Vector inicial del video i:

  v_i = ( `alpha_prism` · ln(d_i + 2) + (1 − `alpha_prism`) ) · v_i⁰ / ‖v_i⁰‖

con d_i = positivos de i en entrenamiento y v_i⁰ el vector de la inicialización habitual de este
proyecto con la misma semilla. Siguiendo la sección 5.1, se entrena sin regularización (`l2_reg` = 0).

Decisiones propias:
- **PRISM con BPR.** El artículo lo evalúa con otras pérdidas (SSM, DirectAU, MAWU); con BPR es una
  extensión no validada por sus autores.
- **`l2_reg` = 0** como equivalente a "eliminar el weight decay", y el control `bpr_nol2` para
  separar el efecto de la inicialización del de quitar la regularización.
- **Los usuarios conservan la inicialización habitual.** La ecuación 4 solo habla de los videos.
- **Vector base v_i⁰** normal con desviación 0,1 (el del proyecto), no Xavier uniforme como en el artículo.
- **Logaritmo natural.** El artículo escribe "log" sin indicar la base.
- **La grilla de `alpha_prism`.** El artículo usa α = 1 en sus resultados principales y no publica una grilla.

## 4. Presupuestos

- **B = 28 épocas (principal).** Es el presupuesto calibrado en el Estudio 2 (27,7 → 28).
- **B2 (secundario)** = época en que el NDCG de validación de `bpr`, promediado sobre las semillas
  0–4, alcanza su máximo. Se fija en `results/14_selection.json` antes de evaluar.

Todos los brazos se leen en la misma época. "Mismo presupuesto" significa mismo número de épocas;
los segundos y kWh de cada brazo hasta esa época se reportan, porque un método puede costar más por época.

## 5. La frontera de `bpr`

Para una semilla s y un par de columnas (Gini, NDCG) del mismo conjunto (prueba o validación):

1. p_s = época en que el Gini de **validación** de `bpr` es máximo en esa semilla. Antes de p_s el
   modelo es casi aleatorio y su Gini bajo no es equidad; la frontera empieza en p_s.
2. Dado el Gini de un método, G_m, se busca e* = primera época ≥ p_s en que el Gini de `bpr` ≤ G_m.
3. N_ref = NDCG de `bpr` en ese punto, con interpolación lineal en el Gini entre e* − 1 y e*
   (también da una época fraccionaria, que se usa para la energía).
4. Casos límite, fijados de antemano:
   - Si el Gini de `bpr` en p_s ya es ≤ G_m (el método está más concentrado que `bpr` en toda su
     frontera), la referencia es `bpr` en p_s, sin interpolar.
   - Si `bpr` nunca alcanza G_m en 200 épocas, la referencia es `bpr` en la época 200 y la semilla
     se marca como "fuera de la frontera". El número de semillas en este caso se reporta siempre,
     por método, en la tabla principal de resultados (aunque sea 0).

Diferencia relativa de la semilla: r_s = (N_m − N_ref) / N_ref. Si r_s > 0, el método tiene más
NDCG que `bpr` cuando `bpr` llega a la misma equidad.

## 6. Selección de hiperparámetros (solo semillas 0–4, solo validación)

Para cada brazo con grilla y cada valor:

1. Se calcula r_s en **validación** (Gini y NDCG de validación, época B) para las semillas 0–4, y su media.
2. Son elegibles los valores cuyo Gini de validación medio en la época B es menor que el de `bpr`.
3. Se elige el valor elegible con mayor r medio, si es positivo. Empates: menor Gini de validación.
4. Si ningún valor elegible tiene r medio positivo, se elige el elegible **más cercano a la frontera**
   (el de mayor r medio, es decir, el que menos NDCG de validación pierde frente a `bpr` al mismo
   Gini) y se declara que ningún valor superó la frontera de validación. *(Enmienda 1.)*
5. Si no hay ningún valor elegible (ninguno baja el Gini de validación respecto a `bpr`), se elige el
   de menor Gini de validación medio en la época B y se declara. *(Enmienda 1.)*

Todas las corridas de selección se entrenan las 200 épocas completas, igual que las de evaluación,
aunque la selección solo lea la época B. La misma selección sirve para B y para B2. No se usa el criterio "NDCG de validación ≥ 98%" del
Estudio 2, porque allí no restringió nada. Ninguna columna `test_*` interviene.

`14_study3_select.py` se niega a escribir `results/14_selection.json` si falta alguna corrida de
selección o si alguna está incompleta. El archivo se commitea **antes** de correr las semillas 30–39.

## 7. Hipótesis (semillas 30–39; cada método frente a `bpr`)

Métodos candidatos: `popneg`, `resn`, `prism`, cada uno con su hiperparámetro elegido.

- **H8.** En la época B, el método tiene menor Gini@10 de prueba que `bpr`.
  Wilcoxon pareado bilateral sobre las 10 semillas; Holm entre los tres métodos; α = 0,05.
  Se apoya si p_Holm < 0,05 y la diferencia media es negativa.
- **H9 (frontera, la decisiva).** Con el Gini y el NDCG de **prueba** en la época B, el límite
  inferior del IC 95% bootstrap (2.000 remuestreos sobre semillas) de r_s es mayor que −2%.
- **Éxito de un método = H8 y H9 a la vez.**

Secundarias (se reportan con las mismas pruebas; no deciden el éxito):
- H9 con el Gini y el NDCG de **validación**.
- H8 y H9 en el presupuesto B2.
- `prism` frente a `bpr_nol2` (Gini en la época B y frontera de `bpr_nol2`), para atribuir el efecto.
- `bpr_nol2` frente a `bpr`.
- Cobertura, APLT, ARP y proporción espectral en la época B.

Descriptivo:
- Época e* y kWh que `bpr` necesita para alcanzar el Gini del método, frente a la época B y los kWh
  del método: "la misma equidad con X% de la energía".
- Épocas, segundos y kWh reales de cada brazo hasta B y hasta B2.
- Trayectoria completa de 200 épocas de cada brazo.

Figura **R9**: Gini y NDCG de prueba frente a la energía de `bpr` (media de semillas, una curva por
época), con cada método en la época B y en B2 superpuesto, y el pico de validación de `bpr` marcado.

## 8. Energía

CodeCarbon a nivel de máquina, como en los Estudios 1 y 2. Entorno `glpeft` (Python 3.10),
`OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, **un solo entrenamiento a la vez**. La energía
por brazo se reporta solo con las semillas de evaluación. Se reporta aparte la energía total de la
búsqueda de hiperparámetros (semillas 0–4), porque también es un costo del método.

## 9. Orden de ejecución y compromisos

1. Commit de este anexo.
2. Código y prueba de humo con datos sintéticos o logs falsos. El comportamiento sin `--study3` debe
   quedar idéntico al de los Estudios 1 y 2.
3. Medición de tiempos con pocas épocas.
4. Corridas de selección (semillas 0–4), `14_study3_select.py`, revisión y commit de
   `results/14_selection.json`.
5. Corridas de evaluación (semillas 30–39), una sola vez, en un solo bucle.
6. `15_study3_evaluate.py`, figura R9 y auditoría de `logs_v3/`.

La auditoría comprobará, entre otras cosas: que este anexo y `14_selection.json` se commitearon
antes de la primera corrida de evaluación; que la selección usada es la commiteada y se reproduce
desde los logs de las semillas 0–4; que la selección no lee `test_*`; y que `bpr` con las semillas
0–2 reproduce las curvas del Estudio 1.

## 10. Costo estimado

| Bloque | Corridas | Tiempo aproximado |
|---|---|---|
| Selección: 17 configuraciones (`bpr`, `bpr_nol2`, 4 de `popneg`, 7 de `resn`, 4 de `prism`) × 5 semillas | 85 | ~4,6 h |
| Evaluación: 5 brazos × 10 semillas | 50 | ~2,7 h |
| **Total** | **135** | **~7,3 h** |

Estimado con el tiempo medido de una corrida de MF del Estudio 1 (195 s, 0,00051 kWh): unos
0,07 kWh en total. `resn` añade cálculo por lote y puede tardar más; se medirá antes de lanzar las
corridas largas y la cifra real se reportará.

## 11. Qué se reporta pase lo que pase

Todos los brazos, los dos presupuestos, las 10 semillas, la versión de prueba y la de validación de
H9, las semillas "fuera de la frontera", el control `bpr_nol2` y cualquier hipótesis que no se
cumpla. Si ningún método supera la frontera, ese es el resultado. Cualquier cambio posterior a este
commit se reporta como desviación del protocolo.

## 12. Enmiendas

**Enmienda 1 (2026-10-13), a la sección 6, antes de cualquier corrida con datos reales.**
El texto registrado en el commit `2c02476` decía: "Si ningún valor elegible tiene r medio positivo,
se elige el de menor Gini de validación medio en la época B (entre todos los valores)".
Al probar el código con logs falsos (datos sintéticos, `tests/make_fake_logs_v3.py`) se vio que esa
regla de respaldo elige siempre el valor más agresivo de la grilla, que es el más alejado de la
frontera y el que menos opciones tiene de cumplir H9: el método no tendría una oportunidad justa.
Se cambia por "el elegible más cercano a la frontera" (punto 4) y se deja el menor Gini solo para el
caso en que no haya ningún valor elegible (punto 5).
En el momento de la enmienda no se había ejecutado ninguna corrida de selección ni de evaluación
(`results/logs_v3/` no existía); solo, después de redactarla, cinco corridas de 5 épocas para medir
tiempos, en `results/timing/`.

## 13. Fuera de este anexo

`16_ges_code_version.py` es un análisis **exploratorio** sobre los logs del Estudio 1 (compara la regla
GES del código publicado con la reimplementación usada en el Estudio 1). No forma parte de las
hipótesis del Estudio 3 (H8 y H9), no usa sus corridas y no cambia ningún resultado preregistrado.
Si se reporta, se reporta marcado como exploratorio.
