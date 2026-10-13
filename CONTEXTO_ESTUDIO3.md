# GreenFair-KuaiRec · Contexto para continuar (Estudio 3)

Última actualización: 13/10/2026. Este archivo resume TODO lo hecho hasta ahora y lo que sigue.
Léelo completo antes de tocar código.

---

## 0. Reglas que no se rompen (léelas primero)

1. **Nunca corras semillas de evaluación (30–39) sin confirmación explícita de la usuaria.**
   Se corren UNA sola vez, después de que el anexo del preregistro esté commiteado y los
   hiperparámetros estén fijados y commiteados.
2. **La validación decide, la prueba (small matrix) solo reporta.** Ninguna selección de
   hiperparámetros, umbral o regla puede leer columnas `test_*`.
3. **No se ajusta nada mirando resultados de evaluación.** Si un método no gana, se reporta tal cual.
   Nada de cambiar grillas, márgenes o reglas después de ver semillas de evaluación.
4. **Entorno:** conda `glpeft` (Python 3.10.20). Antes de entrenar:
   `conda activate glpeft && export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1`.
   Comprueba con `which python` que la ruta contenga `envs/glpeft`. Una vez se entrenó por error con
   el Python de `base` (3.13) y hubo que descartar corridas.
5. **Un solo entrenamiento a la vez.** Nunca lances dos bucles de entrenamiento en paralelo:
   se pisan archivos y se contamina la medición de energía (CodeCarbon mide la máquina entera).
   Usa `caffeinate -dimsu` para corridas largas y `>> archivo.log 2>&1 &` para dejarlas en segundo plano.
6. **Si no sabes un detalle de un método publicado (ReSN, PRISM), léelo en la fuente o pregunta.**
   No lo inventes. Marca en el código cualquier decisión propia como `# DECISIÓN PROPIA:` y anótala
   para el anexo.
7. **Todo cambio se prueba primero con datos sintéticos** (`00_make_synthetic.py` → `raw_dir` a
   `data/synthetic` en una COPIA del proyecto, o con logs falsos), nunca directamente con los reales.
8. **Commits frecuentes y descriptivos.** El historial de git es la evidencia del preregistro.

---

## 1. El proyecto en una frase

¿Entrenar menos épocas un recomendador (para ahorrar energía) lo vuelve más injusto con los videos
poco populares? Y si es así, ¿se puede evitar? Dataset KuaiRec (Gao et al., 2022). Destino: revista
**JOIV** (International Journal on Informatics Visualization), artículo en inglés con su plantilla.

Máquina: MacBook (Apple M4 Pro, macOS). Ruta: `~/Documents/2026A/ICC/greenfair_kuairec`.

---

## 2. Pipeline (fases y archivos)

| Fase | Archivo | Qué hace |
|---|---|---|
| 1–2 Datos y preparación | `01_prepare_data.py` | big_matrix → train/val; small_matrix → test. Positivo = watch_ratio > 2. Validación = último 10% temporal de positivos por usuario. Popular = 20% superior por positivos en train |
| 3 Ciclo de vida | `02_lifecycle_phase.py` | Fase por video (crecimiento/madurez/declive, definición LHRL) y puertas de validez (H3) |
| 4 Entrenamiento | `03_train_log.py` | Entrena 200 épocas SIN parar y registra métricas de validación y prueba por época. `--v2` = Estudio 2 (logs en `results/logs_v2/`) |
| 5 Reglas de parada | `04_stopping_rules.py` | Full, Patience(10), GES (Spillo), GES-norm, FAER sobre las curvas guardadas |
| 5b Brazos LoRA | `06_lifecycle_arms.py` | A0–A5, H4 |
| 6 Evaluación | `05_evaluate.py` | H1, H2 (Wilcoxon pareado + Holm, no inferioridad bootstrap) |
| Figuras 1–3 | `07_figures_phases123.py` | Figuras A, B, C |
| Auditoría | `08_audit.py` | Integridad de los 26 logs del Estudio 1 (46 OK, 0 FALLA) |
| Figuras de resultados | `09_results_figures.py` | R1–R7 (`--lang es` para español); salida en `results/figures/` con CSV por figura |
| Estudio 2 | `faer_v2.py`, `apply_faer_v2_patch.py`, `12_faer_v2_rules.py`, `13_faer_v2_evaluate.py` | FAER v2 |

Apoyo: `common.py` (métricas: una sola definición del Gini, NDCG, etc.), `models.py` (MF, LightGCN,
LoRAItems, `bpr_epoch`, `topk_masked`, `topk_catalog`), `config.yaml` (todos los parámetros).

Preregistros: `PREREGISTRO.md` (commit `be9f7ff`, 28/09/2026, Estudio 1) y
`PREREGISTRO_ANEXO_FAERv2.md` (Estudio 2).

Parámetros clave (config.yaml): embed_dim 64, lr 0.001, l2_reg 1e-4 (regularización BPR sobre los
embeddings del batch), batch 8192, 200 épocas, k = 10, patience 10, budget_fraction 0.5,
faer_lambda 1, margen de no inferioridad 2%. MF corre en MPS; LightGCN en CPU.
(Confirma en el `config.yaml` real: la versión local puede tener `lr_by_model` para LightGCN.)

Tiempos medidos: MF ≈ 1 s/época (~3 min por corrida de 200 épocas); MF con el registro del
Estudio 2 ≈ 2,4 s/época (~8 min); LightGCN ≈ 14 s/época (~50 min por corrida).

---

## 3. Resultados hasta hoy (verificados)

### Estudio 1 (preregistrado; MF y LightGCN; semillas de evaluación 10–19)

| Modelo | Regla | Época de parada | NDCG@10 | Gini@10 | APLT |
|---|---|---|---|---|---|
| MF | Patience | 55,3 (usa la 45,3) | 0,574 | 0,991 | 0,011 |
| MF | GES | 150,6 | 0,473 | 0,954 | 0,135 |
| MF | GES-norm | 38,5 | 0,589 | 0,992 | 0,011 |
| MF | FAER | 32,6 | 0,580 | 0,991 | 0,011 |
| MF | Full | 200 | 0,437 | 0,943 | 0,184 |
| LightGCN | Patience | 33,3 (usa la 23,3) | 0,572 | 0,989 | 0,030 |
| LightGCN | GES | 31,9 | 0,533 | 0,980 | 0,050 |
| LightGCN | GES-norm | 30,4 | 0,538 | 0,981 | 0,046 |
| LightGCN | FAER | 20,6 | 0,584 | 0,991 | 0,025 |
| LightGCN | Full | 200 | 0,361 | 0,880 | 0,327 |

Baselines en prueba: popularidad NDCG@10 = 0,556; azar = 0,048.

Hipótesis: H1a significativa en ambos modelos; H1b solo en LightGCN; H2 no se cumple (MF: Gini
sin diferencia y la no inferioridad de NDCG falla; LightGCN: FAER tiene MÁS Gini); H3 se cumple
(puertas pasan); H4 no se cumple (A2/A3 no superan a A4 y A5).

Diagnóstico (exploratorio):
- Spearman(época usada, Gini de prueba): −0,995 (LightGCN), −0,889 (MF). La equidad depende casi solo
  de la época. Todas las reglas eligen un punto de la MISMA trayectoria, así que ninguna regla de
  parada puede mejorar la equidad a igual presupuesto.
- Mecanismo espectral: σ₁²/Σσₖ² ≈ 0,99 en la época 10 y baja hasta ≈ 0,73 en la 200 (MF), junto con el Gini.
- En la época 1 el Gini es bajo (~0,48) porque el modelo es casi aleatorio; "entrenar menos vuelve
  más injusto" vale después de la fase inicial (~época 8).
- La small matrix premia la popularidad: el NDCG de prueba BAJA al entrenar más (0,57 → 0,44 en MF).
- H1 se explica por la época: en MF, GES para DESPUÉS de Patience (no "antes").
- GES depende de la escala de energía: en LightGCN, con energía por época ×0,5/×1/×2 para en las
  épocas 44/32/17 y el signo de su efecto sobre el Gini se invierte (`results/exploratory_ges_energy_scale.csv`).
  FAER y GES-norm normalizan el costo y no tienen ese problema: es un aporte real de FAER.

### Estudio 2 (FAER v2; solo MF; calibración 0–9, evaluación 20–29)

FAER v2 = FAER sobre listas corregidas por popularidad (z-score por usuario − α·z(log(1+pop))),
señales suavizadas con media móvil causal de 5 épocas, calibrado con 10 semillas, más la salvaguarda
"no parar antes del pico del Gini de validación".

Calibración: presupuesto ≈ 27,7 épocas, α* = 0,5.

| Regla | Época | NDCG@10 | Gini@10 | Cobertura |
|---|---|---|---|---|
| budget (época fija, sin corrección) | 28 | 0,603 | 0,9950 | 0,054 |
| budget_r (época fija + corrección) | 28 | 0,575 | 0,9933 | 0,079 |
| faer_v1 | 25,4 | 0,612 | 0,9947 | 0,057 |
| faer_v2 | 27,3 | 0,583 | 0,9928 | 0,083 |
| patience | 55,3 | 0,580 | 0,9913 | 0,106 |
| full | 200 | 0,446 | 0,9434 | 0,335 |

H5 (v2 < v1 en Gini): no (p_Holm = 0,26). H6 (v2 < budget_r): no (p_Holm = 0,56).
H7 no inferioridad: falla frente a v1 (−4,6%), pasa frente a budget_r. **FAER v2 no tuvo éxito.**
Conclusión: la corrección ligera compra muy poca equidad (−0,002 de Gini) frente a entrenar más (−0,05).

### Conclusión global hasta hoy
En este escenario, la equidad la fija el presupuesto de entrenamiento, no la regla de parada ni una
corrección ligera al ordenar. Para ser "verde y justo" hay que cambiar CÓMO se entrena.

### Desviaciones que se declaran en el paper
- `spectral_ratio` se reescribió (sin QR de la matriz grande) tras un cuelgue de OpenBLAS; da el
  mismo valor (verificado en s10).
- Dos corridas (mf_s10, mf_s11) se ejecutaron en el entorno `base` y se descartaron y repitieron.
- La energía de calibración de MF (BLAS multihilo) difiere de la de evaluación (`OPENBLAS_NUM_THREADS=1`):
  solo se reporta la energía de evaluación; ninguna decisión depende de la energía.
- Estudio 2: algunas corridas de evaluación se lanzaron por error durante la calibración y se borraron
  sin mirar resultados; la calibración se fijó primero con 1 semilla por error (commit `2873b2e`) y
  luego con las 10. **Verificar con `git log` en qué momento se commiteó `PREREGISTRO_ANEXO_FAERv2.md`**
  y redactar la desviación según lo que muestre.
- En el Estudio 2, con α = 0 el NDCG de validación difiere del original en 2·10⁻⁶ (empates en el top-K).

---

## 4. Lo que hay que hacer ahora: Estudio 3

### Pregunta
¿Qué métodos de ENTRENAMIENTO permiten entrenar poco (presupuesto verde) sin volverse injusto?

### Revisión de literatura (ya hecha; no inventar un regularizador nuevo)
- **ReSN** (Lin et al., "How Do Recommendation Models Amplify Popularity Bias? An Analysis from the
  Spectral Perspective", WSDM 2025, arXiv 2404.12008): penaliza la norma espectral / valor singular
  principal de la matriz de puntajes. Código: https://github.com/LIN452/ReSN. Reconocen como
  limitación que su análisis es estático (no estudian la evolución temporal).
- **PRISM** (Loveland et al., "On the Role of Weight Decay in Collaborative Filtering: A Popularity
  Perspective", KDD 2025, arXiv 2505.11318): inicialización que codifica la popularidad, elimina el
  weight decay, converge ~38% más rápido y permite modular el sesgo de popularidad.
- Métodos de equilibrio espectral/colapso dimensional (DirectSpec, nCL, LogDet de Zhang et al.
  NeurIPS 2023, DDC de Liu et al.): muy parecidos a "penalizar σ₁²/Σσₖ²". Por eso NO se propone un
  regularizador propio.
- Spillo et al. (green RecSys): menos DATOS → menos sesgo de popularidad. Nuestro hallazgo: menos
  ÉPOCAS → más sesgo. Es un contraste clave para la discusión.

### El aporte del Estudio 3: la prueba de frontera
Con el presupuesto verde fijo, un método solo "gana" si se sale de la curva energía–equidad del
entrenamiento estándar, no si solo se mueve sobre ella.

### Diseño (borrador: se fija en el anexo 3 antes de correr)
- **Modelo:** MF-BPR (LightGCN fuera de alcance por costo; declararlo).
- **Variantes (brazos):**
  1. `bpr`: BPR estándar (la trayectoria de referencia), igual que el Estudio 1.
  2. `popneg`: negativos muestreados ∝ popularidad^β (en vez de uniformes).
  3. `resn`: BPR + regularizador de ReSN, implementado FIELMENTE desde su repo.
  4. `prism`: inicialización PRISM, implementada fielmente desde el paper. Ojo: PRISM está pensado
     para reemplazar el weight decay y nuestro MF usa `l2_reg` en BPR. Decidir y declarar en el anexo
     cómo se configura (lo más fiel al paper).
- **Presupuesto verde B:** 28 épocas (= presupuesto calibrado en el Estudio 2, 27,7 → 28).
  Declararlo así en el anexo.
- **Semillas:** 0–4 para elegir hiperparámetros (solo validación); **30–39** para evaluar (nuevas,
  nunca usadas). Todas las variantes se entrenan 200 épocas completas y registran por época, como en el
  Estudio 1, para poder trazar la frontera.
- **Selección de hiperparámetros** (grilla fijada en el anexo, por ejemplo β ∈ {0.25, 0.5, 0.75, 1}
  para popneg; para ReSN y PRISM, las grillas que usan sus papers): con las semillas 0–4, en la época B,
  el valor con menor Gini de validación cuyo NDCG de validación sea ≥ 98% del de `bpr` en la época B.
  Se fija y se commitea antes de correr 30–39.
- **Hipótesis (para cada método frente a `bpr`, semillas 30–39):**
  - **H8:** en la época B, el método tiene menor Gini@10 de prueba que `bpr` (Wilcoxon pareado; Holm
    entre los tres métodos).
  - **H9 (frontera, la decisiva):** sea G_m el Gini del método en la época B. En la trayectoria de `bpr`
    de la MISMA semilla, se busca la primera época e* (después del pico de Gini de validación) en que
    el Gini de prueba de `bpr` ≤ G_m, y se toma N_ref = NDCG de prueba de `bpr` en e* (interpolando
    entre épocas). H9 se cumple si el límite inferior del IC 95% bootstrap de (N_m − N_ref)/N_ref es
    mayor que −2%. Si `bpr` nunca alcanza G_m en 200 épocas, se reporta aparte (el método domina en
    equidad) y se documenta cómo se trata en el test.
  - **Descriptivo:** épocas y kWh que `bpr` necesita para llegar a G_m (e*) frente a B → "misma
    equidad con X% de la energía".
  - Éxito de un método = H8 y H9.
- **Se reporta todo pase lo que pase.**

### Plan de trabajo, en orden

1. **Verificación inicial (no cambia nada):** `git status`, `git log --oneline -15`, comprobar que los
   resultados del Estudio 2 (`results/12_*`, `results/13_*`) estén commiteados y revisar en qué commit
   quedó `PREREGISTRO_ANEXO_FAERv2.md`. Correr `python 08_audit.py` y confirmar 0 FALLA. Informar a la
   usuaria antes de seguir.
2. **Leer las fuentes:** repo de ReSN (función del regularizador y cómo se pondera) y el paper de PRISM
   (fórmula de inicialización, qué hace con el weight decay, grilla de su hiperparámetro). Resumir a la
   usuaria cómo se implementará cada uno y qué decisiones propias hay, ANTES de programar.
3. **Redactar `PREREGISTRO_ANEXO_ESTUDIO3.md`** con todo lo de la sección "Diseño", incluyendo las
   grillas exactas, la definición de H9 y las decisiones propias. La usuaria lo revisa y lo commitea.
4. **Implementar** sin romper el Estudio 1 ni el 2:
   - `models.py`: opción de muestreo de negativos por popularidad en `bpr_epoch`; término de ReSN;
     inicialización PRISM. Por defecto, el comportamiento actual debe quedar IDÉNTICO.
   - `03_train_log.py`: `--study3 --variant {bpr,popneg,resn,prism} --hp <valor>`, logs en
     `results/logs_v3/{variant}_hp{valor}_seed{s}.csv`. Sin `--study3`, igual que antes.
   - `config.yaml`: sección `study3` (semillas, B, grillas, ndcg_keep 0.98) y `paths.logs_v3_dir`.
   - `14_study3_select.py`: selección de hiperparámetros con las semillas 0–4 → `results/14_selection.json`.
   - `15_study3_evaluate.py`: H8, H9 y lo descriptivo → `results/15_tests.json`, `results/15_table.csv`.
   - Una figura de frontera: Gini y NDCG de prueba vs energía de `bpr` (curva por época, media de
     semillas) con cada método en la época B superpuesto. Puede añadirse a `09_results_figures.py`
     como R8 o en un script aparte.
5. **Prueba de humo** con datos sintéticos o logs falsos: todo corre de punta a punta y, con datos sin
   efecto real, el test NO declara ganador.
6. **Medir tiempos** con `--epochs 5` y estimar el total antes de lanzar nada largo.
7. **Selección (semillas 0–4)**, correr `14_study3_select.py`, revisar con la usuaria y commitear
   `results/14_selection.json`.
8. **Evaluación (semillas 30–39) SOLO con confirmación de la usuaria**, una vez, un solo bucle.
9. `15_study3_evaluate.py` → resultados → figuras → commit.
10. Actualizar `08_audit.py` (o crear uno nuevo) para auditar `logs_v3/` igual que el Estudio 1.

Costo estimado: 4 variantes × (5 + 10) semillas × ~3 min + la grilla de hiperparámetros ≈ 5–6 horas de MF.

---

## 5. Después del Estudio 3: el artículo

- Estructura: Estudio 1 (preregistrado) → Diagnóstico → Estudio 2 (FAER v2) → Estudio 3 (frontera) →
  Discusión (contraste con Spillo; vacío temporal de Lin; PRISM) → Limitaciones y desviaciones.
- Aportes: (1) menos épocas → más sesgo de popularidad, al contrario que menos datos; (2) el mecanismo
  medido época por época; (3) un resultado negativo replicado en dos estudios preregistrados; (4) FAER
  es invariante al hardware y a la red eléctrica, a diferencia de GES; (5) la prueba de frontera y
  qué métodos la superan.
- JOIV valora lo visual: las figuras R1–R7 (y la de frontera) van en el cuerpo del artículo.
- Documento explicativo para la asesora (Claude Docs): "GreenFair-KuaiRec: el pipeline explicado paso
  a paso".
