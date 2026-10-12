# Anexo de preregistro · Estudio 2 · FAER v2

Fecha: 2026-10-05 · Commit: 9524731 (debe ser anterior a cualquier corrida con semillas 20–29)
Preregistro original: `be9f7ff` (Estudio 1). Este anexo no modifica nada del Estudio 1.

## Por qué existe este anexo (transparencia)
FAER v2 se diseñó **después** de ver los resultados del Estudio 1. El Estudio 1 mostró tres
causas del fallo de FAER, y cada cambio de v2 responde a una de ellas:

| Causa observada en el Estudio 1 | Cambio en FAER v2 |
|---|---|
| La equidad mejora de forma casi monótona con las épocas (Spearman época–Gini = −0.995 LightGCN, −0.889 MF): una regla de parada no tiene un punto intermedio que aprovechar | FAER se calcula sobre listas **corregidas por popularidad** |
| El NDCG de validación es ruidoso (~0.02 ± 0.001 por época) | Las señales se **suavizan** con una media móvil causal |
| La calibración con 3 semillas no se transfirió (LightGCN: 16 → 30 épocas) | Se calibra con **10 semillas** (0–9) |

Como v2 se diseñó mirando el Estudio 1, se evalúa con **semillas nuevas (20–29)** que no se usaron
para nada. La small matrix (test) ya se observó en el Estudio 1; se declara como limitación.

## Datos y modelos
Idénticos al Estudio 1 (KuaiRec, big_matrix → small_matrix, positivo = watch_ratio > 2, misma
validación, mismos hiperparámetros, 200 épocas sin parar).
- **Modelo principal:** MF-BPR.
- **Modelo secundario:** LightGCN, solo si el tiempo lo permite; si no se corre, se declara.
- **Calibración:** semillas 0–9. **Evaluación:** semillas 20–29, corridas una sola vez.

## FAER v2

**1. Corrección de popularidad (al ordenar, sin reentrenar).** Para cada usuario u e ítem i:

  s'ᵤᵢ = z(sᵤᵢ) − α · z(log(1 + popᵢ))

- z(sᵤᵢ): puntaje estandarizado por usuario (media 0, DE 1 sobre el catálogo), para que α
  tenga la misma escala en todas las épocas y modelos.
- popᵢ: positivos del ítem en train (la misma popularidad del Estudio 1).
- Grilla fija: α ∈ {0, 0.1, 0.25, 0.5, 1.0}. α = 0 equivale a no corregir.

**2. Señal suavizada.** â y f̂ (precisión y equidad normalizadas, como en FAER v1, calculadas
sobre las listas de validación corregidas) se suavizan con media móvil **causal** de w = 5
épocas (solo épocas pasadas y la actual).

**3. Regla.** FAER v2ₑ = E·(Δâₑ + λ·Δf̂ₑ) sobre las señales suavizadas, con λ = 1. Para cuando
FAER v2 < τ durante más de k = 5 épocas seguidas (igual que v1).

**4. Salvaguarda común (FAER v1, FAER v2 y ablaciones).** Ninguna regla FAER puede parar antes
de la época en que el Gini de validación del modelo sin corregir alcanza su máximo. Antes de ese
pico el modelo es casi aleatorio y su Gini bajo no refleja equidad sino falta de entrenamiento.
(Esta salvaguarda se añadió tras una prueba con datos sintéticos, antes de cualquier corrida real.)

**5. Calibración (solo semillas 0–9, solo validación).**
- α*: en la época que usa Patience en cada semilla de calibración, el α de la grilla con menor
  Gini de validación medio, sujeto a que el NDCG de validación medio sea ≥ 98% del de α = 0.
- τ: bisección para gastar en promedio el 50% de las épocas de Patience (como en v1).
- Constantes de normalización min-max: de las semillas 0–9.

## Comparadores (todos al mismo presupuesto, semillas 20–29)
- **FAER v1**: la regla original, recalibrada con las semillas 0–9 para que la comparación
  aísle los cambios de v2 y no la calibración.
- **Budget+R** (control clave): la misma corrección α* aplicada en una época fija igual al
  presupuesto objetivo, sin regla de parada. Si v2 no le gana, el aporte es la corrección y
  no la regla, y así se reportará.
- **Patience** y **Full**: referencias.
- **Ablaciones (descriptivas):** v2 sin suavizado; v2 sin corrección (α = 0).

## Hipótesis (MF; LightGCN igual si se corre)
- **H5.** FAER v2 tiene menor Gini@10 en test que FAER v1.
- **H6.** FAER v2 tiene menor Gini@10 en test que Budget+R.
- **H7.** El NDCG@10 de FAER v2 no es inferior en más de 2% relativo al de FAER v1 ni al de Budget+R.
- **Secundaria:** cobertura del catálogo, APLT y ARP, en las mismas comparaciones.

**Estadística:** Wilcoxon pareado sobre las 10 semillas de evaluación; Holm-Bonferroni sobre
H5 y H6 (por modelo), α = 0.05; no inferioridad con IC 95% bootstrap de la diferencia
relativa (límite inferior > −2%).

**Criterio de éxito de FAER v2:** H5, H6 y H7 se cumplen a la vez.

## Energía
La energía de entrenamiento se mide igual que en el Estudio 1. El tiempo de la corrección al
ordenar se mide aparte y se reporta por separado.

## Qué se reporta pase lo que pase
Todas las comparaciones, las ablaciones, ambos modelos si se corren, las 10 semillas y
cualquier hipótesis que no se cumpla. Cualquier cambio posterior a este commit se reporta
como desviación del protocolo.
