# Anexo de preregistro · Estudio 5 · FAER-S (FAER como selección de checkpoint)

Fecha: 2026-11-30 · Commit: el de este archivo (debe ser anterior a cualquier corrida con semillas 50–59)
Preregistros previos: `be9f7ff` (Est. 1), `9524731` (Est. 2), `2c02476` (Est. 3), `e279422` (Est. 4). Este anexo no cambia ninguno.

## Por qué existe (transparencia)

FAER se diseñó como **regla de parada**. Los Estudios 1–4 muestran por qué no puede funcionar así:

| Evidencia | Fuente |
|---|---|
| ρ(época, Gini@10 de prueba) tras el pico = −0,998 (MF y LightGCN, KuaiRec, semillas 10–19) y −1,000 (KuaiRand, 40–49) | `results/logs/`, `20_tests.json` |
| Parar antes no puede ganar: el Gini es casi función de la época, así que una regla de parada solo elige un punto de la curva | Est. 1–3 |
| En FAER v1, tras el pico, \|Δequidad normalizada\| es el 4% de \|Δprecisión normalizada\| en MF (16% en LightGCN): las constantes min–max incluyen la época 1 (modelo aleatorio), así que λ = 1 actúa como λ ≈ 0,04 | `04_calibration.json` y logs |
| "El sesgo de popularidad es severo al inicio y disminuye a medida que avanza el entrenamiento" | Lin et al. 2025 (WSDM), Obs. 3 y Fig. 2(b) |

FAER-S conserva la idea de FAER (precisión + equidad normalizadas) pero la usa para **elegir el checkpoint** entre las épocas que Patience ya entrenó. Así la energía es la misma que la de Patience: solo cambia cuál de los modelos ya entrenados se entrega (Wegmeth et al. 2026: la energía es lineal en el tiempo de entrenamiento).

## Regla FAER-S (código: `faer_s.py`, commiteado con este anexo)

1. t = época en que para Patience (p = 10, igual que en el Est. 1).
2. Dominio admisible D: épocas e con p_G ≤ e ≤ t, donde p_G es el pico de Gini de validación en 1..t (la salvaguarda del Est. 2), y NDCG_val(e) ≥ 0,95 · máx_{1..t} NDCG_val. La época de Patience siempre está en D.
3. Normalización min–max empírica sobre D (Kpatcha 2025, Ec. 1–2) de NDCG_val y de 1 − Gini_val.
4. Punto ideal = mejor valor observado (Kpatcha §5.3, z_n = 1). Objetivo de la Ec. 3 (suma ponderada de desviaciones): F = 0,5·|a_n − 1| + 0,5·|f_n − 1|. Se elige argmin F; si hay empate, el de mayor NDCG_val y luego la época más temprana.
5. Solo se usa validación. Las métricas de prueba se reportan, nunca deciden.

**Variante secundaria (descriptiva, sin prueba):** pesos (0, 1), es decir, la mayor equidad de validación dentro de D.

## Lo que ya se vio antes de este anexo (declarado)

- El **piso de 0,95** se eligió tras una simulación exploratoria con las semillas 10–19 del Est. 1, en la que también se probó 0,98. Con 0,95 y el criterio de la variante secundaria, el resultado fue ΔGini de prueba −0,0020 (MF, p = 0,004) y −0,0051 (LightGCN, p = 0,008).
- Con la regla principal (pesos 0,5/0,5), en las mismas semillas: MF −0,0006 (p = 0,125), LightGCN −0,0030 (p = 0,25); en KuaiRand (semillas 40–49): −0,0032 (p = 0,008), NDCG de prueba +0,3%. No se cambió la regla después de ver estos números.
- Comprobación con las semillas de calibración (solo validación): MF 0–9 (logs_v2/), ΔGini_val −0,0019, ΔNDCG_val −0,6%; LightGCN 0–2, −0,0017 y −0,5%.
- Por todo esto, la confirmación usa **semillas nuevas 50–59**, que no se usaron para nada.

## Datos y modelo

Idénticos al Est. 1: KuaiRec, big_matrix → small_matrix, positivo = watch_ratio > 2, misma validación y mismos hiperparámetros, 200 épocas sin parar. Se corre con `03_train_log.py --study5 --seed s`, que guarda en `results/logs_v5/` y se niega a correr si este anexo o `faer_s.py` no están commiteados, o si la semilla ya existe.

- **Modelo:** MF-BPR. **LightGCN no se corre** (≈ 50 min por corrida); se declara.
- **Evaluación:** semillas 50–59, una sola vez.

## Hipótesis (MF)

- **H12.** El Gini@10 de prueba de Patience+FAER-S es menor que el de Patience, con la misma energía de entrenamiento. Prueba: Wilcoxon pareado bilateral sobre las 10 semillas, α = 0,05, y la diferencia media debe ser negativa.
- **H13.** El NDCG@10 de prueba de FAER-S no es inferior en más de 2% relativo al de Patience. Prueba: límite inferior del IC 95% bootstrap (2000 remuestreos sobre semillas) de la diferencia relativa > −2%.
- **Criterio de éxito:** H12 y H13 a la vez. Con un solo modelo y una sola prueba de Gini no hace falta Holm.
- **Secundarias (descriptivas):** cobertura, APLT, NDCG_val, la variante (0, 1), la réplica en KuaiRand (semillas 40–49, ya observadas) y la época elegida frente a la de Patience.

## Precio de la equidad (descriptivo)

Con las semillas 50–59: cuánta energía (kWh) y cuánto CO₂ cuesta pasar de Patience a Full, por cada 0,01 de Gini, con las intensidades de carbono de la red de 16 países (OWID/Ember 2025, las mismas de `099_country_carbon.py`). FAER-S no cambia la energía, así que su mejora tiene costo cero en todos los países.

## Qué se reporta pase lo que pase

Las 10 semillas, H12 y H13 aunque fallen, la variante secundaria y todo lo declarado arriba. Cualquier cambio después de este commit es una desviación del protocolo.
