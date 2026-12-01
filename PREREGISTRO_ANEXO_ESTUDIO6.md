# Anexo de preregistro · Estudio 6 · Acoplamiento carbono–equidad de la parada verde

Fecha: 2026-11-30 · Commit: el de este archivo (debe ser anterior a aplicar GES a las semillas 50–59)
Preregistros previos: `be9f7ff`, `9524731`, `2c02476`, `e279422` y el del Estudio 5 (`3a22645`). Este anexo no cambia ninguno.

## Pregunta

GES (Spillo et al. 2025) para cuando la ganancia de NDCG por kg de CO₂ cae bajo un umbral **absoluto**. Las emisiones son la energía medida × la intensidad de carbono de la red. Por eso el mismo entrenamiento debería parar antes en una red más sucia. Como el sesgo de popularidad baja al entrenar (Lin et al. 2025, Obs. 3; aquí, ρ(época, Gini) ≈ −1), parar antes deja un modelo más injusto. **¿La equidad del modelo depende del país en que se entrena?** Las reglas normalizadas (FAER, GES-norm) y Patience no usan emisiones, así que no deberían depender del país.

## Lo que ya se vio antes de este anexo (declarado)

- El análisis exploratorio `099_country_carbon.py` (commit `b8d7ecb`) aplicó esta misma idea a las semillas 10–19 del Est. 1. LightGCN: ρ(CI, ΔGini) = +1,00, con ΔGini de −0,047 (Noruega) a +0,006 (Sudáfrica). MF: ρ = +0,92. Por eso esas semillas son solo **exploratorias**.
- KuaiRand (semillas 40–49) se observó en el Est. 4, pero nunca se le aplicó GES ni el análisis por país.
- Semillas 50–59 (Est. 5, en curso al escribir este anexo): el log de entrenamiento imprime el Gini de prueba cada 10 épocas y se vieron algunas de esas líneas al comprobar el avance. **No se calculó ninguna parada de GES ni ningún resultado por país.**

## Datos

| Conjunto | Logs | Modelo | Semillas | Papel |
|---|---|---|---|---|
| Principal | `results/logs_v5/` (KuaiRec) | MF | 50–59 | **Confirmatorio** |
| Réplica | `results/logs_v4/` (KuaiRand-Pure) | MF | 40–49 | Secundario (datos ya observados) |
| Exploratorio | `results/logs/` (KuaiRec) | MF y LightGCN | 10–19 | Solo descriptivo (ya analizado) |

No se entrena nada nuevo. La energía por época es la que midió CodeCarbon en cada corrida.

## Método (código: `23_study6_country.py`, commiteado con este anexo)

- **Países:** 16 redes, de 28 a 699 gCO₂/kWh (OWID energy-data 2025, fuente Ember). Valores en `config.yaml → study6`, idénticos a los de `099_country_carbon.py`.
- **Emisiones por país:** e(t) = cum_energy_kwh(t) × CI_país.
- **GES:** la configuración principal del Est. 1 (n = 40, k = 5), sin cambios. Modelo entregado = época de parada (como en el Est. 1).
- **FAER, GES-norm y Patience:** con los τ y las constantes ya fijados en `04_calibration.json` (semillas 0–2, Est. 1). En KuaiRand no hay calibración de FAER, así que solo se comparan GES y Patience.

## Hipótesis (conjunto principal; Holm entre H14 y H15, α = 0,05)

- **H14.** Por semilla, ρ_s = Spearman(CI, época de parada de GES) sobre los 16 países. La mediana de ρ_s es < 0 y el Wilcoxon de una muestra (bilateral) sobre las semillas evaluables es significativo.
- **H15.** Por semilla, ρ_s = Spearman(CI, Gini@10 de prueba en la parada de GES). La mediana es > 0 y el Wilcoxon es significativo.
- **H16 (invariancia, comprobación determinista).** La época de FAER, GES-norm y Patience es la misma en los 16 países.
- **Éxito:** H14 y H15.

**Semillas no evaluables (declarado antes de mirar).** Si en una semilla GES para en la misma época en los 16 países, su ρ no está definido y la semilla se excluye de H14 y H15. Se reporta cuántas quedan. En el exploratorio de MF, GES paró en la época 150 de media en las redes limpias. Es posible que en MF el efecto aparezca solo en las redes más sucias, o que no aparezca. Si quedan menos de 2 semillas evaluables, H14 y H15 se reportan como "no evaluables", no como apoyadas ni como rechazadas.

## Descriptivo (se reporta siempre)

- **Brecha de Gini:** país más sucio (ZAF) menos el más limpio (NOR), media e IC 95% bootstrap.
- **Época de GES** en el país más limpio y en el más sucio.
- **CO₂ por ejecución completa** en cada país.
- **Ratio espectral (Lin 2025) frente a Gini de prueba:** ρ por semilla tras el pico de Gini de validación, como monitor de equidad que no necesita etiquetas.
- **Figura C7 y tabla `paper/table_study6.md`.**

## Qué se reporta pase lo que pase

Los tres conjuntos, las 10 semillas de cada uno, las semillas no evaluables y H14–H16 aunque fallen. Cualquier cambio posterior a este commit es una desviación.
