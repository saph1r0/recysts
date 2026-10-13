# Inconsistencias y anomalías de los Estudios 1 y 2

Revisión del 2026-10-12. Todo sale de archivos del repositorio (`results/`, `data/processed/`, logs por época); no se reentrenó nada ni se cambió código o resultados. Cada punto dice qué se observa, por qué ocurre y si hay que hacer algo.

Lo único que no se pudo comprobar aquí: las citas a artículos externos (Spillo, LHRL, Lin, PRISM) y la corrida de `06_lifecycle_arms.py`, que no se volvió a ejecutar.

## Resumen

| # | Hallazgo | Causa | Qué hacer |
|---|---|---|---|
| 1 | Validación y prueba miden la precisión en sentidos opuestos | Validación = videos recientes; prueba = catálogo antiguo donde gana lo popular | Reescribir cómo se interpreta el NDCG de prueba |
| 2 | FAER del Estudio 1 para en la época 7 en 4 de 10 semillas de MF | El término de equidad castiga salir de la inicialización aleatoria | Reportar la distribución por semilla, no la media |
| 3 | "Mismo presupuesto" no se cumplió en el Estudio 1 | Consecuencia del punto 2: la calibración promedia dos regímenes | Declararlo; no decir "al mismo presupuesto" |
| 4 | El 90% de la mejora de equidad ocurre con el modelo ya sobreentrenado | Tras el pico de validación el modelo pierde precisión y reparte exposición | Matizar la conclusión "equidad = presupuesto" |
| 5 | GES es, en la práctica, una regla distinta en MF y en LightGCN | Umbral absoluto y 65 veces más emisiones por época en LightGCN | Verificar unidades contra el artículo de Spillo; usarlo como evidencia |
| 6 | Los brazos LoRA (H4) rinden NDCG ≈ 0,19 y concentran la exposición en videos "sin fase" | Los videos que la adaptación mueve son justo los que no tienen fase | Reformular H4: no es evaluable en este escenario |
| 7 | En el Estudio 2 la corrección sube el NDCG de validación y baja el de prueba | Igual que el punto 1 | Declararlo al explicar por qué falla H7 |
| 8 | Cifras del documento del pipeline que no coinciden con los datos | Errores de redacción | Corregir el texto (lista abajo) |
| 9 | Anomalías con explicación que no requieren acción | — | Solo documentadas |

Ninguno de estos puntos cambia el resultado de una prueba preregistrada. Los puntos 1 a 7 cambian cómo se deben redactar las conclusiones.

---

## 1. Validación y prueba miden la precisión en sentidos opuestos

**Qué se observa** (media de las semillas 10–19):

| Modelo | Pico de NDCG en validación | Pico de NDCG en prueba | Estado del modelo en el pico de prueba |
|---|---|---|---|
| MF | época 47 (0,0208) | época 13 (0,626) | Gini 0,996; cobertura 4% |
| LightGCN | época 28 (0,0347) | época 3 (0,643) | Gini 0,997; cobertura 1,4% |

En prueba, el mejor NDCG lo tiene el modelo cuando casi solo recomienda lo popular. Desde ahí cada época baja el NDCG de prueba, mientras el de validación sigue subiendo durante 25 a 35 épocas más.

**Causa.** Los dos conjuntos contienen videos distintos:

| Conjunto | Videos "sin fase" (recién subidos) | Videos en declive |
|---|---|---|
| Positivos de validación | 51,7% | 13,7% |
| Positivos de prueba | 15,2% | 53,8% |

La validación es el último 10% de cada usuario, así que está dominada por videos nuevos. La small matrix es un conjunto fijo de 3.327 videos más antiguos, donde recomendar lo popular ya da 0,556. Aprender los videos recientes mejora la validación y empeora la prueba.

**Consecuencia.** Toda regla que para antes obtiene más NDCG de prueba y más Gini. Por eso:
- La no inferioridad de H2 "pasa" en LightGCN con +8,9%: FAER paró en la época 20,6 y GES-norm en la 30,4. No es mérito de la regla.
- `Budget` (época 28, sin corrección) tiene el mejor NDCG de prueba del Estudio 2 (0,603).
- Los modelos entrenados 200 épocas quedan por debajo de recomendar lo popular (0,437 y 0,361 frente a 0,556).

**Qué hacer.** No hay que cambiar código. En el artículo, decir que el NDCG de prueba premia la popularidad y que precisión y equidad en prueba son dos lecturas de la misma variable (la época). Para el Estudio 3, la prueba de frontera (H9) compara al mismo Gini y por eso no sufre este problema; cualquier otra comparación de NDCG a presupuesto fijo sí.

## 2. FAER del Estudio 1 para en la época 7 en muchas semillas

**Qué se observa.** Épocas de parada por semilla de evaluación (`04_stops.csv`):

| Modelo | FAER | GES-norm |
|---|---|---|
| MF | 58, **7**, 48, 44, 49, 46, 53, **7**, **7**, **7** | 58, 66, 28, 44, **12**, 44, 53, 24, **11**, 45 |
| LightGCN | 28, **13**, 25, **13**, 17, **10**, 24, 30, 25, 21 | 28, 33, 27, 33, 49, 27, 26, 30, 25, 26 |

La media de FAER en MF (32,6 épocas) no describe a ninguna semilla: son cuatro paradas en la época 7 y seis entre la 44 y la 58.

**Causa.** En las épocas 2 a 5 el modelo sale de la inicialización aleatoria y el Gini de validación sube de 0,53 a 0,995. FAER lee esa subida como "pérdida de equidad" y su puntaje queda muy negativo (hasta −60 con τ = 5,05). Con una época más bajo el umbral se completan las 6 seguidas y para en la 7. Que ocurra o no depende de si el puntaje de la época 6 o 7 supera τ por décimas (en la semilla 11 fue 3,6 frente a 5,05). GES-norm no tiene término de equidad, pero para en la 11–12 en dos semillas por la meseta del NDCG de validación entre las épocas 6 y 12.

**Consecuencia.** El resultado de H2 en MF mezcla dos regímenes. El documento del pipeline presenta "FAER, 33 épocas" como si fuera un punto de operación.

**Qué hacer.** No se reejecuta: H2 está preregistrada y se reporta tal cual. En el artículo, mostrar las paradas por semilla y decir que FAER v1 tenía este defecto. El Estudio 2 ya lo corrige con la salvaguarda (no parar antes del pico de Gini), y con ella FAER v1 para entre las épocas 14 y 49 y sigue sin mejorar la equidad, así que la conclusión se mantiene.

## 3. "Al mismo presupuesto" no se cumplió en el Estudio 1

**Qué se observa.**

| Modelo | Objetivo | Calibración: FAER (semillas 0, 1, 2) | Evaluación: FAER | Evaluación: GES-norm | Patience |
|---|---|---|---|---|---|
| MF | 24,8 | 7, 7, 44 (media 19,3) | 32,6 | 38,5 | 55,3 |
| LightGCN | 16,5 | 13, 22, 14 (media 16,3) | 20,6 | 30,4 | 33,3 |

**Causa.** Es consecuencia del punto 2. Con paradas en dos regímenes, la media de épocas no cambia de forma suave con τ, y la bisección no puede acertar el objetivo con tres semillas. En LightGCN, FAER y GES-norm pararon en épocas idénticas en las tres semillas de calibración y aun así se separaron 10 épocas en evaluación. `04_stopping_rules.py` no avisa cuando la calibración queda lejos del objetivo; `12_faer_v2_rules.py` sí.

**Qué hacer.** Declarar que H2 no comparó a igual presupuesto. No escribir "con el mismo presupuesto" para el Estudio 1. En el Estudio 2 sí se cumplió (25,4; 27,3 y 28,0 épocas frente a un objetivo de 27,7).

## 4. La mayor parte de la mejora de equidad ocurre con el modelo sobreentrenado

**Qué se observa** (Gini de prueba, media de semillas 10–19):

| Modelo | Gini máximo | En el pico de validación | En la época 200 | Parte de la bajada antes del pico |
|---|---|---|---|---|
| MF | 0,996 | 0,991 (época 45) | 0,942 | ~10% |
| LightGCN | 0,997 | 0,982 (época 30) | 0,880 | ~13% |

En la época 200 el NDCG de validación ya cayó al 79% de su máximo en MF y al 56% en LightGCN.

**Causa.** Sin regularización fuerte (`weight_decay` 0, `l2_reg` 1e-4), el modelo sigue ajustando el entrenamiento después del pico de validación. La pérdida de entrenamiento baja, la precisión baja en validación y en prueba, y la exposición se reparte.

**Consecuencia.** "Entrenar hasta el final baja el Gini en 0,05" es cierto, pero casi toda esa bajada se paga con un modelo peor según los dos conjuntos. Dentro de la zona en que entrenar todavía mejora la validación, el Gini apenas se mueve (de 0,996 a 0,991 en MF).

**Qué hacer.** Matizar la conclusión principal: la equidad la fija el presupuesto, y el presupuesto que la mejora de forma apreciable está más allá del punto donde el modelo deja de generalizar. Marcar el pico de validación en las figuras R1 y R2 ayudaría; es un cambio de figura, no de resultados.

## 5. GES es una regla distinta en MF y en LightGCN

**Qué se observa.** Emisiones por época: 3,1×10⁻⁷ kg en MF y 2,0×10⁻⁵ kg en LightGCN (65 veces más). Con el umbral n = 40, GES para cuando el NDCG de validación sube menos de:

| Modelo | Mejora mínima por época para seguir | Comportamiento |
|---|---|---|
| MF | 0,000012 | Solo para si el NDCG no sube durante 6 épocas; no se activa en 4 de 10 semillas; media 150,6 |
| LightGCN | 0,00081 | Para en la época 31,9 |

**Causa.** El umbral está en unidades absolutas (ΔNDCG por kg de CO₂) y LightGCN se entrenó en CPU a 14,6 s por época, frente a 0,5 s de MF en GPU. Esto también explica que en la figura R6 los factores ×0,5 y ×1 den el mismo resultado en MF: el umbral es tan pequeño que solo importa el signo de la mejora.

**Consecuencia.** H1a en MF compara Patience (época 45) con un modelo de la época 150, casi Full. El resultado es correcto pero no dice nada de una "parada verde".

**Qué hacer.** Dos cosas. Primero, verificar en el artículo de Spillo en qué unidades están sus emisiones (kg o g) y si su AER usa NDCG absoluto; si usan gramos, el umbral aquí está mal escalado por 1.000 y habría que declararlo. No pude comprobarlo. Segundo, usar esta diferencia como evidencia directa de que GES depende del hardware: es más fuerte que la simulación de R6. Además, las energías de MF y LightGCN no son comparables entre sí porque corrieron en dispositivos distintos.

## 6. Los brazos LoRA (H4) no evalúan lo que se quería

**Qué se observa** (`06_arms.csv`, media de 10 semillas):

| Brazo | NDCG@10 | Gini@10 | Exposición en videos "sin fase" |
|---|---|---|---|
| A0 sin adaptador | 0,186 | 0,892 | 21% |
| A1 LoRA global | 0,196 | 0,996 | 84% |
| A2 por fase | 0,184 | 0,996 | 94% |
| A3 favorece madurez | 0,185 | 0,996 | 95% |
| A4 grupos al azar | 0,191 | 0,996 | 83% |
| A5 mismo tamaño | 0,199 | 0,996 | 84% |

Todos los brazos quedan a un tercio del NDCG de recomendar lo popular (0,556) y del MF principal (0,57).

**Causa.** Los videos "sin fase" son los que tienen menos de 7 días de datos en la fecha de referencia, es decir, los recién subidos. Son el 36,5% del catálogo, el 36,9% de los positivos del 25% reciente con el que se adapta, y 8 de los 10 videos con más positivos recientes. La adaptación aprende esos videos y les da casi toda la exposición, pero solo tienen el 15,2% de los positivos de prueba. Los videos en crecimiento, a los que A2 da el rango mayor, son 315 (2,9%) y reciben el 0,1% de la exposición.

**Consecuencia.** H4 "no se cumple" es el resultado preregistrado y se reporta así. Pero la explicación no es que la fase no aporte: en este escenario, los videos que la adaptación mueve no tienen fase asignada, así que repartir rango por fase casi no puede influir. A2 y A3 son peores que los controles porque dan menos rango útil al grupo que concentra la señal.

**Qué hacer.** Reformular la conclusión de H4 como limitación del diseño, no como evidencia contra la fase. Si se quisiera una prueba válida haría falta otro estudio (asignar fase con menos días, o evaluar sobre validación); no es necesario para cerrar los Estudios 1 y 2. No se volvió a correr `06_lifecycle_arms.py`, así que estos números son los del archivo guardado.

## 7. Estudio 2: la corrección sube el NDCG de validación y baja el de prueba

**Qué se observa.** En la época de Patience, con las semillas de calibración, el NDCG de validación sube al corregir: 0,0204 (α = 0) → 0,0219 (α = 0,5). En prueba, a la época 28, baja de 0,603 a 0,575 (−4,6%).

**Causa.** La misma del punto 1: quitar peso a lo popular favorece a los videos recientes de la validación y perjudica en la small matrix.

**Consecuencia.** La condición "NDCG de validación ≥ 98% del de α = 0" para elegir α* nunca restringió nada, y por eso α* = 0,5 no protegió el NDCG de prueba. Es la razón por la que H7 falla frente a FAER v1.

**Qué hacer.** Explicarlo junto al resultado de H7. No hay nada que rehacer.

## 8. Cifras del documento del pipeline que no coinciden con los datos

| En el documento | En los datos | Fuente |
|---|---|---|
| 1.411 usuarios de prueba | 1.410 (se excluye el usuario 4445, sin positivos de entrenamiento) | `01_data_report.json` |
| "46 comprobaciones OK, 0 fallas" | 87 OK, 2 avisos, 1 desviación | `08_audit.json` |
| GES-norm y FAER "usan la mitad de las épocas de Patience" | 59% y 70% en MF; 62% y 91% en LightGCN | punto 3 |
| Tabla: Patience MF "55 épocas" con NDCG 0,574 | Se entrena 55,3 épocas pero las métricas son del modelo de la época 45,3 (la mejor vista) | `04_stops.csv` |
| Tabla: FAER MF "33 épocas" | Ninguna semilla para cerca de 33 | punto 2 |
| "La proporción espectral empieza en 0,99" | Empieza en 0,02 (época 1) y llega a 0,989 en la época 7; baja a 0,73 | logs |
| H2 "no se cumple" | En MF no hay diferencia; en LightGCN FAER tiene **más** Gini (+0,0091; p = 0,047) | `05_tests.json` |
| "lr 0.001" para ambos modelos (preregistro) | LightGCN usó 0,005 | `config.yaml` de `be9f7ff` |
| Puerta 3: comparación con el 92,9% de LHRL | Aquí es 61,6% | `02_phase_gates.json` |

## 9. Anomalías con explicación que no requieren acción

- **Gini bajo en la época 1 (0,48).** Un modelo aleatorio reparte la exposición al azar. El Gini por sí solo no mide equidad útil; por eso el Estudio 2 añadió la salvaguarda.
- **Spearman época–Gini con n = 100.** Son 10 semillas × 10 reglas, incluidas 6 variantes de GES casi iguales. El ρ (−0,889 y −0,995) vale como descripción; su valor p no, porque los puntos no son independientes.
- **Familia de Holm del Estudio 1.** El código corrige 8 pruebas juntas (dos modelos, más una prueba de NDCG por usuario que el preregistro no menciona). Es más estricto que corregir por modelo, y con la corrección por modelo las mismas hipótesis salen significativas.
- **Prueba de NDCG por usuario con p ≈ 0.** Tiene 1.410 usuarios y detecta diferencias mínimas; además compara reglas que pararon en épocas distintas (punto 3). No aporta más que la diferencia media.
- **α = 0 difiere de "sin corregir" en 2×10⁻⁶.** Empates en el top-10 al estandarizar puntajes.
- **Las semillas 0–2 de MF difieren en 7×10⁻⁵ entre estudios.** El entrenamiento en GPU de Apple no es determinista bit a bit.
- **El 36% de los videos queda sin fase y el crecimiento es el 2,9%.** Sale de la definición (mínimo 7 días de datos). No es un error, pero es la raíz del punto 6.
- **Dos filas de CodeCarbon descartadas** (`mf_s10`, `mf_s11` con Python 3.13) y una de 13 s en el Estudio 2. Corridas de prueba; ya están en el README.
- **La calibración del Estudio 2 no quedó commiteada antes de evaluar.** Ya documentada en el README como desviación.
- **`FAER v1` del Estudio 2 no es idéntico al FAER del Estudio 1.** Incluye la salvaguarda y se calibró con 10 semillas; el anexo lo declara.
