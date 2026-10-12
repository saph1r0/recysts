# Preregistro · GreenFair-KuaiRec

Fecha: 2026-09-28 · Commit: be9f7ff (debe ser anterior a cualquier corrida con semillas 10–19)

## Datos
KuaiRec. Train = big_matrix. Test = small_matrix. Positivo = watch_ratio > 2.
Validación = último 10% (por tiempo) de los positivos de cada usuario del train.

## Modelos
MF-BPR y LightGCN, dimensión 64, lr 0.001, hasta 200 épocas.
Semillas de calibración: 0, 1, 2. Semillas de evaluación: 10–19.

## Hipótesis

**H1 (bidireccional).** El Gini@10 en prueba cuando se para antes difiere del Gini@10 con early stopping estándar (patience = 10).
- H1a: GES con los umbrales de Spillo et al. (n = 40, k = 5).
- H1b: GES normalizado, calibrado a 50% de las épocas de patience.
- Prueba: Wilcoxon pareado sobre 10 semillas, Holm, α = 0.05.

**H2.** Al mismo presupuesto de épocas, FAER (λ = 1) tiene menor Gini@10 que GES normalizado y su NDCG@10 no es inferior en más de 2% relativo.
- Gini: Wilcoxon pareado sobre semillas, Holm.
- NDCG: límite inferior del IC 95% bootstrap de la diferencia relativa > −2%.

**H3.** La fase (definición LHRL) es válida: |Spearman(fase, log exposición)| < 0.30, y Kruskal-Wallis + Dunn-Holm muestran Decline < Growth y Decline < Mature.

**H4 (solo si H3 se cumple).** A2 o A3 superan a la vez a A4 (grupos aleatorios) y a A5 (LoRA global de igual tamaño) en NDCG@10 por usuario (Wilcoxon, Holm).

## Qué se reporta pase lo que pase
Todas las reglas, los dos modelos, las 10 semillas y cualquier hipótesis que no se cumpla.
