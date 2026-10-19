| Hypothesis | Estimate | p (Wilcoxon) | p_Holm | Result |
|---|---|---|---|---|
| H10: Spearman ρ(epoch, test Gini@10) per seed, from the validation-Gini peak to epoch 200 | median ρ = -1.000 (range -1.000 to -0.999) | 0.0020 | 0.0039 | supported |
| H11: test Gini@10, Patience − Full | +0.0629 [95% CI +0.0608, +0.0648] | 0.0020 | 0.0039 | replicated |

| Metric | Patience | Full (200) |
|---|---|---|
| Epoch used | 50.6 ± 6.3 | 200.0 ± 0.0 |
| Epochs trained | 60.6 ± 6.3 | 200.0 ± 0.0 |
| NDCG@10, random exposures | 0.402 ± 0.002 | 0.403 ± 0.001 |
| NDCG@10, full catalog (descriptive) | 0.0037 ± 0.0001 | 0.0031 ± 0.0001 |
| Gini@10 | 0.9750 ± 0.0036 | 0.9122 ± 0.0005 |
| Catalog coverage | 0.330 ± 0.012 | 0.538 ± 0.002 |
| APLT | 0.016 ± 0.002 | 0.062 ± 0.001 |
| σ₁²/Σσₖ² | 0.809 ± 0.030 | 0.570 ± 0.003 |
| Training time (s) | 11.5 ± 1.2 | 37.7 ± 0.8 |
| Training energy (Wh) | 0.049 ± 0.005 | 0.163 ± 0.007 |

KuaiRand-Pure, MF-BPR, evaluation seeds 40–49 (mean ± SD). Positive = long_view (fallback rule: with play/duration > 2 there were 0.21 test positives per user). Gini, coverage and APLT over 26,165 test users with training positives; NDCG over the 17,760 with ≥ 1 test positive, ranking only each user's randomly exposed videos. 1,120 test users without training positives were excluded; catalog = 7,344 videos. Holm correction over H10 and H11.
