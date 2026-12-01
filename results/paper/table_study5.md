| Hypothesis | Estimate | Test | Result |
|---|---|---|---|
| H12: test Gini@10, FAER-S − Patience (same energy) | -0.0012 [95% CI -0.0023, -0.0003]; 5/10 seeds changed checkpoint | Wilcoxon p = 0.0625 | not supported |
| H13: test NDCG@10, relative difference | -0.67% [95% CI -1.24%, -0.19%] | margin −2% | non-inferior |

| Metric | Patience | Patience + FAER-S | FAER-S (0,1) variant | Full (200) |
|---|---|---|---|---|
| Epoch used | 48.3 ± 11.4 | 52.5 ± 9.3 | 53.9 ± 10.9 | 200.0 ± 0.0 |
| Epochs trained | 58.3 ± 11.4 | 58.3 ± 11.4 | 58.3 ± 11.4 | 200.0 ± 0.0 |
| NDCG@10 (test) | 0.5798 ± 0.0180 | 0.5758 ± 0.0164 | 0.5741 ± 0.0190 | 0.4468 ± 0.0100 |
| Gini@10 (test) | 0.9897 ± 0.0040 | 0.9885 ± 0.0040 | 0.9878 ± 0.0051 | 0.9420 ± 0.0036 |
| Catalog coverage | 0.123 ± 0.048 | 0.137 ± 0.043 | 0.143 ± 0.049 | 0.338 ± 0.010 |
| APLT | 0.0168 ± 0.0107 | 0.0197 ± 0.0107 | 0.0218 ± 0.0140 | 0.1874 ± 0.0093 |
| NDCG@10 (validation) | 0.0216 ± 0.0024 | 0.0214 ± 0.0026 | 0.0211 ± 0.0026 | 0.0163 ± 0.0009 |
| Training energy (Wh) | 0.0955 ± 0.0203 | 0.0955 ± 0.0203 | 0.0955 ± 0.0203 | 0.3244 ± 0.0165 |

KuaiRec, MF-BPR, evaluation seeds 50–59 (mean ± SD). FAER-S picks, among the epochs Patience already trained, the checkpoint closest to the ideal point (Kpatcha 2025, Eq. 3; weights 0.5/0.5) after the validation-Gini peak and with validation NDCG ≥ 95% of the best; training energy is identical to Patience by construction.
