| Budget | Method | Hyperparameter | NDCG@10 | Gini@10 | Coverage | APLT | Training energy (Wh) | ΔGini vs BPR (H8, p_Holm) | NDCG vs BPR at same Gini (H9, 95% CI) | Seeds beyond frontier | BPR epoch with same Gini | Energy vs BPR at same Gini (orig. / w/o s39 / re-measured) | H8 | H9 | Success |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B = 28 epochs | BPR (reference) | — | 0.601 ± 0.009 | 0.9949 ± 0.0004 | 0.055 ± 0.008 | 0.003 ± 0.000 | 0.048 | — | — | — | — | — | — | — | — |
| B = 28 epochs | BPR, no L2 (control) | — | 0.601 ± 0.009 | 0.9949 ± 0.0005 | 0.055 ± 0.008 | 0.003 ± 0.000 | 0.048 | — | — | — | — | — | — | — | — |
| B = 28 epochs | PopNeg | β = 1 | 0.291 ± 0.017 | 0.9721 ± 0.0013 | 0.209 ± 0.008 | 0.260 ± 0.024 | 0.056 | -0.0228 (0.006) | -45.3% [-47.3%, -43.6%] | 0/10 | 91.0 | 37% / 37% / 37% | yes | no | no |
| B = 28 epochs | ReSN | λ = 0.0001 | 0.240 ± 0.107 | 0.9012 ± 0.0356 | 0.374 ± 0.054 | 0.068 ± 0.026 | 0.061 | -0.0937 (0.006) | -47.4% [-58.4%, -35.0%] | 8/10 | 190.9 | 20% / 21% / 20% | yes | no | no |
| B = 28 epochs | PRISM | α = 0.25 | 0.569 ± 0.015 | 0.9907 ± 0.0012 | 0.105 ± 0.011 | 0.003 ± 0.000 | 0.049 | -0.0041 (0.006) | -2.0% [-2.9%, -1.3%] | 0/10 | 48.1 | 60% / 60% / 60% | yes | no | no |
| B2 = 82 epochs | BPR (reference) | — | 0.542 ± 0.015 | 0.9760 ± 0.0032 | 0.230 ± 0.014 | 0.053 ± 0.006 | 0.140 | — | — | — | — | — | — | — | — |
| B2 = 82 epochs | BPR, no L2 (control) | — | 0.542 ± 0.015 | 0.9762 ± 0.0032 | 0.229 ± 0.014 | 0.053 ± 0.006 | 0.140 | — | — | — | — | — | — | — | — |
| B2 = 82 epochs | PopNeg | β = 1 | 0.090 ± 0.008 | 0.9336 ± 0.0024 | 0.296 ± 0.006 | 0.765 ± 0.017 | 0.161 | -0.0425 (0.006) | -79.7% [-80.9%, -78.6%] | 10/10 | 200.0 | 48% / 49% / 48% | yes | no | — (secondary) |
| B2 = 82 epochs | ReSN | λ = 0.0001 | 0.153 ± 0.069 | 0.9400 ± 0.0144 | 0.239 ± 0.034 | 0.011 ± 0.007 | 0.177 | -0.0361 (0.006) | -67.3% [-74.7%, -58.4%] | 5/10 | 172.8 | 64% / 67% / 66% | yes | no | — (secondary) |
| B2 = 82 epochs | PRISM | α = 0.25 | 0.501 ± 0.021 | 0.9632 ± 0.0043 | 0.287 ± 0.014 | 0.052 ± 0.006 | 0.138 | -0.0128 (0.006) | -1.6% [-2.6%, -0.5%] | 0/10 | 113.1 | 73% / 75% / 76% | yes | no | — (secondary) |

Mean ± SD over evaluation seeds 30–39. Success = H8 and H9 at the main budget B. Energy vs BPR: energy the method needs at the budget, divided by the energy BPR needs to reach the same test Gini; three versions because runs resn/seed 39 and prism/seed 39 were interrupted by system sleep (metrics kept, energy re-measured).
