| Method | F1 | Fraction of comparisons | PC | Precision | Recall | Comparisons for PC = 0.8 | F1 all pairs |
|---|---|---|---|---|---|---|---|
| A: MSMP+ (replication) | 0.346 (0.056) | 5.9% | 0.67 | 0.29 | 0.45 | 13.9% | 0.290 |
| B: A + additions | 0.376 (0.049) | 20.0% | 0.86 | 0.30 | 0.53 | 13.9% | 0.340 |
| C: A + frequency selection | 0.444 (0.062) | 4.7% | 0.92 | 0.36 | 0.61 | 2.7% | 0.290 |
| D: B + frequency selection | 0.490 (0.069) | 4.5% | 0.91 | 0.39 | 0.66 | 2.5% | 0.340 |

| Frequent features removed from | Comparisons for PC = 0.8 |
|---|---|
| none (all features) | 13.9% |
| titles only | 20.5% |
| values only | 6.2% |
| both | 2.5% |

| Cut-off | 1 (none) | 0.5 | 0.3 | 0.2 | 0.1 | 0.05 |
|---|---|---|---|---|---|---|
| Best F1 | 0.376 | 0.365 | 0.364 | 0.368 | 0.393 | 0.490 |
| Fraction of comparisons | 20.0% | 1.7% | 2.4% | 6.2% | 10.6% | 4.5% |
