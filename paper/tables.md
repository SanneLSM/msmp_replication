| Method | F1 | Fraction of comparisons | PC | Precision | Recall | Comparisons for PC = 0.8 | F1 all pairs |
|---|---|---|---|---|---|---|---|
| A: MSMP+ (replication) | 0.346 (0.056) | 5.9% | 0.67 | 0.29 | 0.45 | 13.9% | 0.290 |
| B: A + additions | 0.376 (0.049) | 20.0% | 0.86 | 0.30 | 0.53 | 13.9% | 0.340 |
| C: B + frequency selection | 0.566 (0.068) | 1.9% | 0.89 | 0.48 | 0.70 | 1.2% | 0.340 |
| D: A + frequency selection | 0.506 (0.046) | 2.0% | 0.88 | 0.43 | 0.64 | 1.3% | 0.290 |

| Frequent features removed from | Comparisons for PC = 0.8 |
|---|---|
| none (all features) | 13.9% |
| titles only | 21.2% |
| values only | 7.0% |
| both | 1.2% |

| Cut-off | 1 (none) | 0.5 | 0.3 | 0.2 | 0.1 | 0.05 | 0.03 | 0.02 |
|---|---|---|---|---|---|---|---|---|
| Best F1 | 0.376 | 0.365 | 0.364 | 0.368 | 0.393 | 0.490 | 0.529 | 0.566 |
| Fraction of comparisons | 20.0% | 1.7% | 2.4% | 6.2% | 10.6% | 4.5% | 2.8% | 1.9% |
