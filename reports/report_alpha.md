# Alpha Master Benchmark Report

Validation Set: Physical `train_val.txt` (5% split, seed 42)

## Model Comparisons
| Architecture | Accuracy | Perplexity |
|--------------|----------|------------|
| Model 2: Transformer | 65.90% | N/A |
| Model 3: Heuristics  | 40.70% | 2.00 |

## N-Gram & Hybrid Sweep (N=5-13)
| Context window | N-Gram Acc | N-Gram Perp | Hybrid Acc | Hybrid Perp |
|----------------|------------|-------------|------------|-------------|
| N=5 | 81.06% | 3.96 | 80.36% | 1.97 |
| N=6 | 85.54% | 3.61 | 85.30% | 1.95 |
| N=7 | 87.76% | 3.68 | 87.30% | 1.93 |
| N=8 | 88.86% | 4.06 | 88.40% | 1.92 |
| N=9 | 89.36% | 4.79 | 88.94% | 1.91 |
| N=10 | 88.70% | 5.94 | 88.62% | 1.90 |
| N=11 | 88.52% | 7.63 | 88.84% | 1.89 |
| N=12 | 87.48% | 9.92 | 87.96% | 1.88 |
| N=13 | 86.00% | 12.85 | 86.70% | 1.88 |
