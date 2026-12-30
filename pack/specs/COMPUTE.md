# Compute plan
| Where | Use | Not for |
|---|---|---|
| Local | pure Python tests, editing | PyTorch |
| GitHub Actions CPU | tests, leakage check, 30-step smoke on every push | comparisons |
| Kaggle T4 | all comparison runs | - |
| Kaggle TPU | seed/sweep fan-out, after parity check | mixing with T4 numbers in one table |

Funnel: smoke (30 steps) -> screen (1,000 steps, 1 seed) -> 5,000 steps -> 3 seeds -> 20,000 steps.
A candidate moves on only if it beats its own control by more than the seed noise measured in P03.
Check quota before every launch. Save checkpoints so a killed kernel can resume.
