# paper108 · JAX 原版 iCANN 验证

| tofu | n | median R² | trimmed mean R² | R²>0.9 | median RMSE (kPa) | mean axial RMSE | mean peak err |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| silken | 34 | 1.0000 | 1.0000 | 32/34 | 0.0000 | 0.0683 | 0.1495 |
| firm | 33 | 1.0000 | 1.0000 | 32/33 | 0.0000 | 0.3144 | 0.6754 |
| extrafirm | 33 | 0.8433 | 0.8561 | 16/33 | 1.4072 | 2.3542 | 6.8237 |

逐条明细见 `artifacts/p1/icann_jax_validation.csv`。
