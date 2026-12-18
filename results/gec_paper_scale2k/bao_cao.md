## Kết quả đánh giá: Tái lập Bài báo gốc: Sửa lỗi ngữ pháp (GEC)

| Phương pháp | Precision | Recall | F0.5 | ROUGE-L | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy | 48.59 | 53.32 | 49.47 | 89.96 | 0 |
| Consensus | 48.86 | 54.15 | 49.84 | 90.04 | 0 |
| Oracle | 54.21 | 58.22 | 54.97 | 91.06 | 0 |
| Direct | 63.84 | 52.37 | 61.16 | 93.72 | 0 |
| LMCor-1 | 62.87 | 53.69 | 60.79 | 93.87 | 0 |
| LMCor-3 | 60.93 | 53.76 | 59.34 | 93.54 | 0 |

### Kiểm định Paired Bootstrap (95% CI, F0.5)

- **LMCor-3 − Greedy**: Δ = `+9.39`; KTC 95% `[+4.80, +13.89]`
- **LMCor-3 − LMCor-1**: Δ = `+0.56`; KTC 95% `[-1.61, +2.68]`
- **LMCor-3 − Direct**: Δ = `+3.23`; KTC 95% `[-0.64, +7.15]`
- **LMCor-3 − Consensus**: Δ = `+9.52`; KTC 95% `[+5.18, +13.93]`
- **LMCor-3 − Oracle**: Δ = `+5.04`; KTC 95% `[+0.59, +9.57]`