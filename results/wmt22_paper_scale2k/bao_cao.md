## Kết quả đánh giá: Tái lập Bài báo gốc: Dịch máy WMT22 Anh–Đức

| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy | 20.36 | 46.69 | 45.91 | 2.3 | 0 |
| Consensus | 20.01 | 46.35 | 45.94 | 2.0 | 0 |
| Oracle | 23.73 | 49.99 | 49.64 | 3.1 | 0 |
| Direct | 13.36 | 39.02 | 37.48 | 2.0 | 0 |
| LMCor-1 | 20.04 | 46.29 | 46.18 | 2.7 | 0 |
| LMCor-3 | 21.44 | 47.12 | 47.19 | 2.7 | 0 |

### Kiểm định Paired Bootstrap (95% CI, BLEU)

- **LMCor-3 − Greedy**: Δ = `+0.87`; KTC 95% `[-0.34, +2.14]`
- **LMCor-3 − LMCor-1**: Δ = `+0.78`; KTC 95% `[-0.18, +1.80]`
- **LMCor-3 − Direct**: Δ = `+7.06`; KTC 95% `[+5.39, +8.67]`
- **LMCor-3 − Consensus**: Δ = `+1.05`; KTC 95% `[-0.26, +2.43]`
- **LMCor-3 − Oracle**: Δ = `-2.12`; KTC 95% `[-3.33, -0.90]`