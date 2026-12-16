## Kết quả đánh giá Dịch máy Anh–Việt (MedEV)

| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy | 24.76 | 40.59 | 48.09 | 16.0 | 0 |
| Consensus | 24.06 | 40.12 | 47.91 | 15.2 | 0 |
| Direct | 23.90 | 39.37 | 45.23 | 20.7 | 0 |
| LMCor-1 | 28.80 | 45.07 | 52.32 | 20.7 | 0 |
| LMCor-3 | 30.21 | 46.51 | 54.23 | 21.9 | 0 |

### Kiểm định Paired Bootstrap (95% CI, BLEU)

- **LMCor-3 − Greedy**: Δ = `+4.70`; KTC 95% `[+3.11, +6.41]`
- **LMCor-3 − LMCor-1**: Δ = `+1.39`; KTC 95% `[+0.49, +2.34]`
- **LMCor-3 − Direct**: Δ = `+5.87`; KTC 95% `[+4.29, +7.49]`
- **LMCor-3 − Consensus**: Δ = `+5.30`; KTC 95% `[+3.60, +7.02]`