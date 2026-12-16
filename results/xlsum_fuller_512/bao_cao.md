## Kết quả đánh giá trên XL-Sum tiếng Việt

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 22.31 | 8.45 | 15.51 | 0.0 | 0 |
| Greedy | 26.71 | 11.07 | 19.49 | 16.0 | 0 |
| Consensus | 26.00 | 10.81 | 18.80 | 15.6 | 0 |
| Direct | 24.31 | 9.35 | 18.10 | 18.0 | 0 |
| LMCor-1 | 24.76 | 9.62 | 18.65 | 17.6 | 0 |
| LMCor-3 | 24.86 | 10.01 | 19.03 | 19.9 | 0 |

### Kiểm định Paired Bootstrap (95% CI, ROUGE-L)

- **LMCor-3 − Greedy**: ΔR-L = `-0.46`; KTC 95% `[-1.77, +0.83]`
- **LMCor-3 − LMCor-1**: ΔR-L = `+0.37`; KTC 95% `[-0.62, +1.34]`
- **LMCor-3 − Direct**: ΔR-L = `+0.92`; KTC 95% `[-0.12, +1.94]`
- **LMCor-3 − Consensus**: ΔR-L = `+0.22`; KTC 95% `[-1.05, +1.45]`