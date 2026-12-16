## Kết quả đánh giá trên XL-Sum tiếng Việt

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 22.31 | 8.45 | 15.51 | 0.0 | 0 |
| Greedy | 26.49 | 11.27 | 19.29 | 15.2 | 0 |
| Consensus | 26.18 | 11.00 | 19.19 | 13.3 | 0 |
| Direct | 26.49 | 11.68 | 19.97 | 9.0 | 0 |
| LMCor-1 | 27.16 | 12.25 | 20.81 | 8.2 | 0 |
| LMCor-3 | 27.41 | 12.23 | 20.83 | 9.4 | 0 |

### Kiểm định Paired Bootstrap (95% CI, ROUGE-L)

- **LMCor-3 − Greedy**: ΔR-L = `+1.55`; KTC 95% `[+0.39, +2.70]`
- **LMCor-3 − LMCor-1**: ΔR-L = `+0.02`; KTC 95% `[-0.93, +0.93]`
- **LMCor-3 − Direct**: ΔR-L = `+0.87`; KTC 95% `[-0.07, +1.75]`
- **LMCor-3 − Consensus**: ΔR-L = `+1.64`; KTC 95% `[+0.50, +2.81]`