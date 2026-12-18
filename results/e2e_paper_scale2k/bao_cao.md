## Kết quả Tái lập Bài báo gốc: E2E NLG (cleaned)

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy | 70.13 | 42.88 | 52.65 | 0.4 | 0 |
| Consensus | 70.10 | 42.53 | 52.61 | 0.4 | 0 |
| Oracle | 71.55 | 44.40 | 54.87 | 0.4 | 0 |
| Direct | 73.93 | 47.57 | 55.29 | 0.4 | 0 |
| LMCor-1 | 74.41 | 48.33 | 56.50 | 0.8 | 0 |
| LMCor-3 | 74.34 | 48.34 | 56.16 | 0.0 | 0 |

### Kiểm định Paired Bootstrap (95% CI, ROUGE-L)

- **LMCor-3 − Greedy**: Δ = `+3.51`; KTC 95% `[+2.28, +4.68]`
- **LMCor-3 − LMCor-1**: Δ = `-0.34`; KTC 95% `[-1.08, +0.48]`
- **LMCor-3 − Direct**: Δ = `+0.87`; KTC 95% `[+0.06, +1.68]`
- **LMCor-3 − Consensus**: Δ = `+3.55`; KTC 95% `[+2.30, +4.80]`
- **LMCor-3 − Oracle**: Δ = `+1.29`; KTC 95% `[+0.13, +2.43]`