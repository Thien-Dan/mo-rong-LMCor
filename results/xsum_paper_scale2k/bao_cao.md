## Kết quả đánh giá: Tái lập Bài báo gốc: Tóm tắt XSum (BBC Tiếng Anh)

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 16.44 | 1.75 | 12.31 | 0.0 | 0 |
| Greedy | 25.18 | 6.49 | 18.37 | 13.7 | 0 |
| Consensus | 25.40 | 6.73 | 18.57 | 14.5 | 0 |
| Oracle | 28.37 | 8.16 | 21.60 | 14.5 | 0 |
| Direct | 30.23 | 10.25 | 23.96 | 22.3 | 0 |
| LMCor-1 | 31.09 | 11.20 | 24.67 | 21.5 | 0 |
| LMCor-3 | 31.86 | 11.78 | 25.08 | 19.5 | 0 |

### Kiểm định Paired Bootstrap (95% CI, ROUGE-L)

- **LMCor-3 − Greedy**: Δ = `+6.72`; KTC 95% `[+5.49, +7.94]`
- **LMCor-3 − LMCor-1**: Δ = `+0.41`; KTC 95% `[-0.56, +1.38]`
- **LMCor-3 − Direct**: Δ = `+1.12`; KTC 95% `[-0.04, +2.46]`
- **LMCor-3 − Consensus**: Δ = `+6.51`; KTC 95% `[+5.27, +7.75]`
- **LMCor-3 − Oracle**: Δ = `+3.48`; KTC 95% `[+2.26, +4.69]`