# Mở rộng LMCor cho Tiếng Việt (Tóm tắt XL-Sum & Dịch máy Y khoa MedEV)

Cài đặt lại và mở rộng phương pháp **LMCor** (*Small Language Models Improve Giants by Rewriting Their Outputs*, Vernikos et al., **EACL 2024**) sang **tiếng Việt** trên hai tác vụ:
1. **Tóm tắt tin tức tiếng Việt** — bộ dữ liệu **XL-Sum Tiếng Việt** (`csebuetnlp/xlsum`, tin BBC Tiếng Việt).
2. **Dịch máy Anh–Việt chuyên ngành y khoa** — bộ dữ liệu **MedEV** (`nhuvo/MedEV`).

Hệ thống giữ **LLM sinh ứng viên cố định** (`Qwen2.5-1.5B-Instruct` / `Qwen2.5-3B-Instruct`) và huấn luyện một **mô hình nhỏ hơn nhiều** (`Qwen2.5-0.5B-Instruct`, nhỏ hơn 3×–6×) bằng **LoRA** để đọc văn bản nguồn cùng nhiều bản nháp và **viết lại** thành đầu ra tốt hơn (suy luận **Beam Search `beam=5`**).

---

## Kết quả nổi bật (`scale2k`: 2.000 train / 128 dev / 256 test, `beam=5`)

| Tác vụ | LLM cố định → Corrector | Chỉ số | Greedy (LLM) | Consensus (MBR) | Direct (0.5B) | LMCor-1 | **LMCor-3** | Paired Bootstrap 95% CI (vs Greedy) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Tóm tắt XL-Sum** | 1.5B → 0.5B (**3×**) | ROUGE-L | 19,29 | 19,19 | 19,97 | 20,81 | **20,83** | **`+1,55 [+0,39, +2,70]`** |
| **Dịch máy MedEV** | 3B → 0.5B (**6×**) | BLEU | 24,76 | 24,06 | 23,90 | 28,80 | **30,21** | **`+4,70 [+3,11, +6,41]`** |

- Trên **XL-Sum tiếng Việt**, `LMCor-3` vượt `Greedy` (+1,55 R-L) và `Consensus` (+1,64 R-L) có ý nghĩa thống kê 95%, đồng thời **giảm gần một nửa lỗi sinh số mới** (15,2% → 9,4%).
- Trên **MedEV Anh–Việt**, `LMCor-3` đạt **30,21 BLEU / 46,51 chrF++ / 54,23 ROUGE-L**, vượt toàn diện cả `Greedy 3B`, `Consensus`, `Direct` lẫn `LMCor-1` có ý nghĩa thống kê 95%.

Xem phân tích đầy đủ (gồm mốc 512 mẫu vs 2.000 mẫu, đường cong `dev loss`, biểu đồ và ví dụ định tính) tại **[RESULTS.md](RESULTS.md)**.

---

## Cấu trúc dự án

```text
mo-rong-LMCor/
├── README.md                                  # Tài liệu tổng quan & hướng dẫn chạy
├── RESULTS.md                                 # Báo cáo kết quả thực nghiệm chi tiết
├── requirements.txt                           # Thư viện Python cần thiết
├── main.py                                    # CLI điều phối toàn hệ thống (run/generate/train/evaluate)
├── src/
│   ├── __init__.py
│   ├── config.py                              # Cấu hình tập trung (smoke/pilot/fuller/scale2k/5k/10k)
│   ├── utils.py                               # Chuẩn hóa Unicode NFC, atomic JSON, nạp model & dọn VRAM
│   ├── data.py                                # Tải XL-Sum & MedEV, lọc trùng SHA-256 chống rò rỉ
│   ├── generator.py                           # Giai đoạn 1: LLM cố định sinh K ứng viên + cache an toàn
│   ├── trainer.py                             # Giai đoạn 2: LoRA, Masked CE (-100), Best Checkpoint & Resume
│   ├── evaluator.py                           # ROUGE tiếng Việt, sacreBLEU, chrF++, Paired Bootstrap 95% CI
│   └── reporter.py                            # Xuất ket_qua.json, diem.csv, bao_cao.md và biểu đồ SVG
├── notebooks/
│   ├── colab_train.ipynb                      # Notebook chạy trọn bộ trên Google Colab (T4 / L4 / A100)
│   ├── kaggle_acc1_generate_and_direct.ipynb  # Chia tải Kaggle Acc 1 (Stage 1 + Direct)
│   ├── kaggle_acc2_lmcor1.ipynb               # Chia tải Kaggle Acc 2 (LMCor-1)
│   └── kaggle_acc3_lmcor3.ipynb               # Chia tải Kaggle Acc 3 (LMCor-3)
├── results/
│   ├── xlsum_fuller_512/                      # Kết quả XL-Sum mốc 512 mẫu (beam=1)
│   ├── xlsum_scale2k/                         # Kết quả XL-Sum mốc 2.000 mẫu (beam=5)
│   └── medev_mt_scale2k/                      # Kết quả MedEV mốc 2.000 mẫu (3B → 0.5B, beam=5)
└── docs/
    ├── Giai_thich_toan_bo_LMCor_va_thuc_nghiem.md  # Tài liệu giải thích chi tiết lý thuyết & Q&A
    ├── Trinh_bay_bai_bao_LMCor.tex            # Mã nguồn slide LaTeX Beamer (26 trang)
    └── Trinh_bay_bai_bao_LMCor.pdf            # Bản PDF trình chiếu hoàn chỉnh
```

---

## Cài đặt & Sử dụng

### 1. Cài đặt môi trường (Local / Colab / Kaggle)
Yêu cầu Python 3.10+ có PyTorch CUDA (GPU ≥ 6 GB VRAM cho 1.5B, ≥ 12 GB VRAM cho 3B):

```bash
git clone https://github.com/Thien-Dan/mo-rong-LMCor.git
cd mo-rong-LMCor
pip install -r requirements.txt
```

### 2. Chạy bằng dòng lệnh (CLI)

**Tác vụ 1 — Tóm tắt tin tức tiếng Việt (`XL-Sum`):**
```bash
python main.py run --task xlsum --profile scale2k --num_beams 5 --gen_batch_size 16 --train_batch_size 4
```

**Tác vụ 2 — Dịch máy Anh–Việt y khoa (`MedEV`, `Qwen2.5-3B → 0.5B`):**
```bash
python main.py run --task mt --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4
```

Các lệnh con hỗ trợ chạy tách giai đoạn (tự động tái sử dụng cache ứng viên và best checkpoint):
```bash
python main.py generate --task mt --profile scale2k
python main.py train --task mt --profile scale2k --variants Direct LMCor-1 LMCor-3
python main.py evaluate --task mt --profile scale2k
```

### 3. Chạy trên Google Colab / Kaggle
- **Google Colab:** Mở [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb), chọn GPU T4/L4, chỉnh `TASK` (`"mt"` hoặc `"xlsum"`) và `PROFILE` (`"scale2k"`, `"scale5k"`, `"scale10k"`) rồi bấm **Run All**. Hệ thống tự lưu cache ứng viên theo lô và **Best Checkpoint** sau mỗi epoch lên Google Drive để tự động resume nếu mất kết nối.
- **Kaggle (chia tải 3 tài khoản):** Sử dụng 3 notebook trong [`notebooks/`](notebooks/).

---

## Tài liệu tham khảo
- Vernikos et al. (2024), *Small Language Models Improve Giants by Rewriting Their Outputs*. [EACL 2024](https://aclanthology.org/2024.eacl-long.165/)
- Hasan et al. (2021), *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*. [Findings of ACL-IJCNLP 2021](https://aclanthology.org/2021.findings-acl.413/)
- MedEV Vietnamese Medical Parallel Corpus: [`nhuvo/MedEV`](https://huggingface.co/datasets/nhuvo/MedEV)
- Qwen2.5 Models: [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
