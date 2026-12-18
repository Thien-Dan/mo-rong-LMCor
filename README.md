# Tái lập & Mở rộng LMCor (EACL 2024): Đủ 4 Tác vụ Bài báo gốc + 2 Tác vụ Tiếng Việt

Dự án tái lập **đủ 4/4 tác vụ thực nghiệm** của bài báo **LMCor** (*Small Language Models Improve Giants by Rewriting Their Outputs*, Vernikos et al., **EACL 2024**) trên các bộ dữ liệu gốc (**GEC**, **E2E NLG cleaned**, **XSum**, **WMT22 En–De**) và **mở rộng sang tiếng Việt** trên 2 tác vụ (**Tóm tắt XL-Sum Tiếng Việt** và **Dịch máy Anh–Việt y khoa MedEV**).

Ý tưởng cốt lõi của LMCor là **giữ nguyên LLM sinh ứng viên cố định** (không cần fine-tune mô hình lớn) và huấn luyện một **mô hình nhỏ hơn nhiều** (*Corrector*, nhỏ hơn 3×–6×) bằng dữ liệu có nhãn để đọc đồng thời văn bản nguồn và nhiều bản nháp do LLM sinh ra, từ đó **chọn lọc, tổng hợp và viết lại** thành đầu ra chất lượng cao hơn.

---

## 1. Link Repository & Tài nguyên liên quan

- **Repository GitHub:** [https://github.com/Thien-Dan/mo-rong-LMCor](https://github.com/Thien-Dan/mo-rong-LMCor)
  ```bash
  git clone https://github.com/Thien-Dan/mo-rong-LMCor.git
  ```
- **Bài báo gốc (EACL 2024):** [Small Language Models Improve Giants by Rewriting Their Outputs](https://aclanthology.org/2024.eacl-long.165/)
- **Báo cáo kết quả chi tiết:** [`RESULTS.md`](RESULTS.md)
- **Tài liệu giải thích lý thuyết & Q&A:** [`docs/Giai_thich_toan_bo_LMCor_va_thuc_nghiem.md`](docs/Giai_thich_toan_bo_LMCor_va_thuc_nghiem.md)
- **Slide trình bày (26 trang PDF):** [`docs/Trinh_bay_bai_bao_LMCor.pdf`](docs/Trinh_bay_bai_bao_LMCor.pdf)

---

## 2. Cấu trúc thư mục

```text
mo-rong-LMCor/
├── README.md                                  # Tài liệu tổng quan, hướng dẫn cài đặt & chạy hệ thống
├── RESULTS.md                                 # Báo cáo chi tiết toàn bộ số liệu, dev loss & case study
├── requirements.txt                           # Danh sách thư viện Python và phiên bản khóa
├── .gitignore                                 # Loại trừ cache, trọng số nặng (*.safetensors, *.pt)
├── main.py                                    # Điểm vào CLI điều phối 4 lệnh: run / generate / train / evaluate
│
├── src/                                       # Mã nguồn mô-đun cốt lõi
│   ├── __init__.py
│   ├── config.py                              # Cấu hình tập trung (task, profiles, model IDs, siêu tham số)
│   ├── utils.py                               # Chuẩn hóa Unicode NFC, ghi JSON atomic, nạp model, dọn VRAM
│   ├── data.py                                # Tải XL-Sum & MedEV, lọc trùng SHA-256 chống rò rỉ, chia split
│   ├── generator.py                           # Giai đoạn 1: LLM cố định sinh K ứng viên + cache theo lô
│   ├── trainer.py                             # Giai đoạn 2: Fine-tune LoRA, Masked CE (-100), Best Checkpoint & Resume
│   ├── evaluator.py                           # Đo ROUGE tiếng Việt, sacreBLEU, chrF++, Paired Bootstrap 95% CI
│   └── reporter.py                            # Xuất ket_qua.json, diem.csv, bao_cao.md, du_doan.jsonl & biểu đồ SVG
│
├── notebooks/                                 # Bộ notebook chạy thực nghiệm trên Cloud GPU
│   ├── colab_train.ipynb                      # Notebook chạy trọn bộ trên Google Colab (T4 / L4 / A100)
│   ├── kaggle_acc1_generate_and_direct.ipynb  # Chia tải Kaggle Acc 1: Stage 1 + nhánh Direct
│   ├── kaggle_acc2_lmcor1.ipynb               # Chia tải Kaggle Acc 2: nhánh LMCor-1
│   └── kaggle_acc3_lmcor3.ipynb               # Chia tải Kaggle Acc 3: nhánh LMCor-3
│
├── results/                                   # Lưu kết quả thực nghiệm đầy đủ cho cả 6 tác vụ
│   ├── gec_paper_scale2k/                     # Gốc 1: Sửa lỗi ngữ pháp GEC (CoEdIT + JFLEG)
│   ├── e2e_paper_scale2k/                     # Gốc 2: E2E NLG (cleaned), 2.000 mẫu (3B -> 0.5B, beam=5)
│   ├── xsum_paper_scale2k/                    # Gốc 3: Tóm tắt XSum (BBC Tiếng Anh)
│   ├── wmt22_paper_scale2k/                   # Gốc 4: Dịch máy WMT22 Anh–Đức
│   ├── xlsum_fuller_512/                      # VN 1: XL-Sum Tiếng Việt mốc 512 mẫu (beam=1)
│   ├── xlsum_scale2k/                         # VN 1: XL-Sum Tiếng Việt mốc 2.000 mẫu (beam=5)
│   └── medev_mt_scale2k/                      # VN 2: MedEV Anh–Việt mốc 2.000 mẫu (3B -> 0.5B, beam=5)
│
└── docs/                                      # Slide và tài liệu tổng hợp
    ├── Giai_thich_toan_bo_LMCor_va_thuc_nghiem.md
    ├── Trinh_bay_bai_bao_LMCor.tex
    └── Trinh_bay_bai_bao_LMCor.pdf
```

---

## 3. Chuẩn bị môi trường & Cài đặt thư viện

### 3.1. Yêu cầu phần cứng & phần mềm
- **Python:** 3.10 – 3.12 (khuyến nghị chạy trên Linux/Colab/Kaggle hoặc Windows có CUDA).
- **PyTorch có CUDA:** Cài đặt tương thích GPU từ [pytorch.org](https://pytorch.org/get-started/locally/) *(Google Colab và Kaggle đã cài sẵn)*.
- **GPU VRAM khuyến nghị:**
  - Tác vụ 1 (`Qwen2.5-1.5B` → `0.5B`): tối thiểu **6 GB VRAM** (chạy mượt trên RTX 4050 / Colab T4 / L4).
  - Tác vụ 2 (`Qwen2.5-3B` → `0.5B`): tối thiểu **12–16 GB VRAM** (chạy mượt trên Colab T4 16 GB / L4 24 GB).
- **Kết nối Internet** (lần chạy đầu để tải dữ liệu và checkpoint công khai từ Hugging Face).

### 3.2. Cài đặt thư viện
```bash
git clone https://github.com/Thien-Dan/mo-rong-LMCor.git
cd mo-rong-LMCor

# (Tùy chọn trên máy local) Tạo môi trường ảo
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate

# Cài đặt toàn bộ thư viện cần thiết
pip install -r requirements.txt
```

**Các thư viện chính trong `requirements.txt`:**
- `transformers==4.51.3`: nạp tokenizer, mô hình Qwen2.5 và giải mã `generate()` (greedy, top-$p$, beam search).
- `peft==0.15.2`: cài đặt bộ điều hợp **LoRA** cho mô hình corrector 0.5B.
- `accelerate==1.6.0`: hỗ trợ quản lý thiết bị và kiểu dữ liệu `bfloat16` / `float16`.
- `huggingface-hub>=0.25.0`: tự động tải dữ liệu XL-Sum, MedEV và checkpoint model theo đúng `revision`.
- `numpy>=1.26.0`: tính toán ma trận điểm và chạy kiểm định Paired Bootstrap 2.000 lần.
- `sacrebleu>=2.4.0`: tính chuẩn Corpus/Sentence **BLEU** và **chrF++** cho tác vụ dịch máy Anh–Việt.

---

## 4. Chuẩn bị dữ liệu

Hệ thống tự động tải dữ liệu trực tiếp từ Hugging Face Hub qua `src/data.py` (không cần tải tay), sau đó thực hiện làm sạch và tách tập **chống rò rỉ dữ liệu tuyệt đối**.

### 4.1. Sáu bộ dữ liệu sử dụng (4 tái lập bài báo gốc + 2 mở rộng Tiếng Việt)
- **4 bộ tái lập bài báo gốc (`Qwen2.5-3B → 0.5B` LoRA, tỷ lệ 6×, `scale2k`, `beam = 5`):**
  - `--task gec`: **Sửa lỗi ngữ pháp tiếng Anh** — train/dev từ [`grammarly/coedit`](https://huggingface.co/datasets/grammarly/coedit) (`task="gec"`), test multi-ref từ [`jhu-clsp/jfleg`](https://huggingface.co/datasets/jhu-clsp/jfleg) (4 bản sửa chuẩn/câu), đo **Edit $F_{0.5}$**.
  - `--task e2e`: **E2E NLG (cleaned)** — 3 file CSV chính thức từ [`tuetschek/e2e-cleaning`](https://github.com/tuetschek/e2e-cleaning), đo **multi-ref ROUGE-1/2/L**.
  - `--task xsum`: **Tóm tắt XSum** — 3 file Parquet chính thức từ [`EdinburghNLP/xsum`](https://huggingface.co/datasets/EdinburghNLP/xsum), đo **ROUGE-1/2/L**.
  - `--task wmt22`: **Dịch máy WMT22 Anh–Đức** — train/dev từ [`wmt/wmt19`](https://huggingface.co/datasets/wmt/wmt19) (`de-en`), test **WMT22 En–De chính thức** tải tự động qua `sacrebleu`, đo **BLEU & chrF++**.
- **2 bộ mở rộng Tiếng Việt:**
  1. **Tác vụ 1 — Tóm tắt tin tức tiếng Việt (`--task xlsum`):**
   - **Nguồn:** [`csebuetnlp/xlsum`](https://huggingface.co/datasets/csebuetnlp/xlsum) (`data/vietnamese_XLSum_v2.0.tar.bz2`, khóa `revision=30fece425f9a3866e04321773ca7a80056d55ca6`).
   - **Nội dung:** Các bài báo BBC Tiếng Việt kèm tóm tắt trừu tượng 1–2 câu (~30 từ) đã tách khỏi thân bài.
   - **Kích thước gốc sau lọc trùng:** `train = 32.104`, `dev = 4.013`, `test = 4.012` bài.
   - **Giới hạn độ dài:** bài báo nguồn cắt tối đa `448` token, bài báo trong 2 ví dụ few-shot cắt `100` token, độ dài tóm tắt sinh tối đa `72` token.

2. **Tác vụ 2 — Dịch máy Anh–Việt Y khoa (`--task mt`):**
   - **Nguồn:** [`nhuvo/MedEV`](https://huggingface.co/datasets/nhuvo/MedEV) (`train.en.txt`, `train.vi.txt`, `val.en.new.txt`, `val.vi.new.txt`, `test.en.new.txt`, `test.vi.new.txt`).
   - **Nội dung:** Các cặp câu song ngữ Anh–Việt chuyên ngành y khoa (~20–30 từ/câu).
   - **Giới hạn độ dài:** câu nguồn tiếng Anh cắt tối đa `128` token, bản dịch tiếng Việt sinh tối đa `128` token, sử dụng `4` ví dụ few-shot.

### 4.2. Quy trình làm sạch & Chống rò rỉ dữ liệu (`src/data.py`)
1. **Chuẩn hóa Unicode NFC:** Gom gọn khoảng trắng và đưa toàn bộ dấu tiếng Việt (kể cả bài cũ mã tổ hợp NFD) về chuẩn dựng sẵn NFC để tránh lệch điểm ROUGE/BLEU.
2. **Lọc trùng xuyên suốt `train / dev / test`:** Loại bỏ mọi mẫu rỗng, trùng `id`, hoặc trùng mã băm **SHA-256** của văn bản nguồn đã chuẩn hóa.
3. **Tách riêng ví dụ few-shot (`demos`):** Lấy ngẫu nhiên với `seed = 42` các mẫu làm ví dụ few-shot từ `train` và **loại bỏ hoàn toàn** khỏi tập huấn luyện LoRA.
4. **Các profile quy mô dữ liệu** cấu hình sẵn trong `src/config.py`:

| Profile | `train` | `dev` | `test` | Epochs | Mục đích |
|---|---:|---:|---:|---:|---|
| `smoke` | 8 | 4 | 6 | 1 | Kiểm tra nhanh pipeline (1–2 phút) |
| `pilot` | 96 | 24 | 64 | 3 | Thử nghiệm thăm dò |
| `fuller` | 512 | 64 | 256 | 3 | Thí nghiệm dữ liệu ít (đối chiếu Hình 3 bài báo gốc) |
| `scale2k` | 2.000 | 128 | 256 | 3 | **Thí nghiệm chính của nhóm** |
| `scale5k` | 5.000 | 128 | 256 | 3 | Mở rộng quy mô trung bình |
| `scale10k` | 10.000 | 128 | 256 | 3 | Mở rộng quy mô lớn (ngưỡng Hình 3 bài báo gốc) |

---

## 5. Quá trình chạy của nhóm & Cấu trúc hệ thống

### 5.1. Kiến trúc đường ống 4 bước

```text
[1. Dữ liệu sạch]           [2. Giai đoạn 1: LLM cố định]        [3. Giai đoạn 2: Corrector LoRA]        [4. Đánh giá & Báo cáo]
XL-Sum / MedEV        --->  Qwen2.5-1.5B (XL-Sum)          --->  Qwen2.5-0.5B-Instruct             --->  Beam Search (beam=5)
- Unicode NFC               Qwen2.5-3B   (MedEV)                 - 3 nhánh: Direct / LMCor-1 / 3         - ROUGE-1/2/L (XL-Sum)
- Lọc trùng SHA-256         - Đóng băng hoàn toàn                - LoRA (r=8, alpha=16, q/v_proj)        - BLEU, chrF++, R-L (MedEV)
- Tách riêng demos          - Sinh K=3 ứng viên:                 - Masked CE (che prompt = -100)         - Paired Bootstrap 95% CI
                              1 Greedy + 2 Top-p (T=0.8, p=0.9)  - Token-weighted Grad Accum             - Tỷ lệ "Có số mới (%)"
                            - Lưu cache theo lô (tự resume)      - Lưu Best Checkpoint theo dev loss     - Xuất JSON, CSV, MD, SVG
```

### 5.2. Cấu trúc kỹ thuật cốt lõi
- **Giai đoạn 1 (`src/generator.py`):** LLM cố định sinh tập ứng viên $C = \{c_1, c_2, c_3\}$ với $c_1$ giải mã greedy và $c_2, c_3$ lấy mẫu top-$p$ (`temperature=0.8, top_p=0.9`). Kết quả được lưu cache atomic theo hash cấu hình (`candidates_<hash>.json`) sau mỗi lô để tự nối tiếp nếu môi trường ngắt kết nối.
- **Giai đoạn 2 (`src/trainer.py`):** Huấn luyện cùng backbone `Qwen2.5-0.5B-Instruct` cho 3 điều kiện đối chứng công bằng:
  - `Direct`: chỉ đọc văn bản nguồn $x$.
  - `LMCor-1`: đọc văn bản nguồn $x$ + 1 ứng viên greedy $c_1$.
  - `LMCor-3`: đọc văn bản nguồn $x$ + cả 3 ứng viên $c_1, c_2, c_3$.
  - Tối ưu hóa bằng **AdamW** (`lr = 2e-4`, `grad_clip = 1.0`, `train_batch_size = 4`, `grad_accum = 3`, hiệu dụng = 12) với **LoRA** ($h = W_0 x + \frac{\alpha}{r} B A x$, $r=8, \alpha=16, \text{dropout}=0{,}05$ trên `q_proj`, `v_proj`), **Masked Cross-Entropy** (che prompt bằng `-100`) và **tích lũy gradient theo trọng số token**.
  - **Lưu Best Checkpoint & Auto-Resume:** Cuối mỗi epoch, hệ thống đo `dev loss`; mỗi khi cải thiện sẽ lưu ngay vào `adapters/<nhánh>/best/` và lưu `last/` + `optimizer.pt` + `training_state.json`. Khi hoàn tất, hệ thống nạp đúng **Best Checkpoint** để chạy **Beam Search (`num_beams = 5`)** trên 256 mẫu test.
- **Giai đoạn 3 (`src/evaluator.py`, `src/reporter.py`):** So sánh đồng thời với `Lead-1` (cho XL-Sum), `Greedy` (đầu ra gốc của LLM), `Consensus` (chọn ứng viên đồng thuận nhất theo ROUGE-L trung bình — không dùng đáp án), tính kiểm định **Paired Bootstrap 95% CI (2.000 lần)** và tỷ lệ sinh số mới.

### 5.3. Lệnh chạy thực tế của nhóm

**Chạy trọn bộ qua CLI (`main.py`):**
```bash
# 4 tác vụ tái lập bài báo gốc (gec / e2e / xsum / wmt22, 2.000 mẫu, beam=5, Qwen2.5-3B -> 0.5B)
python main.py run --task gec   --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4
python main.py run --task e2e   --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4
python main.py run --task xsum  --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4
python main.py run --task wmt22 --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4

# 2 tác vụ mở rộng Tiếng Việt (XL-Sum & MedEV)
python main.py run --task xlsum --profile scale2k --num_beams 5 --gen_batch_size 16 --train_batch_size 4

# Tác vụ 2: Dịch máy Anh–Việt MedEV (2.000 mẫu, beam=5, Qwen2.5-3B -> 0.5B)
python main.py run --task mt --profile scale2k --generator_id Qwen/Qwen2.5-3B-Instruct --num_beams 5 --gen_batch_size 16 --train_batch_size 4
```

**Hoặc chạy tách từng giai đoạn** (tự tái sử dụng cache và adapter đã lưu):
```bash
python main.py generate --task mt --profile scale2k
python main.py train --task mt --profile scale2k --variants Direct LMCor-1 LMCor-3
python main.py evaluate --task mt --profile scale2k
```

**Chạy trên Cloud GPU:**
- **Google Colab (L4 / T4):** Nhóm dùng [`notebooks/colab_train.ipynb`](notebooks/colab_train.ipynb), gắn Google Drive để lưu liên tục cache ứng viên và Best Checkpoint vào `MyDrive/lmcor_vi/outputs/`.
- **Kaggle (chia tải 3 tài khoản song song):** Nhóm tách 3 nhánh `Direct`, `LMCor-1`, `LMCor-3` bằng 3 notebook trong [`notebooks/`](notebooks/) rồi gom dự đoán về chạy `main.py evaluate`.

---

## 6. Bảng kết quả thực nghiệm

### 6.0. Tái lập Bài báo gốc — E2E NLG (cleaned) (`e2e_scale2k`, 256 mẫu test)

#### Mốc 2.000 mẫu (`beam = 5`, `Qwen2.5-3B → 0.5B`, NVIDIA A100, multi-reference ROUGE)
| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy (`Qwen2.5-3B` ICL) | 70,13 | 42,88 | 52,65 | 0,4 | 0 |
| Consensus (MBR) | 70,10 | 42,53 | 52,61 | 0,4 | 0 |
| **Oracle Reranker** *(trần reranking)* | 71,55 | 44,40 | 54,87 | 0,4 | 0 |
| Direct (`Qwen2.5-0.5B` LoRA) | 73,93 | 47,57 | 55,29 | 0,4 | 0 |
| **LMCor-1 (0.5B + 1 ứng viên)** | **74,41** | 48,33 | **56,50** | 0,8 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | 74,34 | **48,34** | 56,16 | **0,0** | 0 |

- **Paired Bootstrap 95% CI (ROUGE-L):** `LMCor-3` vượt **Greedy** (`+3,51 [+2,28, +4,68]`), vượt **Consensus** (`+3,55 [+2,30, +4,80]`), vượt **Oracle Reranker** (`+1,29 [+0,13, +2,43]`) và vượt **Direct** (`+0,87 [+0,06, +1,68]`) — **tất cả đều có ý nghĩa thống kê 95%**, tái hiện chính xác kết luận cốt lõi của Bảng 2 bài báo gốc.

### 6.1. Tác vụ 1 — Tóm tắt tin tức Tiếng Việt (`XL-Sum`, 256 mẫu test)

#### Mốc 2.000 mẫu (`scale2k`, `beam = 5`, `Qwen2.5-1.5B → 0.5B`, NVIDIA L4)
| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 22,31 | 8,45 | 15,51 | 0,0 | 0 |
| Greedy (`Qwen2.5-1.5B` ICL) | 26,49 | 11,27 | 19,29 | 15,2 | 0 |
| Consensus (MBR ROUGE-L) | 26,18 | 11,00 | 19,19 | 13,3 | 0 |
| Direct (`Qwen2.5-0.5B` LoRA) | 26,49 | 11,68 | 19,97 | 9,0 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 27,16 | **12,25** | 20,81 | **8,2** | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **27,41** | 12,23 | **20,83** | 9,4 | 0 |

- **Paired Bootstrap 95% CI (ROUGE-L):**
  - `LMCor-3 − Greedy`: **Δ = `+1,55`**, KTC 95% **`[+0,39, +2,70]`** *(ý nghĩa thống kê 95%)*
  - `LMCor-3 − Consensus`: **Δ = `+1,64`**, KTC 95% **`[+0,50, +2,81]`** *(ý nghĩa thống kê 95%)*
  - `LMCor-3 − Direct`: Δ = `+0,87`, KTC 95% `[-0,07, +1,75]`
- **So sánh quy mô dữ liệu (tái hiện Hình 3 bài báo gốc):** Ở mốc 512 mẫu (`fuller`, `beam=1`), `LMCor-3` đạt `19,03` R-L (vượt `Direct` `18,10` nhưng còn dưới `Greedy` `19,49`); khi tăng lên **2.000 mẫu + `beam=5`**, `LMCor-3` vọt lên **`20,83`** và vượt hẳn `Greedy` có ý nghĩa thống kê, đồng thời giảm lỗi sinh số mới từ **15,2% xuống 9,4%**.

### 6.2. Tác vụ 2 — Dịch máy Anh–Việt Y khoa (`MedEV`, 256 mẫu test)

#### Mốc 2.000 mẫu (`mt_scale2k`, `beam = 5`, `Qwen2.5-3B → 0.5B`, NVIDIA L4)
| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Direct (`Qwen2.5-0.5B` LoRA) | 23,90 | 39,37 | 45,23 | 20,7 | 0 |
| Consensus (MBR) | 24,06 | 40,12 | 47,91 | 15,2 | 0 |
| Greedy (`Qwen2.5-3B` ICL) | 24,76 | 40,59 | 48,09 | 16,0 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 28,80 | 45,07 | 52,32 | 20,7 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **30,21** | **46,51** | **54,23** | 21,9 | 0 |

- **Paired Bootstrap 95% CI (sentence BLEU) — cả 4 phép so sánh đều dương hoàn toàn:**
  - `LMCor-3 − Greedy (3B)`: **Δ = `+4,70`** *(+5,45 corpus BLEU)*, KTC 95% **`[+3,11, +6,41]`**
  - `LMCor-3 − Direct (0.5B)`: **Δ = `+5,87`** *(+6,31 corpus BLEU)*, KTC 95% **`[+4,29, +7,49]`**
  - `LMCor-3 − Consensus`: **Δ = `+5,30`** *(+6,15 corpus BLEU)*, KTC 95% **`[+3,60, +7,02]`**
  - `LMCor-3 − LMCor-1`: **Δ = `+1,39`** *(+1,41 corpus BLEU)*, KTC 95% **`[+0,49, +2,34]`**

### 6.3. Tổng hợp đủ 6 thực nghiệm (4/4 Tái lập Bài báo gốc + 2 Tác vụ Tiếng Việt)

| Tác vụ | Cặp mô hình (Tỷ lệ) | Chỉ số chính | LLM Greedy | Consensus | Direct (0.5B) | Oracle | **LMCor-3** | KTC 95% vs Greedy |
|---|---|---|---:|---:|---:|---:|---:|---|
| **Gốc 1: GEC (JFLEG)** | 3B → 0.5B (**6×**) | $F_{0.5}$ | 49,47 | 49,84 | 61,16 | 54,97 | **59,34** | **`+9,39 [+4,80, +13,89]`** |
| **Gốc 2: E2E NLG** | 3B → 0.5B (**6×**) | ROUGE-L | 52,65 | 52,61 | 55,29 | 54,87 | **56,16** | **`+3,51 [+2,28, +4,68]`** |
| **Gốc 3: XSum (EN)** | 3B → 0.5B (**6×**) | ROUGE-L | 18,37 | 18,57 | 23,96 | 21,60 | **25,08** | **`+6,72 [+5,49, +7,94]`** |
| **Gốc 4: WMT22 En–De** | 3B → 0.5B (**6×**) | BLEU | 20,36 | 20,01 | 13,36 | 23,73 | **21,44** | `+0,87 [-0,34, +2,14]` |
| **VN 1: XL-Sum (VI)** | 1.5B → 0.5B (**3×**) | ROUGE-L | 19,29 | 19,19 | 19,97 | — | **20,83** | **`+1,55 [+0,39, +2,70]`** |
| **VN 2: MedEV (VI)** | 3B → 0.5B (**6×**) | BLEU | 24,76 | 24,06 | 23,90 | — | **30,21** | **`+4,70 [+3,11, +6,41]`** |

> Xem bảng chi tiết từng phương pháp, đường cong `dev loss` từng epoch, biểu đồ SVG và phân tích ví dụ định tính cho cả 6 tác vụ tại [`RESULTS.md`](RESULTS.md).

---

## Tài liệu tham khảo
- Vernikos et al. (2024), *Small Language Models Improve Giants by Rewriting Their Outputs*. [EACL 2024](https://aclanthology.org/2024.eacl-long.165/)
- Hasan et al. (2021), *XL-Sum: Large-Scale Multilingual Abstractive Summarization for 44 Languages*. [Findings of ACL-IJCNLP 2021](https://aclanthology.org/2021.findings-acl.413/)
- MedEV Vietnamese Medical Parallel Corpus: [`nhuvo/MedEV`](https://huggingface.co/datasets/nhuvo/MedEV)
- Qwen2.5 Checkpoints: [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
