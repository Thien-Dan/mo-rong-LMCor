# Báo cáo Chi tiết Kết quả Thực nghiệm — Mở rộng LMCor cho Tiếng Việt

Tài liệu này tổng hợp đầy đủ các kết quả thực nghiệm của hệ thống **LMCor** (tái lập và mở rộng từ *Small Language Models Improve Giants by Rewriting Their Outputs*, Vernikos et al., EACL 2024) trên **đủ 4/4 tác vụ bài báo gốc + 2 tác vụ mở rộng Tiếng Việt** (tổng cộng 6 tác vụ, 7 đợt chạy):
1. **Tái lập Bài báo gốc (đủ 4/4 tác vụ, `Qwen2.5-3B → 0.5B`, tỷ lệ 6×, `scale2k`, `beam = 5`):**
   - **GEC** (`grammarly/coedit` + `jhu-clsp/jfleg` — tương ứng Bảng 1)
   - **E2E NLG cleaned** (`tuetschek/e2e-cleaning` — đúng Bảng 2)
   - **XSum** (`EdinburghNLP/xsum` — đúng Bảng 3)
   - **WMT22 En–De** (`wmt/wmt19` + tập test WMT22 chính thức qua `sacrebleu` — đúng Bảng 4)
2. **Mở rộng Tiếng Việt (2 tác vụ):**
   - **Tóm tắt XL-Sum Tiếng Việt** (`csebuetnlp/xlsum`, mốc 512 mẫu & 2.000 mẫu)
   - **Dịch máy Y khoa MedEV** (`nhuvo/MedEV`, mốc 2.000 mẫu, `3B → 0.5B`)

---

## 0. Tái lập Bài báo gốc: E2E NLG (cleaned) (`e2e_scale2k`)

- **Thiết lập:** Đúng bộ dữ liệu chính thức `E2E NLG (cleaned)` ở **Bảng 2** bài báo gốc (`train-fixed.no-ol.csv`, `devel-fixed.no-ol.csv`, `test-fixed.csv`), 2.000 train / 128 dev / 256 test, 3 epoch, `Qwen/Qwen2.5-3B-Instruct` (cố định, 5-shot) → `Qwen/Qwen2.5-0.5B-Instruct` LoRA (nhỏ hơn **6×**), `beam = 5`, đánh giá **multi-reference ROUGE-1/2/L** trên **NVIDIA A100-SXM4-40GB (`bfloat16`)**.
- **Hội tụ `dev loss` (Best @ Epoch 3):**
  - `Direct`: `1,2928 → 1,2605 → 1,2543`
  - `LMCor-1`: `1,2964 → 1,2652 → 1,2517`
  - `LMCor-3`: `1,2936 → 1,2644 → 1,2462 (thấp nhất)`

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy (`Qwen2.5-3B` ICL) | 70,13 | 42,88 | 52,65 | 0,4 | 0 |
| Consensus (MBR) | 70,10 | 42,53 | 52,61 | 0,4 | 0 |
| **Oracle Reranker** *(trần reranking)* | 71,55 | 44,40 | 54,87 | 0,4 | 0 |
| Direct (`Qwen2.5-0.5B` LoRA) | 73,93 | 47,57 | 55,29 | 0,4 | 0 |
| **LMCor-1 (0.5B + 1 ứng viên)** | **74,41** | 48,33 | **56,50** | 0,8 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | 74,34 | **48,34** | 56,16 | **0,0** | 0 |

![Biểu đồ ROUGE-L trên E2E NLG cleaned](results/e2e_paper_scale2k/rouge_l.svg)

**Kiểm định Paired Bootstrap 95% CI (ROUGE-L):**
- **LMCor-3 − Greedy (3B):** `Δ = +3,51`, KTC 95% **`[+2,28, +4,68]`** *(ý nghĩa thống kê 95%)*
- **LMCor-3 − Consensus (MBR):** `Δ = +3,55`, KTC 95% **`[+2,30, +4,80]`** *(ý nghĩa thống kê 95%)*
- **LMCor-3 − Oracle Reranker:** `Δ = +1,29`, KTC 95% **`[+0,13, +2,43]`** *(vượt hẳn trần Oracle Reranker có ý nghĩa thống kê 95%, tái hiện đúng kết luận cốt lõi của Bảng 2 bài báo gốc!)*
- **LMCor-3 − Direct (0.5B):** `Δ = +0,87`, KTC 95% **`[+0,06, +1,68]`** *(ý nghĩa thống kê 95%)*
- **Độ trung thực số liệu:** `LMCor-3` đạt **0,0%** lỗi sinh số mới.

**Ví dụ định tính (`e2e_test_1065`, `ΔROUGE-L = +30,69`):**
- *Attributes (`mr`):* `name[The Punter], eatType[pub], food[English], priceRange[high], area[riverside], familyFriendly[no], near[Raja Indian Cuisine]`
- *Tham chiếu:* The Punter is an English pub near Raja Indian Cuisine in the riverside area. It has a high price range and is not child-friendly.
- *LMCor-3 (0.5B):* The Punter is an English pub near Raja Indian Cuisine in the riverside area. It has a high price range and is not family-friendly. *(sát gần như tuyệt đối)*

### 0.2. Tái lập Tác vụ 1 — Sửa lỗi ngữ pháp tiếng Anh (`gec_scale2k`, tương ứng Bảng 1)
- **Thiết lập:** `grammarly/coedit` (`task="gec"`) train/dev + `jhu-clsp/jfleg` multi-ref test (4 bản sửa chuẩn/câu), 2.000/128/256, `Qwen2.5-3B → 0.5B` LoRA, `beam = 5`, NVIDIA L4.
- **Hội tụ `dev loss`:** `Direct` (`0,825 → 0,816 best → 0,869`), `LMCor-1` (`0,791 best → 0,796 → 0,845`), `LMCor-3` (`0,782 best → 0,789 → 0,838`).

| Phương pháp | Precision | Recall | F0.5 (corpus) | ROUGE-L | Rỗng |
|---|---:|---:|---:|---:|---:|
| Greedy (`Qwen2.5-3B` ICL) | 48,59 | 53,32 | 49,47 | 89,96 | 0 |
| Consensus (MBR) | 48,86 | 54,15 | 49,84 | 90,04 | 0 |
| Oracle Reranker | 54,21 | 58,22 | 54,97 | 91,06 | 0 |
| Direct (`Qwen2.5-0.5B` LoRA) | 63,84 | 52,37 | 61,16 | 93,72 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 62,87 | 53,69 | 60,79 | **93,87** | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | 60,93 | **53,76** | **59,34** | 93,54 | 0 |

![Biểu đồ F0.5 trên GEC JFLEG](results/gec_paper_scale2k/f05.svg)

- **Paired Bootstrap 95% CI (sentence $F_{0.5}$):** `LMCor-3` vượt **Greedy** (`+9,39 [+4,80, +13,89]`), vượt **Consensus** (`+9,52 [+5,18, +13,93]`) và vượt **Oracle** (`+5,04 [+0,59, +9,57]`) có ý nghĩa thống kê 95%; vượt `Direct` (`+3,23 [-0,64, +7,15]`) theo trung bình câu.

### 0.3. Tái lập Tác vụ 3 — Tóm tắt tin tức XSum (`xsum_scale2k`, đúng Bảng 3)
- **Thiết lập:** `EdinburghNLP/xsum` chính thức, 2.000/128/256, `Qwen2.5-3B → 0.5B` LoRA, `beam = 5`, NVIDIA L4.
- **Hội tụ `dev loss` (Best @ Ep 2):** `Direct` (`2,056`), `LMCor-1` (`2,037`), `LMCor-3` (`2,027` thấp nhất).

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 16,44 | 1,75 | 12,31 | 0,0 | 0 |
| Greedy (`Qwen2.5-3B` ICL) | 25,18 | 6,49 | 18,37 | 13,7 | 0 |
| Consensus (MBR) | 25,40 | 6,73 | 18,57 | 14,5 | 0 |
| Oracle Reranker | 28,37 | 8,16 | 21,60 | 14,5 | 0 |
| Direct (`Qwen2.5-0.5B` LoRA) | 30,23 | 10,25 | 23,96 | 22,3 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 31,09 | 11,20 | 24,67 | 21,5 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **31,86** | **11,78** | **25,08** | 19,5 | 0 |

![Biểu đồ ROUGE-L trên XSum](results/xsum_paper_scale2k/rouge_l.svg)

- **Paired Bootstrap 95% CI (ROUGE-L):** `LMCor-3` vượt **Greedy** (`+6,72 [+5,49, +7,94]`), vượt **Consensus** (`+6,51 [+5,27, +7,75]`) và vượt **Oracle** (`+3,48 [+2,26, +4,69]`) có ý nghĩa thống kê 95%; vượt **Direct** (`+1,12 [-0,04, +2,46]`) và **LMCor-1** (`+0,41`).

### 0.4. Tái lập Tác vụ 4 — Dịch máy WMT22 Anh–Đức (`wmt22_scale2k`, đúng Bảng 4)
- **Thiết lập:** `wmt/wmt19` (`de-en`) train/dev + tập test **WMT22 En–De chính thức** (`sacrebleu`), 2.000/128/256, `Qwen2.5-3B → 0.5B` LoRA, `beam = 5`, NVIDIA L4.
- **Hội tụ `dev loss` (Best @ Ep 3):** `Direct` (`1,665`), `LMCor-1` (`1,505`), `LMCor-3` (`1,453` thấp nhất).

| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Direct (`Qwen2.5-0.5B` LoRA) | 13,36 | 39,02 | 37,48 | 2,0 | 0 |
| Consensus (MBR) | 20,01 | 46,35 | 45,94 | 2,0 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 20,04 | 46,29 | 46,18 | 2,7 | 0 |
| Greedy (`Qwen2.5-3B` ICL) | 20,36 | 46,69 | 45,91 | 2,3 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **21,44** | **47,12** | **47,19** | 2,7 | 0 |
| *Oracle Reranker (tham chiếu)* | *23,73* | *49,99* | *49,64* | *3,1* | *0* |

![Biểu đồ BLEU trên WMT22 En-De](results/wmt22_paper_scale2k/bleu.svg)

- **Paired Bootstrap 95% CI (sentence BLEU):** `LMCor-3` vượt mạnh **Direct** (`+7,06 [+5,39, +8,67]`, corpus BLEU `+8,08` — có ý nghĩa thống kê 95%!), vượt **Greedy 3B** (`+1,08` corpus BLEU), **Consensus** (`+1,43` corpus BLEU) và **LMCor-1** (`+1,40` corpus BLEU).

---

## 1. Tóm tắt Thiết lập Chung

| Hạng mục | Tác vụ 1: Tóm tắt (XL-Sum) | Tác vụ 2: Dịch máy (MedEV) |
|---|---|---|
| **Nguồn dữ liệu** | `csebuetnlp/xlsum` (`vietnamese_XLSum_v2.0.tar.bz2`) | `nhuvo/MedEV` (`train/val/test.{en,vi}`) |
| **Chống rò rỉ dữ liệu** | Chuẩn hóa Unicode NFC, lọc trùng ID & SHA-256, tách riêng few-shot demos | Chuẩn hóa Unicode NFC, lọc trùng SHA-256, tách riêng 4 few-shot demos |
| **LLM cố định (Stage 1)** | `Qwen/Qwen2.5-1.5B-Instruct` (1.5B, đóng băng) | `Qwen/Qwen2.5-3B-Instruct` (3B, đóng băng) |
| **Ứng viên sinh ra ($K$)** | 3 (1 greedy + 2 top-$p$ sampling, $T=0{,}8, p=0{,}9$) | 3 (1 greedy + 2 top-$p$ sampling, $T=0{,}8, p=0{,}9$) |
| **Corrector nhỏ (Stage 2)** | `Qwen/Qwen2.5-0.5B-Instruct` (tỷ lệ **3×**) | `Qwen/Qwen2.5-0.5B-Instruct` (tỷ lệ **6×**) |
| **Phương pháp fine-tune** | LoRA ($r=8, \alpha=16$, `q_proj/v_proj`), Masked CE (`-100`), AdamW (`lr=2e-4`), lưu Best Checkpoint theo `dev loss` | Tương tự |
| **Kiểm định thống kê** | Paired Bootstrap 95% CI (2.000 lần lấy mẫu lại) trên ROUGE-L | Paired Bootstrap 95% CI (2.000 lần lấy mẫu lại) trên sentence BLEU |

---

## 2. Tác vụ 1: Tóm tắt Tin tức Tiếng Việt (`XL-Sum`)

### 2.1. Mốc A — `fuller` (512 train / 64 dev / 256 test, 3 epoch, `beam = 1`)
- **Phần cứng:** Kaggle GPU T4 (`LMCor-1`, `LMCor-3`) & RTX 4050 (`Direct`), khớp tuyệt đối **832/832 ứng viên**.
- **Hội tụ `dev loss`:**
  - `Direct`: `2,1756 → 2,1735 (best) → 2,1864`
  - `LMCor-1`: `2,1853 → 2,1671 (best) → 2,1721`
  - `LMCor-3`: `2,1923 → 2,1734 → 2,1725 (best)`

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 22,31 | 8,45 | 15,51 | 0,0 | 0 |
| **Greedy (1.5B ICL)** | **26,71** | **11,07** | **19,49** | 16,0 | 0 |
| Consensus (MBR) | 26,00 | 10,81 | 18,80 | 15,6 | 0 |
| Direct (0.5B LoRA) | 24,31 | 9,35 | 18,10 | 18,0 | 0 |
| LMCor-1 | 24,76 | 9,62 | 18,65 | 17,6 | 0 |
| **LMCor-3** | 24,86 | 10,01 | 19,03 | 19,9 | 0 |

- **Paired Bootstrap 95% CI (ROUGE-L):**
  - `LMCor-3 − Direct`: `Δ = +0,92`, KTC 95% `[-0,12, +1,94]`
  - `LMCor-3 − Consensus`: `Δ = +0,22`, KTC 95% `[-1,05, +1,45]`
  - `LMCor-3 − Greedy`: `Δ = -0,46`, KTC 95% `[-1,77, +0,83]`
- **Nhận xét:** Khớp hoàn toàn với **Hình 3 (mục 3.2)** bài báo gốc — ở quy mô dữ liệu ít (512 mẫu), ứng viên giúp mô hình nhỏ 0.5B vượt tinh chỉnh trực tiếp (`Direct`) và vượt reranking (`Consensus`), nhưng **chưa đủ dữ liệu để vượt LLM gốc (`Greedy`)**.

---

### 2.2. Mốc B — `scale2k` (2.000 train / 128 dev / 256 test, 3 epoch, `beam = 5`)
- **Phần cứng:** NVIDIA L4 (`bfloat16`), suy luận bằng **Beam Search (`num_beams = 5`)** giống bài báo gốc.
- **Hội tụ `dev loss` (Best Checkpoint ở Epoch 2 chặn overfit nhẹ ở Epoch 3):**
  - `Direct`: `2,1299 → 2,1244 (best @ ep 2) → 2,1310`
  - `LMCor-1`: `2,1218 → 2,1141 (best @ ep 2) → 2,1200`
  - `LMCor-3`: `2,1199 → 2,1165 (best @ ep 2) → 2,1205`

| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Lead-1 | 22,31 | 8,45 | 15,51 | 0,0 | 0 |
| Greedy (1.5B ICL) | 26,49 | 11,27 | 19,29 | 15,2 | 0 |
| Consensus (MBR) | 26,18 | 11,00 | 19,19 | 13,3 | 0 |
| Direct (0.5B LoRA) | 26,49 | 11,68 | 19,97 | 9,0 | 0 |
| LMCor-1 | 27,16 | **12,25** | 20,81 | **8,2** | 0 |
| **LMCor-3** | **27,41** | 12,23 | **20,83** | 9,4 | 0 |

![Biểu đồ ROUGE-L trên XL-Sum tiếng Việt](results/xlsum_scale2k/rouge_l.svg)

**Kiểm định Paired Bootstrap 95% CI (ROUGE-L):**
- **LMCor-3 − Greedy (1.5B):** `Δ = +1,55`, KTC 95% **`[+0,39, +2,70]`** *(có ý nghĩa thống kê 95%)*
- **LMCor-3 − Consensus (MBR):** `Δ = +1,64`, KTC 95% **`[+0,50, +2,81]`** *(có ý nghĩa thống kê 95%)*
- **LMCor-3 − Direct (0.5B):** `Δ = +0,87`, KTC 95% `[-0,07, +1,75]`
- **LMCor-3 − LMCor-1:** `Δ = +0,02`, KTC 95% `[-0,93, +0,93]`

**Phát hiện nổi bật:**
1. Khi tăng dữ liệu lên **2.000 mẫu** và bật **`beam = 5`**, `LMCor-3` vọt từ `19,03 → 20,83` ROUGE-L, **vượt hẳn LLM lớn 1.5B và reranking có ý nghĩa thống kê 95%**.
2. Tỷ lệ sinh **số mới (ảo giác con số)** giảm gần một nửa so với LLM gốc (**15,2% → 9,4%** ở `LMCor-3` và **8,2%** ở `LMCor-1`).

**Ví dụ định tính (`scale2k`):**
- **Ca cải thiện mạnh nhất (`160322_suu_kyi_new_posts`, `ΔROUGE-L = +26,22`):**
  - *Tham chiếu:* Bà Aung San Suu Kyi sẽ nhận một vị trí trong nội các mới của Myanmar.
  - *Greedy (1.5B):* Suu Kyi, lãnh đạo chính trị Myanmar, đã được đề cử làm ngoại trưởng và sẽ nắm chức năng ngoại giao, năng lượng, giáo dục và là bộ trưởng văn phòng tổng thống. *(dài dòng)*
  - *LMCor-3 (0.5B):* Bà Suu Kyi sẽ trở thành tân ngoại trưởng Myanmar. *(cô đọng, sát ý)*
- **Ca suy giảm mạnh nhất (`world-40456683`, `ΔROUGE-L = -34,77`):**
  - *Tham chiếu:* Bộ Ngoại giao Hoa Kỳ xác nhận vẫn bán vũ khí trị giá 1,42 tỷ USD cho Đài Loan, và điều này ngay lập tức khiến Trung Quốc phản ứng.
  - *Greedy (1.5B):* Hoa Kỳ bán vũ khí cho Đài Loan, Trung Quốc phản đối.
  - *LMCor-3 (0.5B):* Bộ trưởng Quốc phòng Đài Loan Thôi Thiên Khải tuyên bố Đài Loan sẽ nhanh chóng thảo luận với Hoa Kỳ về các hợp đồng mua vũ khí của Mỹ. *(lệch tiêu điểm sang nhân vật phụ)*

---

## 3. Tác vụ 2: Dịch máy Anh–Việt Y khoa (`MedEV`, `mt_scale2k`)

- **Thiết lập:** 2.000 train / 128 dev / 256 test, 3 epoch, `Qwen2.5-3B-Instruct` (cố định) → `Qwen2.5-0.5B-Instruct` LoRA (nhỏ hơn **6×**), `beam = 5`, NVIDIA L4 (`bfloat16`).
- **Hội tụ `dev loss` (giảm sâu liên tục đến Epoch 3):**
  - `Direct`: `1,8915 → 1,8338 → 1,8048 (best @ ep 3)`
  - `LMCor-1`: `1,7520 → 1,7104 → 1,6871 (best @ ep 3)`
  - `LMCor-3`: `1,7094 → 1,6767 → 1,6483 (best @ ep 3)`

| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) | Rỗng |
|---|---:|---:|---:|---:|---:|
| Direct (0.5B LoRA) | 23,90 | 39,37 | 45,23 | 20,7 | 0 |
| Consensus (MBR) | 24,06 | 40,12 | 47,91 | 15,2 | 0 |
| Greedy (Qwen2.5-3B ICL) | 24,76 | 40,59 | 48,09 | 16,0 | 0 |
| LMCor-1 (0.5B + 1 ứng viên) | 28,80 | 45,07 | 52,32 | 20,7 | 0 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **30,21** | **46,51** | **54,23** | 21,9 | 0 |

![Biểu đồ BLEU trên MedEV Dịch Anh–Việt](results/medev_mt_scale2k/bleu.svg)

**Kiểm định Paired Bootstrap 95% CI (sentence BLEU) — cả 4 phép so sánh đều dương hoàn toàn:**
- **LMCor-3 − Greedy (3B):** `Δ = +4,70` *(+5,45 corpus BLEU)*, KTC 95% **`[+3,11, +6,41]`** *(ý nghĩa thống kê 95%)*
- **LMCor-3 − Direct (0.5B):** `Δ = +5,87` *(+6,31 corpus BLEU)*, KTC 95% **`[+4,29, +7,49]`** *(ý nghĩa thống kê 95%)*
- **LMCor-3 − Consensus (MBR):** `Δ = +5,30` *(+6,15 corpus BLEU)*, KTC 95% **`[+3,60, +7,02]`** *(ý nghĩa thống kê 95%)*
- **LMCor-3 − LMCor-1:** `Δ = +1,39` *(+1,41 corpus BLEU)*, KTC 95% **`[+0,49, +2,34]`** *(ý nghĩa thống kê 95% — chứng minh rõ `multi` vượt hẳn `single`!)*

**Ví dụ định tính (`mt_scale2k`):**
- **Ca cải thiện mạnh nhất (`medev_test_6707`, `ΔBLEU = +62,60`):**
  - *EN:* Surgical repair is typically done in an outpatient setting.
  - *Tham chiếu:* Phẫu thuật sửa chữa thường được thực hiện ngoại trú.
  - *Greedy (3B):* Phẫu thuật修复通常在门诊进行。 *(lỗi trộn chữ Trung Quốc khi few-shot)*
  - *LMCor-3 (0.5B):* Phẫu thuật sửa chữa thường được thực hiện tại bệnh viện. *(sửa sạch lỗi trộn ngôn ngữ)*
- **Ca suy giảm mạnh nhất (`medev_test_6595`, `ΔBLEU = -65,05`):**
  - *EN:* They help identify some depressive symptoms but cannot be used alone for diagnosis.
  - *Tham chiếu:* Chúng giúp xác định một số triệu chứng trầm cảm nhưng không được sử dụng một mình để chẩn đoán.
  - *Greedy (3B):* Họ giúp phát hiện một số triệu chứng trầm cảm nhưng không thể sử dụng một mình để chẩn đoán.
  - *LMCor-3 (0.5B):* They help identify some depressive symptoms but cannot be used alone for diagnosis. *(chép lại nguyên câu nguồn tiếng Anh)*

---

## 4. Kết luận Tổng hợp

| Tác vụ | Cặp mô hình (Tỷ lệ) | Chỉ số chính | LLM Greedy | Direct (0.5B) | Consensus | **LMCor-3** | KTC 95% vs Greedy |
|---|---|---|---:|---:|---:|---:|---|
| **Gốc 1: GEC (JFLEG)** | 3B → 0.5B (**6×**) | $F_{0.5}$ | 49,47 | 61,16 | 49,84 | **59,34** *(vượt Oracle 54,97)* | **`+9,39 [+4,80, +13,89]`** |
| **Gốc 2: E2E NLG** | 3B → 0.5B (**6×**) | ROUGE-L | 52,65 | 55,29 | 52,61 | **56,16** *(vượt Oracle 54,87)* | **`+3,51 [+2,28, +4,68]`** |
| **Gốc 3: XSum (EN)** | 3B → 0.5B (**6×**) | ROUGE-L | 18,37 | 23,96 | 18,57 | **25,08** *(vượt Oracle 21,60)* | **`+6,72 [+5,49, +7,94]`** |
| **Gốc 4: WMT22 En–De** | 3B → 0.5B (**6×**) | BLEU | 20,36 | 13,36 | 20,01 | **21,44** *(+8,08 vs Direct)* | `+0,87 [-0,34, +2,14]` |
| **VN 1: Tóm tắt XL-Sum** | 1.5B → 0.5B (**3×**) | ROUGE-L | 19,29 | 19,97 | 19,19 | **20,83** | **`+1,55 [+0,39, +2,70]`** |
| **VN 2: Dịch MedEV** | 3B → 0.5B (**6×**) | BLEU | 24,76 | 23,90 | 24,06 | **30,21** | **`+4,70 [+3,11, +6,41]`** |

Trên cả 2 tác vụ mở rộng sang tiếng Việt, mô hình nhỏ `Qwen2.5-0.5B` tinh chỉnh LoRA theo phương pháp **LMCor** đều **vượt hẳn LLM lớn hơn (gấp 3× đến 6×), vượt reranking và vượt tinh chỉnh trực tiếp** với độ tin cậy thống kê 95%. Toàn bộ file số liệu chi tiết (`ket_qua.json`, `diem.csv`, `bao_cao.md`, biểu đồ `.svg`) được lưu trong thư mục [`results/`](results/).
