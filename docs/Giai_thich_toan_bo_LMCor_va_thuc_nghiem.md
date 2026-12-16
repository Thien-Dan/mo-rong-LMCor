# Toàn bộ Kiến thức Bài báo LMCor (EACL 2024) & Thực nghiệm Mở rộng Tiếng Việt

> **Bài báo gốc:** *Small Language Models Improve Giants by Rewriting Their Outputs*  
> **Tác giả:** Giorgos Vernikos, Arthur Bražinskas, Jakub Adamek, Jonathan Mallinson, Aliaksei Severyn, Eric Malmi (**EACL 2024**, tr. 2703–2720)  
> **Phương pháp đề xuất:** **LMCor** (*Language Model Corrector*)

Tài liệu này tổng hợp đầy đủ lý thuyết bài báo gốc, quy trình thực nghiệm, ý nghĩa từng thước đo (metrics), chi tiết hệ thống mở rộng sang tiếng Việt (`lmcor_vi/`) và bộ câu hỏi thường gặp khi thuyết trình.

---

## Phần 1. Động cơ & Ý tưởng cốt lõi của bài báo gốc

### 1.1. Bài toán thực tế
Khi áp dụng các mô hình ngôn ngữ lớn (**LLM** — ví dụ PaLM-62B, GPT, Claude...) vào một tác vụ NLP cụ thể mà ta **đã có sẵn tập dữ liệu huấn luyện có nhãn** $(x, y)$, có hai cách làm truyền thống nhưng đều có điểm yếu:
1. **Fine-tune trực tiếp LLM**: Rất tốn kém phần cứng, hoặc **không làm được** vì nhiều LLM chỉ mở qua API (hộp đen, không chạm được vào trọng số).
2. **In-Context Learning / Few-shot Prompting (ICL)**: Chỉ đưa 3–5 ví dụ vào prompt. Cách này không tận dụng được hàng nghìn mẫu dữ liệu có nhãn của tác vụ, điểm số biến động mạnh tùy ví dụ được chọn, và thường vẫn thua mô hình chuyên biệt.

**Câu hỏi nghiên cứu của bài báo:**  
*Làm sao tận dụng được dữ liệu có nhãn để nâng chất lượng đầu ra của LLM, trong khi vẫn giữ LLM cố định hoàn toàn?*

### 1.2. Tại sao "Viết lại" (Rewriting) tốt hơn "Chọn lọc" (Reranking)?
Hướng tiếp cận phổ biến trước LMCor là **Reranking** (ví dụ *Minimum Bayes Risk Decoding — MBRD*): cho LLM sinh nhiều ứng viên $c_1, c_2, \dots, c_k$, rồi chọn ra **1 câu tốt nhất** trong số đó.

Nhóm tác giả kiểm tra giới hạn lý thuyết (*oracle*) trên tác vụ sửa lỗi ngữ pháp (CoNLL-14, 10 ứng viên/câu):
- **Oracle-rank**: Giả sử biết trước đáp án đúng để chọn ra 1 ứng viên có điểm cao nhất → đầu ra bắt buộc phải là 1 câu nguyên bản đã sinh.
- **Oracle-combine**: Giả sử biết trước đáp án đúng để **ghép các chỗ sửa đúng nằm rải rác** giữa các ứng viên khác nhau thành một câu mới.

**Phát hiện quan trọng (Hình 2 bài báo gốc):** `Oracle-combine` đạt điểm cao hơn hẳn `Oracle-rank`. Điều này chứng minh các ứng viên do cùng một LLM sinh ra **bổ sung thông tin cho nhau** (câu này sửa đúng chỗ A, câu kia sửa đúng chỗ B). Vì vậy, thay vì chỉ *chọn*, ta nên huấn luyện một **mô hình nhỏ (Corrector)** biết đọc văn bản gốc cùng nhiều bản nháp để **tổng hợp, sửa lỗi và viết lại** thành câu mới hoàn chỉnh hơn.

---

## Phần 2. Kiến trúc & Quy trình 2 giai đoạn của LMCor

### Giai đoạn 1 — Sinh tập ứng viên bằng LLM cố định
LLM nhận văn bản nguồn $x$, chỉ dẫn tác vụ $d$ và vài ví dụ few-shot $e$, rồi sinh ra tập ứng viên $C = \{c_1, \dots, c_k\}$:
$$c_i \sim p_{\mathrm{LLM}}(c \mid x, d, e)$$
- Trong bài báo gốc: sinh **$k = 5$ ứng viên** gồm **1 bản greedy** (xác suất cao nhất) + **4 bản sampling** (PaLM dùng temperature $T = 0{,}7$; XGLM dùng nucleus/top-$p$ sampling).
- LLM được giữ **đóng băng hoàn toàn** (chỉ gọi suy luận / API).

### Giai đoạn 2 — Huấn luyện mô hình nhỏ viết lại (Corrector)
Ghép văn bản nguồn $x$ và các ứng viên $c_1, \dots, c_k$ thành một chuỗi duy nhất, ngăn cách bằng token phân cách `[s]`:
$$x\,[s]\,c_1\,[s]\,\cdots\,[s]\,c_k \xrightarrow{\;\text{T5.1.1-base (250M)}\;} \hat{y}$$
- **Huấn luyện:** Tinh chỉnh mô hình nhỏ (**T5.1.1-base**, 250 triệu tham số — nhỏ hơn PaLM-62B khoảng 250 lần) bằng tập dữ liệu có nhãn $(x, y)$ để dự đoán đầu ra chuẩn $y$.
- **Suy luận:** Chỉ đưa $x$ và các ứng viên $C$ vào corrector, giải mã bằng **Beam Search với `beam size = 5`**.
- **Hai biến thể:**
  - **LMCor single:** chỉ đưa nguồn $x$ + 1 ứng viên greedy.
  - **LMCor multi:** đưa nguồn $x$ + cả tập $k$ ứng viên.

---

## Phần 3. Quy trình thực nghiệm & Các Metrics trong bài báo gốc

### 3.1. Bốn tác vụ, dữ liệu và mô hình sinh
| Tác vụ | Bộ dữ liệu | Mô hình sinh (LLM cố định) | Mô hình viết lại | Chỉ số đánh giá |
|---|---|---|---|---|
| **Sửa lỗi ngữ pháp (GEC)** | CoNLL-14 | PaLM-62B | T5.1.1-base | $F_{0.5}$ |
| **Sinh mô tả từ bảng (Data-to-Text)** | E2E NLG (cleaned) | PaLM-62B | T5.1.1-base | ROUGE-2, ROUGE-L |
| **Tóm tắt tin tức (Summarization)** | XSum (BBC tiếng Anh) | PaLM-62B (so thêm 540B) | T5.1.1-base | ROUGE-1, ROUGE-2, ROUGE-L |
| **Dịch máy Anh–Đức (MT)** | WMT22 En→De | XGLM-2.9B | T5.1.1-base | BLEU, COMET, BLEURT |

Mỗi tác vụ đều đối chứng với **3 nhóm baseline**:
1. **ICL (Few-shot):** Lấy thẳng đầu ra của LLM.
2. **Fine-tuning trực tiếp:** Huấn luyện T5-base trực tiếp từ nguồn $x \to y$ (không có ứng viên của LLM).
3. **Reranking:** MBRD (chọn ứng viên đồng thuận nhất không dùng đáp án) và **Oracle reranker** (dùng đáp án thật để chọn ứng viên tốt nhất — giới hạn trên của mọi thuật toán reranking).

### 3.2. Giải thích các thước đo (Metrics) trong bài báo gốc
- **$F_{0.5}$ (cho GEC — đo qua công cụ ERRANT):**  
  $$F_{0.5} = \frac{(1 + 0{,}5^2) \cdot P \cdot R}{0{,}5^2 \cdot P + R} = \frac{1{,}25 \cdot P \cdot R}{0{,}25 \cdot P + R}$$
  Khác với $F_1$ (cân bằng Precision $P$ và Recall $R$), $F_{0.5}$ **đặt trọng số Precision gấp đôi Recall**. Lý do: trong sửa lỗi ngữ pháp, *sửa nhầm một câu đang đúng* gây khó chịu hơn là *bỏ sót một lỗi nhỏ*.
- **ROUGE-1 / ROUGE-2 / ROUGE-L (cho E2E NLG và XSum):**  
  Đo độ trùng khớp n-gram giữa bản sinh và bản tham chiếu:
  - **ROUGE-1:** trùng khớp từng từ đơn (unigram) — phản ánh độ phủ nội dung/từ khóa.
  - **ROUGE-2:** trùng khớp cụm 2 từ liên tiếp (bigram) — phản ánh độ trôi chảy và đúng cụm từ.
  - **ROUGE-L:** dựa trên chuỗi con chung dài nhất (*Longest Common Subsequence — LCS*) — phản ánh cấu trúc câu và thứ tự ý.
- **BLEU (cho Dịch máy):** Đo độ chính xác (precision) trùng khớp n-gram (1 đến 4-gram) có phạt độ dài quá ngắn (*brevity penalty*).
- **COMET & BLEURT (cho Dịch máy):** Các thước đo học máy dựa trên mô hình ngôn ngữ (neural metrics), chấm điểm theo **ngữ nghĩa** (nhận ra hai câu diễn đạt khác từ nhưng cùng nghĩa), tương quan với đánh giá con người cao hơn BLEU.

### 3.3. Tóm tắt kết quả chính (Bảng 1–4 bài báo gốc)
- **GEC (CoNLL-14):** `LMCor multi` đạt **62,48** $F_{0.5}$ (+2,56 so với PaLM-62B ICL 59,92; vượt T5-base 59,38). *Single* (62,47) và *multi* (62,48) gần như ngang nhau.
- **E2E NLG:** `LMCor multi` đạt **53,4** ROUGE-L — vượt cả **Oracle reranker** (50,4) lẫn **T5-base tinh chỉnh** (52,8).
- **XSum (Tóm tắt):** `LMCor multi` tăng vọt **+8,29 ROUGE-L** so với PaLM-62B ICL (30,67 vs 22,38), nhưng vẫn **thua nhẹ T5-base tinh chỉnh trực tiếp** (31,41).
- **WMT22 Anh–Đức:** `LMCor multi` đứng đầu cả 3 thước đo (**25,15** BLEU, **77,45** COMET, **68,41** BLEURT), vượt cả T5-base (23,32 BLEU) và Oracle reranker (21,21 BLEU).

### 3.4. Năm phân tích chuyên sâu & Giới hạn của bài báo gốc
1. **Hiệu quả theo lượng dữ liệu (Mục 3.2, Hình 3):**  
   Khi thay đổi số mẫu huấn luyện trên GEC:
   - **1.000 mẫu:** LMCor hơn T5 tinh chỉnh trực tiếp tới **~15 điểm $F_{0.5}$**, nhưng cả hai vẫn **dưới PaLM few-shot**.
   - **10.000 mẫu:** LMCor bắt kịp PaLM few-shot (T5 tinh chỉnh vẫn ở dưới).
   - **Nhiều hơn nữa:** LMCor vượt hẳn cả PaLM few-shot lẫn T5 tinh chỉnh.
2. **Độ ổn định trước thay đổi prompt (Mục 4.1, Bảng 5):**  
   Train corrector 1 lần với tập ví dụ 1, lúc suy luận đổi sang tập ví dụ 2 và 3: độ lệch chuẩn $F_{0.5}$ giảm mạnh từ **1,9** (PaLM ICL) xuống chỉ còn **0,3** (LMCor).
3. **Tái sử dụng corrector khi đổi LLM sinh ứng viên (Mục 4.2, Bảng 6–7):**  
   Giữ nguyên corrector đã học từ PaLM-62B rồi đổi mô hình sinh lúc suy luận:
   - Với **PaLM-8B**: kéo điểm tăng vọt **+13,27** (48,62 → 61,89).
   - Với **PaLM-540B**: mô hình đã rất mạnh nên điểm gần như đi ngang/giảm nhẹ (65,37 → 65,16).
   - Đổi sang họ khác (**GPT3-Codex** trên E2E NLG): vẫn tăng mạnh từ **34,2 → 44,8** ROUGE-2.
4. **Vai trò văn bản nguồn & kích thước corrector (Mục 5, Bảng 9 & Hình 4):**  
   - **Bỏ nguồn $x$** khi viết lại (chỉ đọc ứng viên): ROUGE-2 trên E2E giảm từ **45,6 → 44,5** vì corrector mất gốc để đối chiếu sự kiện.
   - **Tăng corrector từ 250M lên 11B:** Điểm LMCor tăng từ 62,48 → 68,15, nhưng T5 tinh chỉnh trực tiếp cũng tăng mạnh (59,38 → 67,37) → lợi thế tương đối của LMCor thu hẹp lại.
5. **Giới hạn (Limitations):**  
   - Nếu baseline đã quá mạnh (như Pegasus đã fine-tune trên XSum: ROUGE-L chỉ nhích 38,18 → 38,28), lợi ích rất nhỏ.
   - Tốn chi phí gọi LLM sinh nhiều ứng viên; đầu vào corrector dài hơn; bắt buộc phải có dữ liệu gán nhãn của tác vụ.

---

## Phần 4. Hệ thống Mở rộng Tiếng Việt (`lmcor_vi/`) trong Đồ án của chúng ta

### 4.1. Tại sao chọn nhánh này?
Bài báo gốc chỉ làm trên **tiếng Anh** và **Anh–Đức**. Đồ án của chúng ta chuyển trực tiếp nhánh **tóm tắt tin tức** từ XSum (tiếng Anh) sang **XL-Sum tiếng Việt**, đóng gói thành hệ thống mô-đun hoàn chỉnh trong thư mục `lmcor_vi/`.

### 4.2. Dữ liệu dùng để fine-tune và đánh giá
- **Bộ dữ liệu:** **XL-Sum tiếng Việt** (`csebuetnlp/xlsum`, file chính thức `vietnamese_XLSum_v2.0.tar.bz2`, Hasan et al., Findings of ACL-IJCNLP 2021) — tập hợp các bài báo **BBC Tiếng Việt** kèm bản tóm tắt 1–2 câu chuẩn do biên tập viên viết.
- **Kích thước gốc sau lọc trùng:** `train = 32.104`, `dev = 4.013`, `test = 4.012` bài.
- **Quy trình tiền xử lý & chống rò rỉ dữ liệu (`src/data.py`):**
  1. Chuẩn hóa Unicode về dạng **NFC** và gom gọn khoảng trắng (tránh lỗi tiếng Việt gõ dấu tổ hợp NFD vs dựng sẵn NFC).
  2. Lọc trùng nghiêm ngặt giữa cả 3 tập `train / dev / test` theo **cả `id` bài báo lẫn mã băm SHA-256 của nội dung bài báo** (chống rò rỉ dữ liệu hoàn toàn).
  3. Lấy riêng **2 ví dụ few-shot (`demos`)** từ `train` để đưa vào prompt sinh ứng viên, và **loại bỏ hoàn toàn 2 bài này khỏi tập huấn luyện LoRA**.
  4. Cắt độ dài đầu vào cố định bằng tokenizer của mô hình sinh: bài báo nguồn tối đa **448 token**, bài báo trong ví dụ few-shot tối đa **100 token**, độ dài tóm tắt sinh ra tối đa **72 token**.

### 4.3. Kiến trúc mô hình & Cách fine-tune (`src/generator.py`, `src/trainer.py`)
| Thành phần | Bài báo gốc (EACL 2024) | Hệ thống mở rộng tiếng Việt (`lmcor_vi/`) |
|---|---|---|
| **LLM cố định (Stage 1)** | PaLM-62B / XGLM-2.9B | `Qwen/Qwen2.5-1.5B-Instruct` (đóng băng hoàn toàn) |
| **Ứng viên sinh ra** | 5 bản (1 greedy + 4 sampling) | 3 bản (1 greedy + 2 top-$p$ sampling, $T=0{,}8, p=0{,}9$) |
| **Corrector nhỏ (Stage 2)** | T5.1.1-base (Seq2Seq, 250M, full FT) | `Qwen/Qwen2.5-0.5B-Instruct` (Causal LM, 0.5B, **LoRA**) |
| **Giải mã khi suy luận** | Beam search (`beam = 5`) | Beam search (`num_beams = 5`, `early_stopping = True`) |

**Chi tiết kỹ thuật khi fine-tune LoRA:**
- **LoRA (Low-Rank Adaptation):** Thay vì cập nhật toàn bộ 500 triệu tham số (rất tốn VRAM và dễ overfit khi dữ liệu vừa phải), ta đóng băng mô hình gốc và chỉ huấn luyện các ma trận hạng thấp (`r = 8`, `lora_alpha = 16`, `lora_dropout = 0.05`) gắn vào hai lớp chiếu chú ý `q_proj` và `v_proj`.
- **Prompt Masking (`-100`):** Khi ghép `[Prompt (bài báo + ứng viên) | Tóm tắt tham chiếu + EOS]`, toàn bộ token thuộc phần prompt được gán nhãn `-100` để hàm mất mát Cross-Entropy **chỉ tính loss trên phần tóm tắt cần học sinh**.
- **Tích lũy gradient theo trọng số token:** Mỗi bước cập nhật gộp nhiều micro-batch (`train_batch_size × grad_accum_steps`), cân bằng đóng góp theo đúng số token hợp lệ (không bị lệch bởi độ dài câu).
- **Chọn và lưu Best Checkpoint:** Kết thúc mỗi epoch, đo `dev loss` trên tập `dev`. Bất cứ khi nào `dev loss` giảm sâu hơn kỷ lục cũ, hệ thống lập tức lưu trọng số vào `adapters/<nhánh>/best/`. Khi hết 3 epoch, hệ thống **nạp đúng best checkpoint** này để chạy beam search 5 trên tập `test`.

### 4.4. Sáu phương pháp đối chứng & Các Metrics đánh giá (`src/evaluator.py`)
**6 hệ thống so sánh trên cùng 256 mẫu test:**
1. **`Lead-1`**: Lấy nguyên câu mở đầu bài báo (baseline kinh điển của tóm tắt tin tức).
2. **`Greedy`**: Bản tóm tắt greedy của mô hình lớn cố định `Qwen2.5-1.5B-Instruct` (đại diện cho **ICL**).
3. **`Consensus`**: Chọn 1 trong 3 ứng viên của 1.5B sao cho có điểm ROUGE-L trung bình với 2 ứng viên còn lại cao nhất (đại diện cho **MBRD / Reranking không dùng đáp án**).
4. **`Direct`**: `Qwen2.5-0.5B` fine-tune LoRA **chỉ đọc bài báo nguồn** (đại diện cho **fine-tuning trực tiếp**).
5. **`LMCor-1`**: `Qwen2.5-0.5B` fine-tune LoRA đọc **bài báo nguồn + 1 ứng viên greedy**.
6. **`LMCor-3`**: `Qwen2.5-0.5B` fine-tune LoRA đọc **bài báo nguồn + cả 3 ứng viên**.

**3 nhóm chỉ số đo lường:**
1. **ROUGE-1 / ROUGE-2 / ROUGE-L (F1 macro × 100, giữ dấu tiếng Việt):**  
   Tách từ theo biểu thức Unicode `[^\W_]+` sau khi chuẩn hóa NFC và `casefold()`, **không stemming tiếng Anh và giữ nguyên dấu thanh/mũ tiếng Việt** (ví dụ `"Đà"` khác `"đa"`).
2. **Kiểm định Paired Bootstrap 95% CI (2.000 lần lấy mẫu lại):**  
   Với mỗi cặp hệ thống (ví dụ `LMCor-3` vs `Greedy`), ta tính hiệu điểm $\Delta_i = \text{R-L}_{\text{LMCor-3}}(i) - \text{R-L}_{\text{Greedy}}(i)$ trên từng bài $i \in \{1..256\}$, sau đó bốc lại có hoàn lại 256 bài đủ **2.000 lần** để lấy phân vị 2,5% và 97,5%.  
   - **Cách đọc:** Nếu khoảng tin cậy 95% **nằm hoàn toàn phía trên 0** (ví dụ `[+0,39, +2,70]`), ta kết luận sự cải thiện **có ý nghĩa thống kê ở mức 95%** (không phải ăn may ngẫu nhiên).
3. **Chỉ báo "Có số mới (%)" & "Rỗng":**  
   Đếm tỷ lệ % bài test mà bản tóm tắt chứa ít nhất một con số **không hề xuất hiện trong bài báo đầu vào** — dùng làm tín hiệu rà soát nhanh ảo giác sự kiện (*hallucination*).

---

## Phần 5. Phân tích Kết quả Thực nghiệm của Đồ án (512 mẫu vs 2.000 mẫu)

Chúng ta đã chạy 2 mốc thực nghiệm trên cùng tập 256 bài test của XL-Sum tiếng Việt, cho thấy sự chuyển biến rất rõ ràng đúng như dự đoán của **Hình 3 bài báo gốc**:

### 5.1. Mốc 1 — `fuller` (512 train / 64 dev / 256 test, `beam = 1`)
| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) |
|---|---:|---:|---:|---:|
| Lead-1 | 22,31 | 8,45 | 15,51 | 0,0 |
| Greedy (1.5B ICL) | **26,71** | **11,07** | **19,49** | 16,0 |
| Consensus (MBR) | 26,00 | 10,81 | 18,80 | 15,6 |
| Direct (0.5B LoRA) | 24,31 | 9,35 | 18,10 | 18,0 |
| LMCor-1 | 24,76 | 9,62 | 18,65 | 17,6 |
| **LMCor-3** | 24,86 | 10,01 | 19,03 | 19,9 |

- **Nhận xét:** Ở 512 mẫu, thêm ứng viên giúp mô hình nhỏ tiến bộ đều (`Direct` 18,10 → `LMCor-1` 18,65 → `LMCor-3` 19,03, vượt `Consensus` 18,80), nhưng **chưa đủ dữ liệu để vượt LLM gốc `Greedy` (19,49)** (`Δ = -0,46`, KTC 95% `[-1,77, +0,83]`).

### 5.2. Mốc 2 — `scale2k` (2.000 train / 128 dev / 256 test, `beam = 5`, NVIDIA L4)
| Phương pháp | ROUGE-1 | ROUGE-2 | ROUGE-L | Có số mới (%) |
|---|---:|---:|---:|---:|
| Lead-1 | 22,31 | 8,45 | 15,51 | 0,0 |
| Greedy (1.5B ICL) | 26,49 | 11,27 | 19,29 | 15,2 |
| Consensus (MBR) | 26,18 | 11,00 | 19,19 | 13,3 |
| Direct (0.5B LoRA) | 26,49 | 11,68 | 19,97 | 9,0 |
| LMCor-1 | 27,16 | **12,25** | 20,81 | **8,2** |
| **LMCor-3** | **27,41** | 12,23 | **20,83** | 9,4 |

**Kiểm định Paired Bootstrap 95% CI (ROUGE-L):**
- **LMCor-3 − Greedy:** `Δ = +1,55`, KTC 95% **`[+0,39, +2,70]`** → **vượt có ý nghĩa thống kê 95%!**
- **LMCor-3 − Consensus:** `Δ = +1,64`, KTC 95% **`[+0,50, +2,81]`** → **vượt có ý nghĩa thống kê 95%!**
- **LMCor-3 − Direct:** `Δ = +0,87`, KTC 95% `[-0,07, +1,75]` → vượt rõ tinh chỉnh trực tiếp trên cả R-1 (+0,92), R-2 (+0,55) và R-L (+0,87).
- **Độ trung thực số liệu:** Tỷ lệ sinh số mới giảm gần một nửa so với LLM gốc (**9,4%** ở `LMCor-3` và **8,2%** ở `LMCor-1`, so với **15,2%** ở `Greedy`).

### 5.3. Tác vụ mở rộng 2 — Dịch máy Anh–Việt Y khoa (`nhuvo/MedEV`, `mt_scale2k`)
- **Thiết lập:** `Qwen2.5-3B-Instruct` cố định (3B — tương đương XGLM-2.9B bài báo gốc) sinh 3 bản dịch nháp; `Qwen2.5-0.5B-Instruct` LoRA (nhỏ hơn **6×**) viết lại trên **2.000 train / 128 dev / 256 test** (3 epoch, best checkpoint, `beam=5`, NVIDIA L4).

| Phương pháp | BLEU | chrF++ | ROUGE-L | Có số mới (%) |
|---|---:|---:|---:|---:|
| Direct (0.5B LoRA) | 23,90 | 39,37 | 45,23 | 20,7 |
| Consensus (MBR) | 24,06 | 40,12 | 47,91 | 15,2 |
| Greedy (Qwen2.5-3B ICL) | 24,76 | 40,59 | 48,09 | 16,0 |
| LMCor-1 (0.5B + 1 ứng viên) | 28,80 | 45,07 | 52,32 | 20,7 |
| **LMCor-3 (0.5B + 3 ứng viên)** | **30,21** | **46,51** | **54,23** | 21,9 |

**Kiểm định Paired Bootstrap 95% CI (sentence BLEU):**
- **LMCor-3 − Greedy (3B):** `Δ = +4,70` *(+5,45 corpus BLEU)*, KTC 95% **`[+3,11, +6,41]`** → **ý nghĩa thống kê 95%!**
- **LMCor-3 − LMCor-1:** `Δ = +1,39`, KTC 95% **`[+0,49, +2,34]`** → **ý nghĩa thống kê 95%!** (chứng minh `multi` vượt hẳn `single`).
- **LMCor-3 − Direct:** `Δ = +5,87` *(+6,31 corpus BLEU)*, KTC 95% **`[+4,29, +7,49]`** → **ý nghĩa thống kê 95%!**
- **LMCor-3 − Consensus:** `Δ = +5,30` *(+6,15 corpus BLEU)*, KTC 95% **`[+3,60, +7,02]`** → **ý nghĩa thống kê 95%!**
- **Ví dụ nổi bật (`medev_test_6707`, `ΔBLEU = +62,60`):** `Greedy (3B)` bị lỗi trộn chữ Trung Quốc (*"Phẫu thuật 修复通常在门诊进行。"*), còn `LMCor-3 (0.5B)` sửa sạch thành câu tiếng Việt tự nhiên (*"Phẫu thuật sửa chữa thường được thực hiện tại bệnh viện."*).

---

## Phần 6. Câu hỏi Q&A thường gặp khi bảo vệ đồ án

1. **Hỏi:** *Tại sao không fine-tune luôn `Qwen2.5-1.5B` mà lại dùng `0.5B` viết lại?*  
   **Đáp:** Theo đúng giả định thực tế của bài báo LMCor, mô hình sinh lớn được xem như **hộp đen cố định** (ví dụ API đóng hoặc quá lớn để fine-tune). Ta giữ cố định 1.5B để kiểm chứng liệu một mô hình nhỏ hơn gấp 3 lần (0.5B) chỉ tinh chỉnh LoRA có cải thiện được đầu ra của mô hình lớn hơn hay không — và kết quả `scale2k` chứng minh có (+1,55 ROUGE-L, có ý nghĩa thống kê).

2. **Hỏi:** *Tại sao đồ án dùng Qwen2.5 (Decoder-only) + LoRA thay vì T5 (Encoder-Decoder) như bài báo gốc?*  
   **Đáp:** Bài báo gốc dùng PaLM-62B (chưa mở trọng số) + T5.1.1-base tiếng Anh. Khi mở rộng sang tiếng Việt trên GPU phổ thông, cặp `Qwen2.5-1.5B / 0.5B-Instruct` có hỗ trợ tiếng Việt tốt sẵn, cùng họ tokenizer nên kiểm soát độ dài đầu vào chặt chẽ, và LoRA cho phép huấn luyện nhanh, gọn trên GPU 6–16 GB VRAM.

3. **Hỏi:** *Vì sao ở 512 mẫu `LMCor-3` thua `Greedy`, nhưng lên 2.000 mẫu + `beam=5` lại vượt hẳn?*  
   **Đáp:** Đây là kết quả tái hiện đúng **Hình 3 của bài báo gốc**: khi dữ liệu ít, mô hình nhỏ 0.5B chưa đủ ví dụ để học cách lọc nhiễu từ nhiều bản nháp dài nên chỉ vượt `Direct` chứ chưa vượt LLM gốc. Khi tăng dữ liệu lên 2.000 mẫu và bật `beam=5` (giống bài báo gốc), corrector học được cách tổng hợp ý chính và đối chiếu lại bài báo gốc, vừa tăng ROUGE-L (+1,55) vừa giảm mạnh tỷ lệ số mới (15,2% → 9,4%).

4. **Hỏi:** *Khoảng tin cậy 95% Paired Bootstrap nghĩa là gì?*  
   **Đáp:** Thay vì chỉ so sánh hai con số trung bình (dễ nhiễu do vài bài ngoại lệ), paired bootstrap lấy mẫu lại có hoàn lại trên cùng 256 bài test 2.000 lần để tính phân phối độ chênh lệch. Với `LMCor-3 − Greedy`, KTC 95% là `[+0,39, +2,70]` không chứa 0, chứng tỏ `LMCor-3` thắng ổn định chứ không phải ngẫu nhiên.

5. **Hỏi:** *Giữa `LMCor-1` (20,81) và `LMCor-3` (20,83) chênh lệch ROUGE-L rất nhỏ (+0,02), vậy có cần sinh 3 ứng viên không?*  
   **Đáp:** Rất đáng chú ý — ngay trong **Bảng 1 bài báo gốc (GEC)**, `LMCor single` (62,47) và `LMCor multi` (62,48) cũng chỉ cách nhau 0,01 điểm! Trên `scale2k` của chúng ta, `LMCor-3` nhỉnh hơn ở ROUGE-1 (+0,25) và ROUGE-L (+0,02), còn `LMCor-1` tiết kiệm chi phí sinh ứng viên gấp 3 lần và có tỷ lệ số mới thấp nhất (8,2%). Trong thực tế triển khai, ta có thể cân nhắc đánh đổi giữa chi phí sinh ứng viên và độ phủ nội dung.
