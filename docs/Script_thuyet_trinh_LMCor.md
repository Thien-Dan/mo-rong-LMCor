# Kịch bản Thuyết trình Chi tiết — LMCor (EACL 2024) & Mở rộng Tiếng Việt

- **Slide tương ứng:** `Trinh_bay_bai_bao_LMCor.pdf` (**28 trang**)
- **Thời lượng đề xuất:** **12 – 15 phút** (nói tốc độ tự nhiên, có khoảng nghỉ khi chuyển phần)
- **Mẹo trình bày:** Slide đã tối giản chữ, nên bạn hãy **nói bằng lời tự nhiên theo kịch bản dưới đây**, đồng thời dùng con trỏ/tay chỉ đúng con số in đậm màu xanh teal trên màn hình.

---

## MỞ ĐẦU (Trang 1 – 2 | ~45 giây)

### Slide 01 — Trang bìa
> *"Em xin chào cô và các bạn. Hôm nay nhóm em xin trình bày đồ án môn Xử lý Ngôn ngữ Tự nhiên: tái lập và mở rộng bài báo **'Small Language Models Improve Giants by Rewriting Their Outputs'** của nhóm tác giả Vernikos và cộng sự, công bố tại hội nghị **EACL 2024**. Bài báo đề xuất phương pháp **LMCor** — dùng một mô hình ngôn ngữ nhỏ để cải thiện đầu ra của các mô hình ngôn ngữ lớn. Ngoài việc tái lập đủ 4 bộ dữ liệu của bài báo gốc, nhóm em cũng xây dựng hệ thống mở rộng sang 2 tác vụ tiếng Việt là Tóm tắt tin tức và Dịch máy y khoa."*

### Slide 02 — Mục lục tổng
> *"Bài trình bày của nhóm gồm 4 phần chính:  
> Thứ nhất, giới thiệu động cơ, cơ chế và công thức huấn luyện của LMCor.  
> Thứ hai, trình bày kết quả trong bài báo gốc và kết quả nhóm tái lập trực tiếp trên cả 4 bộ dữ liệu gốc.  
> Thứ ba, phần mở rộng của nhóm sang 2 tác vụ tiếng Việt: XL-Sum và MedEV.  
> Và cuối cùng là phần Kết luận."*

---

## PHẦN 1: GIỚI THIỆU & PHƯƠNG PHÁP LMCOR (Trang 3 – 8 | ~3,5 phút)

### Slide 03 — Chuyển phần 1 *(lướt nhanh 3 giây)*
> *"Đầu tiên, chúng ta đi vào Phần 1: Giới thiệu và phương pháp LMCor."*

### Slide 04 — Bài toán: Giới hạn của LLM lớn
> *"Trong thực tế khi áp dụng các LLM lớn như PaLM-62B hay GPT vào một tác vụ có sẵn dữ liệu gán nhãn, ta gặp 2 bài toán ngược nhau.  
> Nếu dùng **Few-shot Prompting (ICL)** thì chỉ đưa được vài ví dụ vào prompt — bỏ phí hàng nghìn mẫu dữ liệu có nhãn, kết quả lại hay nhảy lên xuống tùy ví dụ chọn và thường thua mô hình chuyên biệt.  
> Còn nếu muốn **Fine-tune trực tiếp LLM** thì chi phí GPU quá khổng lồ, thậm chí bất khả thi với các mô hình chỉ cung cấp qua API hộp đen.  
> Từ đó bài báo đặt ra câu hỏi cốt lõi: **Làm sao tận dụng được dữ liệu có nhãn để nâng chất lượng đầu ra của LLM, mà vẫn giữ nguyên LLM cố định?**"*

### Slide 05 — Quan sát cốt lõi: Viết lại vượt trội Chọn lọc
> *"Trước LMCor, hướng phổ biến là **Reranking** — cho LLM sinh nhiều ứng viên rồi chọn ra 1 câu tốt nhất.  
> Nhưng nhóm tác giả làm một phân tích giới hạn lý thuyết (Oracle) trên 10 ứng viên của cùng một LLM và phát hiện: **Oracle-combine** — tức ghép các chỗ sửa đúng nằm rải rác ở nhiều ứng viên — đạt điểm cao hơn hẳn **Oracle-rank** (chỉ chọn 1 câu có sẵn).  
> Cô và các bạn có thể nhìn ví dụ bên phải: câu gốc sai hai chỗ là 'go' và 'buyed'. Ứng viên $c_1$ sửa đúng 'went' nhưng vẫn sai 'buyed'; ứng viên $c_2$ ngược lại. Nếu chỉ rerank chọn 1 câu thì kiểu gì cũng còn sót 1 lỗi. Nhưng nếu có một mô hình biết đọc cả hai và **viết lại**, nó ghép được câu đúng hoàn chỉnh: 'She went and bought a book'. Đây chính là trực giác nền tảng của LMCor."*

### Slide 06 — LMCor — Giai đoạn 1: Sinh tập ứng viên
> *"Từ ý tưởng đó, LMCor được thiết kế thành 2 giai đoạn tách biệt.  
> Ở **Giai đoạn 1**, LLM lớn — như PaLM-62B hoặc XGLM-2.9B — được giữ **đóng băng hoàn toàn**, chỉ tương tác qua prompt gồm văn bản nguồn $x$, chỉ dẫn $d$ và vài ví dụ few-shot $e$.  
> Với mỗi đầu vào, LLM sinh ra tập ứng viên $C$ gồm **1 bản Greedy** để giữ nền tảng ổn định, kết hợp với **4 bản Sampling** (dùng nhiệt độ $T=0,7$ hoặc top-$p$) để tạo sự đa dạng về cách diễn đạt và các chi tiết bổ sung."*

### Slide 07 — LMCor — Giai đoạn 2: Mô hình nhỏ viết lại
> *"Sang **Giai đoạn 2**, ta ghép văn bản nguồn $x$ và toàn bộ tập ứng viên $C$, ngăn cách bằng token `[s]`, rồi đưa vào một mô hình rất nhỏ — trong bài báo gốc là **T5.1.1-base chỉ 250 triệu tham số** (nhỏ hơn PaLM-62B khoảng 250 lần) — để huấn luyện dự đoán đáp án chuẩn $y$ và giải mã bằng **Beam Search với `beam = 5`**.  
> Bài báo xét 2 biến thể: **LMCor single** chỉ nhận 1 bản greedy, còn **LMCor multi** nhận toàn bộ tập ứng viên. Nhờ nhìn thấy cả nguồn $x$ lẫn nhiều bản nháp, Corrector học được cùng lúc 3 hành vi: **Rank** (chọn ý hay), **Combine** (ghép chi tiết đúng), và **Edit** (đối chiếu nguồn $x$ để sửa lỗi hoặc bỏ thông tin bịa đặt)."*

### Slide 08 — Quy trình huấn luyện & Công thức cốt lõi *(nhấn kỹ phần này)*
> *"Về mặt toán học, đây là 4 công thức lõi chi phối quá trình huấn luyện và suy luận:  
> 1. **Hàm mất mát Masked Cross-Entropy:** Tối ưu xác suất sinh từng token đích $y_t$ có điều kiện trên nguồn $x$ và tập ứng viên $C$. Toàn bộ phần đầu vào $[x, C]$ được gán nhãn `-100` để hàm loss chỉ tính trên phần đáp án đích.  
> 2. **Tinh chỉnh gọn nhẹ bằng LoRA:** Trong bài báo gốc, tác giả full fine-tune T5-base 250M. Khi nhóm em tái lập và mở rộng bằng họ mô hình Decoder-only gọn nhẹ (`Qwen2.5-0.5B`), nhóm giữ cố định trọng số gốc $W_0$ và chỉ học hai ma trận hạng thấp $B, A$ (rank $r=8, \alpha=16$) trên các lớp `q_proj, v_proj`.  
> 3. **Tích lũy gradient theo trọng số token:** Giúp các micro-batch có độ dài câu khác nhau đóng góp công bằng đúng theo số token đích $N_b$.  
> 4. **Giải mã Beam Search (`beam = 5`):** Suy luận từ **Best Checkpoint** (checkpoint có `dev loss` thấp nhất) để tìm chuỗi có tổng log-xác suất cao nhất.  
> Toàn bộ quy trình và 4 công thức này được nhóm áp dụng nhất quán cho cả phần tái lập 4 bộ gốc lẫn phần mở rộng 2 bộ tiếng Việt phía sau."*

---

## PHẦN 2: THỰC NGHIỆM BÀI BÁO GỐC & TÁI LẬP 4/4 BỘ DỮ LIỆU (Trang 9 – 18 | ~4,5 phút)

### Slide 09 — Chuyển phần 2 *(lướt nhanh 3 giây)*
> *"Tiếp theo là Phần 2: Thực nghiệm trong bài báo gốc và kết quả nhóm em tái lập lại trên đủ 4 bộ dữ liệu."*

### Slide 10 — Thiết lập thực nghiệm (Bài báo gốc)
> *"Bài báo gốc đánh giá trên 4 tác vụ khác nhau: Sửa lỗi ngữ pháp (**CoNLL-14**, đo $F_{0.5}$ — thước đo ưu tiên độ chính xác Precision gấp đôi Recall để tránh sửa nhầm), Sinh mô tả từ bảng (**E2E NLG**, đo ROUGE-2/L), Tóm tắt tin tức (**XSum**, đo ROUGE-1/2/L) và Dịch máy Anh–Đức (**WMT22**, đo BLEU, COMET, BLEURT). Ba tác vụ đầu dùng PaLM-62B, dịch máy dùng XGLM-2.9B; tất cả đều so sánh với ICL gốc, T5-base tinh chỉnh trực tiếp, MBRD và Oracle reranker."*

### Slide 11 — Dữ liệu mẫu: Sửa lỗi ngữ pháp & Sinh mô tả
> *"Để dễ hình dung dữ liệu đầu vào – đầu ra:  
> Ở **CoNLL-14**, đầu vào là câu tiếng Anh có lỗi ngữ pháp như 'interested on learn' và cần sửa thành 'interested in learning'.  
> Ở **E2E NLG**, đầu vào là các cặp thuộc tính–giá trị về nhà hàng như `name[The Vaults], eatType[pub], area[riverside]`, và đầu ra là một câu mô tả tự nhiên bao phủ đủ các thuộc tính đó."*

### Slide 12 — Dữ liệu mẫu: Tóm tắt tin tức & Dịch máy
> *"Ở **XSum**, đầu vào là một bài báo BBC tiếng Anh khá dài, mục tiêu là cô đọng thành đúng **1 câu tóm tắt mang tính trừu tượng cao**.  
> Còn **WMT22** là bài toán dịch câu đa miền từ tiếng Anh sang tiếng Đức."*

### Slide 13 — Kết quả bài báo: GEC & E2E NLG
> *"Nhìn vào kết quả của bài báo gốc ở 2 tác vụ đầu:  
> Trên **GEC**, LMCor multi đạt **62,48 $F_{0.5}$**, tăng +2,56 điểm so với PaLM-62B ICL và vượt T5-base tinh chỉnh; đáng chú ý là single và multi gần như ngang nhau.  
> Trên **E2E NLG**, LMCor multi đạt **53,4 ROUGE-L**, không chỉ vượt PaLM ICL tới +7,8 điểm mà còn **vượt cả trần Oracle Reranker (+3,0 ROUGE-L)** và vượt T5-base tinh chỉnh — chứng minh rõ viết lại mạnh hơn chọn lọc."*

### Slide 14 — Kết quả bài báo: Tóm tắt (XSum) & Dịch máy (WMT22)
> *"Sang 2 tác vụ còn lại:  
> Trên **XSum**, LMCor multi tăng rất mạnh **+8,29 ROUGE-L** so với PaLM-62B ICL (vượt xa cả PaLM-540B ICL), nhưng vẫn còn thua nhẹ T5-base tinh chỉnh trực tiếp 0,74 điểm.  
> Trên **WMT22 Anh–Đức**, LMCor multi dẫn đầu toàn diện cả BLEU (**25,15**, tăng +7,83 so với XGLM-2.9B) lẫn COMET (**77,45**), vượt cả Oracle reranker và T5-base."*

### Slide 15 — Phân tích: Quy mô dữ liệu & Độ ổn định Prompt
> *"Bài báo cũng chỉ ra 2 tính chất rất thú vị.  
> Bên trái là **Hình 3 về quy mô dữ liệu**: khi chỉ có 1.000 mẫu train, LMCor vượt T5 tinh chỉnh tới ~15 điểm nhưng vẫn còn dưới PaLM few-shot; phải tăng dữ liệu lên mới bắt kịp và vượt hẳn LLM gốc. Tí nữa ở phần Tiếng Việt nhóm em cũng tái hiện được đúng quy luật này.  
> Bên phải là **Bảng 5 về độ ổn định prompt**: khi đổi 3 bộ ví dụ few-shot khác nhau lúc suy luận, điểm PaLM ICL dao động mạnh với độ lệch chuẩn **1,9**, còn khi đi qua LMCor độ lệch chuẩn giảm hơn 6 lần xuống chỉ còn **0,3**."*

### Slide 16 — Phân tích: Tái sử dụng LLM khác & Giới hạn
> *"Ngoài ra, Corrector train một lần từ PaLM-62B có thể **tái sử dụng trực tiếp không cần train lại** cho LLM khác: kéo PaLM-8B tăng vọt **+13,27 $F_{0.5}$**, và đổi sang họ khác là GPT3-Codex vẫn tăng từ 34,2 lên 44,8 ROUGE-2.  
> Về giới hạn: bỏ nguồn $x$ sẽ làm giảm điểm (45,6 → 44,5); khi mô hình sinh đã quá mạnh (như PaLM-540B hay Pegasus đã fine-tune) thì lợi ích thu hẹp; và quy trình đòi hỏi tốn thêm lượt gọi LLM cùng dữ liệu có nhãn."*

### Slide 17 — Tái lập dữ liệu gốc (1/2): GEC & E2E NLG *(phần nhóm tự chạy!)*
> *"Để kiểm chứng trực tiếp phương pháp trên đúng dữ liệu của bài báo gốc với mô hình gọn nhẹ hơn, nhóm em đã chạy tái lập đủ cả 4 bộ dữ liệu bằng cặp **Qwen2.5-3B cố định** làm LLM sinh và **Qwen2.5-0.5B tinh chỉnh LoRA** (nhỏ hơn 6 lần) làm Corrector, quy mô 2.000 mẫu train / 128 dev / 256 test và giải mã `beam = 5`.  
> Ở **GEC** (CoEdIT + JFLEG multi-ref), LMCor-3 đạt **59,34 $F_{0.5}$**, vượt **Greedy 3B tới +9,39 điểm** và vượt cả **Oracle (+5,04)** có ý nghĩa thống kê 95%.  
> Ở **E2E NLG cleaned** (đúng 3 file CSV của Bảng 2), LMCor-3 đạt **56,16 ROUGE-L**, vượt **Greedy (+3,51)**, vượt **Direct (+0,87)** và đặc biệt **vượt cả Oracle Reranker (+1,29)** có ý nghĩa thống kê 95%, với **0,0% lỗi số mới** — tái hiện chính xác kết luận cốt lõi của Bảng 2 bài báo gốc."*

### Slide 18 — Tái lập dữ liệu gốc (2/2): XSum & WMT22 En–De *(phần nhóm tự chạy!)*
> *"Tiếp tục với 2 bộ gốc còn lại:  
> Trên **XSum** (`EdinburghNLP/xsum` chính thức), LMCor-3 đứng đầu toàn bảng với **31,86 ROUGE-1 / 25,08 ROUGE-L**, vượt **Greedy 3B (+6,72)** và vượt cả **Oracle (+3,48)** có ý nghĩa thống kê 95%.  
> Trên **WMT22 Anh–Đức** (tập test WMT22 chính thức qua `sacrebleu`), mô hình nhỏ `Direct 0.5B` dịch trực tiếp chỉ được **13,36 BLEU**, nhưng khi kết hợp 3 bản nháp của 3B theo LMCor-3, điểm vọt lên **21,44 BLEU** — tăng **+8,08 BLEU** so với Direct và vượt cả **Greedy 3B (+1,08 BLEU)**.  
> Như vậy trên **cả 4/4 bộ dữ liệu gốc**, nhóm đều tái lập thành công xu hướng của bài báo."*

---

## PHẦN 3: MỞ RỘNG SANG TIẾNG VIỆT (Trang 19 – 25 | ~4 phút)

### Slide 19 — Chuyển phần 3 *(lướt nhanh 3 giây)*
> *"Sau khi tái lập thành công 4 bộ gốc, nhóm chuyển sang Phần 3: Mở rộng LMCor sang Tiếng Việt."*

### Slide 20 — Thiết lập thực nghiệm Tiếng Việt (Hệ thống `lmcor_vi/`)
> *"Nhóm áp dụng **y nguyên quy trình 2 giai đoạn và công thức huấn luyện LoRA ở Phần 1** cho 2 tác vụ tiếng Việt:  
> 1. **Tóm tắt tin tức Tiếng Việt** trên bộ **XL-Sum** (BBC Tiếng Việt — đồng nguồn BBC với XSum gốc), dùng `Qwen2.5-1.5B` cố định → `0.5B` LoRA (tỷ lệ 3×).  
> 2. **Dịch máy Anh–Việt chuyên ngành y khoa** trên bộ **MedEV**, dùng `Qwen2.5-3B` cố định → `0.5B` LoRA (tỷ lệ 6×).  
> Toàn bộ dữ liệu được chuẩn hóa Unicode NFC (xử lý lỗi mã tổ hợp NFD của các bài báo cũ), lọc trùng chặt chẽ bằng SHA-256 giữa `train/dev/test` và tách riêng ví dụ few-shot để chống rò rỉ dữ liệu tuyệt đối."*

### Slide 21 — Dữ liệu mẫu thực tế: XL-Sum & MedEV
> *"Đây là 2 mẫu thật trích từ dữ liệu nhóm sử dụng:  
> Bên trái là **XL-Sum Tiếng Việt** — bài báo trung bình hơn 600 từ nhưng tóm tắt chuẩn chỉ khoảng 30 từ và mang tính trừu tượng cao.  
> Bên phải là **MedEV** — các câu y khoa ngắn khoảng 25 từ nhưng giàu thuật ngữ chuyên ngành, rất phù hợp để kiểm chứng khả năng hiệu đính của LMCor."*

### Slide 22 — Hội tụ `Dev Loss` & Chọn Best Checkpoint (Tiếng Việt)
> *"Đây là quá trình hội tụ `dev loss` thực tế qua 3 epoch của 2 tác vụ tiếng Việt.  
> Trên **XL-Sum**, cả 3 nhánh đều đạt đáy ở **Epoch 2** rồi tăng nhẹ ở Epoch 3 — nhờ cơ chế tự động lưu **Best Checkpoint**, hệ thống đã chặn được overfit và chọn đúng trọng số ở Epoch 2.  
> Còn trên **MedEV**, `dev loss` giảm sâu liên tục đến Epoch 3, trong đó **LMCor-3 đạt loss thấp nhất là 1,648**, thấp hơn hẳn Direct (1,805) và LMCor-1 (1,687)."*

### Slide 23 — Kết quả Tác vụ 1: Tóm tắt XL-Sum Tiếng Việt
> *"Trên 256 bài test của **XL-Sum Tiếng Việt**, `LMCor-3` đạt **27,41 ROUGE-1 / 20,83 ROUGE-L** — vượt **Greedy 1.5B (+1,55 R-L)** và vượt **Consensus (+1,64 R-L)** có ý nghĩa thống kê ở mức 95% theo kiểm định Paired Bootstrap 2.000 lần.  
> Đặc biệt có 2 điểm rất đáng chú ý: thứ nhất, tỷ lệ sinh **số mới không có trong bài báo** giảm gần một nửa từ **15,2% xuống còn 9,4%**; thứ hai, trước khi chạy 2.000 mẫu, nhóm đã thử ở mốc **512 mẫu** thì LMCor-3 chỉ đạt 19,03 (còn dưới Greedy) — khi tăng lên 2.000 mẫu + `beam = 5` thì vượt hẳn, tái hiện đúng quy luật quy mô dữ liệu ở Hình 3 bài báo gốc."*

### Slide 24 — Kết quả Tác vụ 2: Dịch máy Anh–Việt (MedEV)
> *"Trên **MedEV Dịch máy Anh–Việt**, kết quả còn rõ nét hơn nữa: mô hình nhỏ `0.5B` học theo **LMCor-3** đạt **30,21 BLEU / 46,51 chrF++ / 54,23 ROUGE-L**.  
> Nhìn sang bảng Bootstrap 95% bên phải, **cả 4 phép so sánh đều nằm hoàn toàn phía trên 0**: vượt **Greedy 3B (+4,70 sentence BLEU / +5,45 corpus BLEU)**, vượt **Direct (+5,87)**, vượt **Consensus (+5,30)** và vượt cả **LMCor-1 (+1,39)** — chứng minh trực tiếp trên tiếng Việt rằng việc kết hợp nhiều ứng viên tốt hơn rõ rệt so với chỉ dùng 1 ứng viên."*

### Slide 25 — Phân tích định tính: Các ca cải thiện tiêu biểu
> *"Cuối cùng là 2 ví dụ đầu ra thực tế minh họa cách LMCor cải thiện chất lượng:  
> Ở **XL-Sum** (`+26,22 ROUGE-L`), bản Greedy của 1.5B viết dài dòng liệt kê nhiều bộ ngành, còn LMCor-3 cô đọng lại thành đúng 1 câu ngắn sát với bản tham chiếu BBC.  
> Ở **MedEV** (`+62,60 BLEU`), khi dịch câu y khoa tiếng Anh, mô hình `Qwen2.5-3B` ở chế độ few-shot bị **lỗi rơi ngôn ngữ trộn chữ Trung Quốc** vào giữa câu, còn mô hình nhỏ `0.5B` qua LMCor-3 đã hiệu đính lại thành một câu tiếng Việt trọn vẹn và tự nhiên."*

---

## PHẦN 4: KẾT LUẬN & HỎI ĐÁP (Trang 26 – 28 | ~1 phút)

### Slide 26 — Chuyển phần 4 *(lướt nhanh 2 giây)*
> *"Và sau đây em xin tóm tắt lại phần Kết luận."*

### Slide 27 — Kết luận
> *"Tổng kết lại đồ án đạt được hai kết quả chính:  
> Thứ nhất, nhóm đã trình bày rõ cơ chế và **tái lập thành công đủ 4/4 tác vụ trên dữ liệu bài báo gốc** (GEC, E2E NLG, XSum, WMT22) bằng cặp mô hình gọn nhẹ `3B → 0.5B` LoRA, trong đó LMCor-3 vượt LLM gốc trên cả 4 bộ và vượt cả trần Oracle Reranker trên 3 bộ.  
> Thứ hai, nhóm đã **mở rộng thành công sang 2 tác vụ Tiếng Việt** là Tóm tắt XL-Sum (+1,55 ROUGE-L, giảm gần nửa lỗi số mới) và Dịch máy y khoa MedEV (30,21 BLEU, vượt toàn diện 4 đối chứng ở mức tin cậy 95%).  
> Trên cả **6/6 tác vụ**, kết quả đều khẳng định một mô hình nhỏ 0.5B hoàn toàn có thể cải thiện đáng kể đầu ra của LLM lớn gấp 3 đến 6 lần mà không cần fine-tune LLM."*

### Slide 28 — Cảm ơn & Hỏi đáp
> *"Phần trình bày của nhóm em đến đây là kết thúc. Toàn bộ mã nguồn, notebook và kết quả chi tiết đều đã được nhóm công khai trên GitHub. Em cảm ơn cô và các bạn đã lắng nghe, rất mong nhận được câu hỏi và góp ý ạ!"*

---

## PHỤ LỤC: 5 CÂU HỎI PHẢN BIỆN HAY GẶP (Q&A)

1. **Cô hỏi:** *Tại sao trên GEC tái lập (Slide 17), `Direct` (61,16) có corpus $F_{0.5}$ nhỉnh hơn `LMCor-3` (59,34), nhưng Bootstrap 95% lại báo `LMCor-3` hơn `Direct`?*  
   **Trả lời:** Vì `table` tính **corpus-level $F_{0.5}$** (cộng dồn TP/FP/FN toàn tập, nơi câu nhiều lỗi chi phối trọng số lớn), còn Bootstrap tính trên **trung bình sentence-level $F_{0.5}$** từng câu. Ngoài ra trên JFLEG, `Direct` sửa ít hơn nên Precision cao hơn (63,84%), còn `LMCor-3` có Recall cao nhất (53,76%) và `dev loss` thấp nhất (0,782 vs 0,816).

2. **Cô hỏi:** *Tại sao GEC tái lập dùng JFLEG thay vì CoNLL-14?*  
   **Trả lời:** Tập test CoNLL-14 yêu cầu đăng ký bản quyền riêng với NUS và không mở tải tự động trên Hugging Face; vì vậy nhóm dùng tập train/dev `grammarly/coedit` (cùng nguồn BEA-19/NUCLE/FCE của bài báo) và tập test công khai chuẩn **JFLEG** (4 đáp án sửa chuẩn/câu) để đảm bảo mã nguồn hoàn toàn mở và tái lập được 1-click.

3. **Cô hỏi:** *Dùng LoRA trên Qwen2.5-0.5B có làm sai khác bản chất bài báo gốc dùng T5-base full fine-tune không?*  
   **Trả lời:** Không ạ. Bản chất của LMCor là giữ LLM sinh cố định và tối ưu hàm mất mát Cross-Entropy có điều kiện trên $(x, C)$ bằng một mô hình nhỏ, sau đó giải mã `beam = 5`. Nhóm dùng **Prompt Masking (`-100`)** trên Qwen2.5-0.5B để hàm loss tương đương toán học với Encoder–Decoder T5, và dùng LoRA để gọn nhẹ trên GPU phổ thông.

4. **Cô hỏi:** *Tại sao trên WMT22 (Slide 18), `Direct 0.5B` chỉ được 13,36 BLEU nhưng `LMCor-3` lại lên tới 21,44 BLEU?*  
   **Trả lời:** Vì 0.5B quá nhỏ để tự dịch tiếng Đức từ đầu với chỉ 2.000 câu train, nên `Direct` dịch rất yếu (13,36). Nhưng khi có 3 bản dịch nháp từ `Qwen2.5-3B` làm điểm tựa, 0.5B chỉ cần học cách tổng hợp và hiệu đính nên điểm tăng vọt **+8,08 BLEU** và vượt luôn cả bản Greedy của 3B (20,36). Đây là minh chứng đẹp nhất cho sức mạnh của LMCor.

5. **Cô hỏi:** *Chi phí sinh 3 ứng viên có làm hệ thống chậm đi khi triển khai thật không?*  
   **Trả lời:** Có đánh đổi về độ trễ ở bước sinh ứng viên — đây cũng là giới hạn mà chính bài báo gốc thừa nhận. Tuy nhiên ở tác vụ như E2E NLG hay XL-Sum, biến thể `LMCor-1` (chỉ cần 1 bản greedy duy nhất từ LLM, không tốn thêm lượt sampling) đã đạt điểm rất sát hoặc ngang `LMCor-3`, nên thực tế có thể chọn `LMCor-1` khi cần tối ưu chi phí API.
