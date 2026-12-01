---
title: Kịch bản Thuyết trình Bản Gốc v1 (13 Slides — Bản lưu tham khảo)
course: "[012012710502] - Học sâu - CNS_CS1"
duration: "~10 phút (13 slides)"
---

# KỊCH BẢN THUYẾT TRÌNH — BẢN CŨ (V1 — 13 SLIDES)

> File này lưu nguyên vẹn **kịch bản thuyết trình bản v1 (13 slide)** trước khi tách thêm Slide Monitoring & khung 5W, để bạn dễ mở đối chiếu. Bản chính khớp với **14 slide PDF hiện tại** (đã bổ sung rõ phần nêu bài toán + văn nói liền mạch + khung What/Why/When/Which/How) nằm tại `modeling/docs/SLIDE_OUTLINE_AND_SCRIPT.md`.

---

### SLIDE 01 — TRANG BÌA (20 giây)
> "Em xin kính chào thầy/cô và các bạn. Em đại diện Nhóm 8 trình bày đồ án môn Học sâu với đề tài: **Xây dựng hệ thống phân tích trận bóng đá từ video truyền hình bằng thị giác máy tính**, với mục tiêu tối thiểu bắt buộc là hoàn thiện mô hình **Object Detection phát hiện cầu thủ (`person`) và quả bóng (`ball`)**. Trong khoảng 10 phút tới, nhóm sẽ đi nhanh qua bài toán, phát hiện từ dữ liệu, kiến trúc YOLO26n và các giải pháp kỹ thuật tự xây dựng, kết quả thực nghiệm đối chiếu bài báo gốc, demo trực quan và phân tích lỗi."

### SLIDE 02 — BÀI TOÁN, PHẠM VI & MỤC TIÊU (45 giây)
> "Về mặt nghiệp vụ, huấn luyện viên và chuyên viên phân tích tốn rất nhiều giờ để cắt và gắn thẻ clip thủ công sau mỗi trận đấu. Để tự động hóa, hệ thống phân tích bóng đá được tách thành 5 bài toán nối tiếp — từ phát hiện đối tượng, gán ID theo dõi, phân đội, chiếu tọa độ sân 2D cho đến thống kê chiến thuật.
>
> Tuy nhiên, vì tập dữ liệu được cung cấp là ảnh tĩnh rời, không có Track ID hay điểm mốc sân, nhóm chủ động khóa phạm vi bắt buộc ở **Task 1: Object Detection cho `ball` và `person`**. Lý do đơn giản: nếu phát hiện sai hoặc mất dấu quả bóng — vốn cực nhỏ, bay nhanh và hay dính vào chân cầu thủ — thì toàn bộ các bước phía sau đều vô nghĩa. Mục tiêu định lượng của nhóm là vượt rõ rệt Baseline zero-shot nội bộ và vượt mốc mạnh nhất **YOLOv8n ở độ phân giải 1200** của bài báo gốc Moutselos & Maglogiannis năm 2023."

### SLIDE 03 — DỮ LIỆU `SoccerNet_v3_H250` & KIỂM TOÁN 0 LEAKAGE (50 giây)
> "Nhóm sử dụng bản gốc **SoccerNet_v3_H250** từ Zenodo theo giấy phép CC BY 4.0, gồm **19,786 ảnh màu RGB** từ **399 trận đấu** thuộc 6 giải hàng đầu châu Âu, tổng cộng gần **290,000 bounding box** gồm 2 lớp: `0: ball` và `1: person` — trong đó `person` gộp cầu thủ, thủ môn, trọng tài và ban huấn luyện.
>
> Trước khi đụng đến mô hình, nhóm viết bộ kiểm toán tự động trên toàn bộ dữ liệu: kết quả cho thấy **0 ảnh hỏng, 0 lỗi định dạng nhãn, và quan trọng nhất là 0 trận đấu bị rò rỉ chéo giữa Train, Validation và Test**. Nhóm phát hiện 10 cặp ảnh trùng MD5 nội bộ ở tập train do frame live và replay giống hệt nhau, nên đã loại sạch bằng cơ chế **hardlink không nhân bản dữ liệu**, thu được đúng **14,358 ảnh train**, giữ nguyên **2,726 ảnh valid** và **2,692 ảnh test** để so sánh công bằng 1–1 với bài báo gốc."

### SLIDE 04 — PHÁT HIỆN EDA #1: NÚT THẮT ĐỘ PHÂN GIẢI CỦA QUẢ BÓNG (50 giây)
> "Đây là phát hiện quan trọng nhất từ bước EDA giúp nhóm thiết kế đúng thí nghiệm thay vì đoán mò. Như biểu đồ mô phỏng phép co giãn *letterbox* bên trái: quả bóng trong dữ liệu có kích thước trung vị chỉ **16.8 pixel**, và hơn 30% ảnh có độ phân giải Full HD 1080p.
>
> Khi thu ảnh về kích thước chuẩn **640×640**, có tới **59.48% số quả bóng bị co nhỏ dưới 8 pixel** — tức nhỏ hơn đúng 1 ô lưới của tầng đặc trưng nông nhất `P3 (stride 8)`, khiến quả bóng gần như biến mất thành vài điểm ảnh lẫn vào cỏ. Ngược lại, khi nâng đầu vào lên **1280×1280**, tỷ lệ bóng dưới 8 pixel rớt mạnh từ **59.5% xuống chỉ còn 2.47%**. Con số này chứng minh về mặt toán học vì sao **độ phân giải đầu vào (`imgsz=1280`)** là ưu tiên thí nghiệm số 1 của đồ án."

### SLIDE 05 — PHÁT HIỆN EDA #2: CHỒNG LẤN NGƯỜI & MẪU ÂM `0-BALL` (45 giây)
> "Phát hiện EDA thứ hai nằm ở mức độ chồng lấn và phân bố ảnh âm tính. Biểu đồ cho thấy gần một nửa — chính xác là **47.32%** — quả bóng chạm vào khung bao cầu thủ, trong đó **31.3%** bị che từ một nửa trở lên và **15.9%** nằm trọn trong hộp người. Hệ quả kỹ thuật trực tiếp là tuyệt đối **không được bật `agnostic_nms`**, vì NMS không phân biệt lớp sẽ xóa luôn quả bóng khi nó nằm trong hộp cầu thủ.
>
> Bên cạnh đó, **21.7%** số ảnh không hề có bóng trong cuộc — đây là tập mẫu âm hợp lệ, nên ngoài Recall bắt bóng, nhóm bắt buộc đo thêm chỉ số **`0-Ball FP/img`** để kiểm soát việc mô hình báo nhầm chấm phạt đền hay găng tay thủ môn thành quả bóng."

### SLIDE 06 — KIẾN TRÚC `YOLO26n` & HỆ METRIC RIÊNG CHO QUẢ BANH (55 giây)
> "Từ hai nút thắt của EDA, nhóm lựa chọn kiến trúc **YOLO26n** (Ultralytics `8.4.215`, gọn nhẹ chỉ **2.39 triệu tham số** sau fuse và **5.4 GFLOPs** — nhẹ hơn **20.5%** so với YOLOv8n của bài báo gốc) nhờ ba cơ chế ăn khớp trực tiếp với bài toán:
>
> Thứ nhất là đầu phát hiện **NMS-Free End-to-End** dùng gán nhãn kép *one-to-many* lúc huấn luyện và *one-to-one* lúc suy luận, giúp giữ tốt các cặp bóng–cầu thủ chồng lấn. Thứ hai là cơ chế **STAL** tự động nới sàn kích thước hộp nhỏ dưới `16 pixel` khi gán nhãn dương, giúp quả bóng nhỏ không bị bỏ quên khi tính loss. Và thứ ba là bộ tối ưu **MuSGD** kết hợp cộng dồn gradient **`nbs = 64`**.
>
> Về đánh giá, nhóm không chỉ nhìn mAP tổng mà tách riêng từng lớp, tính song song **AP11** để so 1–1 với bài báo gốc, **COCO mAP** để đo độ khít hộp, và **Center-Distance bán kính 5 pixel** vì với bóng nhỏ 12 pixel, lệch 3 pixel có thể tụt IoU dưới 0.5 nhưng tâm vẫn đủ chính xác cho bài toán theo dõi bóng."

### SLIDE 07 — THIẾT KẾ HỆ THỐNG & 3 GIẢI PHÁP KỸ THUẬT TỰ XÂY DỰNG (55 giây)
> "Một điểm nhấn kỹ thuật quan trọng của nhóm là toàn bộ hạ tầng huấn luyện và đánh giá được tự thiết kế chuẩn mực, chạy trơn tru trên laptop **RTX 4060 8 GB VRAM / 15.2 GB RAM** và đồng bộ 100% sang Google Colab.
>
> Cụ thể, nhóm đã giải quyết 3 vấn đề thực tế: Thứ nhất, mã nguồn Ultralytics mặc định nhân đôi `workers * 2` ở bước validation, gây tràn pagefile `WinError 1455` trên Windows; lớp **`WindowsSafeDetectionTrainer`** của nhóm giữ 4 worker cho train nhưng ép 0 worker cho validation, giúp tăng tốc gấp **3 lần** và chạy liên tục gần **8 giờ với 0 crash, 0 OOM**.
>
> Thứ hai, hàm fitness mặc định của Ultralytics chấm 100% `mAP@0.5:0.95` trung bình hai lớp nên lớp `person` rất dễ kéo lệch `best.pt`; nhóm viết **`BallCheckpointCallback`** lưu song song **`best_ball.pt`** tối ưu riêng cho bóng có bảo vệ `person AP50 ≥ 0.80`. Thứ ba, script `evaluate.py` tách riêng ngưỡng tin cậy cho bóng trên Validation và khóa cứng tập Test, chỉ cho phép chấm đúng 1 lần duy nhất ở cuối đồ án."

### SLIDE 08 — VÒNG LẶP HUẤN LUYỆN `E0 → E1 → E2` (60 giây)
> "Trước khi huấn luyện dài, nhóm đã kiểm thử pass **18/18 unit test** và chạy **GPU Smoke Test** xác minh VRAM và cơ chế `--resume` trên cả E1, E2, E3.
>
> Nhìn vào biểu đồ động học huấn luyện bên trái: ở **Vòng 1 (`E1`, 640px)**, fine-tuning trọn 80 epoch trong 3.46 giờ giúp `Ball AP@0.5` nhảy gấp **2.6 lần** lên `0.4816`, nhưng từ Epoch 55 đến 80 đường cong hoàn toàn bão hòa phẳng — chạm trần vật lý của độ phân giải 640.
>
> Sang **Vòng 2 (`E2`)**, nhóm giữ nguyên mọi siêu tham số và chỉ nâng duy nhất `imgsz` lên **1280**: kết quả gây ấn tượng mạnh là **ngay tại Epoch 1, E2 (`0.4804`) đã ngang bằng toàn bộ E1 chạy hết 80 epoch**, khẳng định tuyệt đối dự báo từ EDA! Sau **28 epoch** (4.37 giờ, Peak VRAM `6.03 GB`), do giới hạn thời gian báo cáo không đủ chạy nốt 8 tiếng còn lại, nhóm chủ động dừng sạch khi `best_ball.pt` và `best.pt` cùng lập đỉnh mới, bảo toàn `last.pt` để `--resume` sau báo cáo. Con số Ep 28 là **cận dưới** của E2, nhưng đã vượt mục tiêu nên nhóm chốt đi chấm Test."

### SLIDE 09 — KẾT QUẢ HELD-OUT TEST (1 LẦN) VS PAPER TABLE I (65 giây)
> "Đây là kết quả quan trọng nhất của đồ án: đánh giá **duy nhất 1 lần** trên **2,692 ảnh Held-Out Test** thuộc 54 trận độc lập, khóa cứng ngưỡng `conf_ball = 0.20` đã chọn trên Validation — đảm bảo 0% rò rỉ dữ liệu.
>
> Đối chiếu trực tiếp với mô hình mạnh nhất của bài báo gốc — **YOLOv8n ở độ phân giải 1200 chạy 56 epoch với 3.01 triệu tham số** — mô hình **E2 YOLO26n @ 1280** của nhóm dù **nhẹ hơn 20.5% tham số** và mới chạy **28 epoch** vẫn vượt toàn diện trên mọi chỉ số chính: **Ball AP11 đạt `0.6301`** (cao hơn `+0.094`), **Ball COCO mAP đạt `0.2745`** (`+0.038`), **Ball Center Recall 5 pixel đạt `74.67%`** (vượt gần 4 điểm phần trăm, và lên **`78.37%`** ở bán kính 10 pixel), đồng thời **Person COCO mAP đạt `0.7123`** ở tốc độ gần **33.5 FPS**.
>
> Quan trọng không kém, chênh lệch giữa Validation và Test chỉ là `-0.0076` AP@0.5 và cả 5 giải đấu lớn đều ổn định quanh `0.615–0.672`, khẳng định mô hình tổng quát hóa rất tốt, không bị overfit."

### SLIDE 10 — DEMO TRỰC QUAN: TRƯỚC (`E0`) VS SAU (`E2 FINAL`) (55 giây)
> "Để trực quan hóa bước nhảy từ Baseline E0 sang mô hình chốt E2, hình ảnh này đối chiếu cùng 4 khung hình thực tế khó nhất:
>
> Ở ca đầu tiên, khung hình live Full HD bóng rất nhỏ, E0 bỏ sót bóng và chỉ bắt được 8 người, còn E2 bắt trúng bóng với độ tin cậy 0.67 và đủ 16 cầu thủ. Ở ca thứ hai, bóng nằm dính ngay dưới chân cầu thủ, E0 hoàn toàn bỏ sót, còn E2 tách sạch cả người lẫn bóng nhờ độ phân giải 1280 và tắt `agnostic_nms`. Ở ca thứ ba — bóng bay nhanh kéo vệt *motion-blur* và thủ môn đổ người ngang — E0 sót cả hai, trong khi E2 nhận diện chính xác quả bóng nhòe ở mức 0.73 cùng toàn bộ 19 người. Và ở ca cuối không có bóng, E0 báo nhầm chấm phạt đền trắng là bóng, còn E2 sạch tuyệt đối."

### SLIDE 11 — PHÂN TÍCH LỖI THEO 7 LÁT CẮT (`E0 → E1 → E2`) (50 giây)
> "Đi sâu hơn vào phân tích lỗi theo 7 trục lát cắt trên tập Validation bằng `image_tags.csv`: có thể thấy bước nhảy từ E1 sang E2 mang lại lợi ích đồng đều trên toàn bộ các nhóm khó. Ảnh Full HD 1080p bật từ `51.4%` lên **`71.3%`**, gần bắt kịp 720p; các quả bóng siêu nhỏ dưới 16 pixel đạt tới **`75–76%` Recall** với độ chính xác trên `92%`.
>
> Tuy nhiên, bảng phân rã cũng chỉ thẳng điểm nghẽn số 1 còn tồn tại: nhóm **bóng chồng lấn nặng với cầu thủ (`IoA ≥ 0.5`)** dù đã tăng **18.6 lần** so với E0 — từ `3.2%` lên `59.3%` — nhưng vẫn đóng góp đúng **51% tổng số lỗi bỏ sót (`293/574` FN)** của mô hình. Đây chính là mục tiêu rõ ràng cho vòng tối ưu tiếp theo."

### SLIDE 12 — ERROR GALLERY TRỰC QUAN & HẠN CHẾ HIỆN TẠI (50 giây)
> "Khi soi trực quan Error Gallery có ô phóng to 4 lần, nhóm phân tách được 4 nguyên nhân lỗi thực chất thay vì phỏng đoán:
>
> Thứ nhất, **Hình (a)** giải thích vì sao nhóm bóng lớn `large` có Recall `r=5px` thấp hơn bóng nhỏ: thực tế E2 đã bắt rất khít quả bóng nhòe với `IoU > 0.70`, nhưng vì hộp nhãn rộng nên lệch tâm hơn 5 pixel bị đánh trượt. Thứ hai, **Hình (b) và (c)** là lỗi báo nhầm thật — mô hình đôi khi nhầm găng tay trắng của thủ môn hoặc bàn tay mờ sát mặt cỏ thành quả bóng. Thứ ba, **Hình (d)** cho thấy có những khung `0-ball` thực chất bị sinh viên gắn nhãn bỏ sót quả bóng thật, còn E2 lại phát hiện đúng.
>
> Về hạn chế, nhóm nhìn nhận thẳng thắn: E2 mới chạy 28/80 epoch, mới suy luận đơn khung hình nên chưa dùng quỹ đạo thời gian để lọc lỗi nhất thời, và lớp `person` hiện vẫn gộp chung cầu thủ, thủ môn, trọng tài."

### SLIDE 13 — KẾT LUẬN & LỘ TRÌNH MỞ RỘNG (40 giây)
> "Tóm lại, Nhóm 8 đã hoàn thiện trọn vẹn quy trình Học sâu từ kiểm toán dữ liệu không leakage, thiết kế hạ tầng huấn luyện chống crash trên GPU 8 GB, cho đến đánh giá minh bạch trên tập Test 1 lần duy nhất. Mô hình chốt **E2 YOLO26n @ 1280** đạt **Ball AP11 `0.6301`**, **Recall tâm 5 pixel `74.67%`**, vượt mốc **YOLOv8n @ 1200** của bài báo gốc trong khi nhẹ hơn **20.5% tham số** và chạy gần **33.5 FPS**.
>
> Trong giai đoạn tiếp theo, nhóm sẽ chạy `--resume` nốt E2 lên 80 epoch, thử nghiệm augmentation nhẹ cho bóng dính người, xuất sang TensorRT/FastAPI và tích hợp **ByteTrack kết hợp Kalman Filter** cho chuỗi video để lọc triệt để lỗi báo nhầm đơn khung như găng tay thủ môn và mở rộng sang phân tích chiến thuật sân 2D.
>
> Phần trình bày của Nhóm 8 đến đây là kết thúc. Em xin cảm ơn thầy/cô và các bạn đã lắng nghe, và rất mong nhận được góp ý cũng như câu hỏi phản biện ạ!"
