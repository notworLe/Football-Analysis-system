Việc nên làm: 4 bước, theo thứ tự

1. Thử inference tweaks trên Val (không train lại)
Thử imgsz 1408/1536, TTA (augment=True) và SAHI cho ảnh 1080p, dùng chính epoch50.pt.

Why: tốn vài giờ, không cần GPU lâu, và có thể cho gain tương đương một run train 8 giờ. Nếu có gain thì bạn có thêm một điểm cải thiện gần như miễn phí.

2. Chốt model và chạy Test đúng 1 lần
Chọn epoch50.pt hoặc best.pt (chênh nhau 0.0003 là noise, chọn một cái rồi khóa). Dùng cấu hình inference tốt nhất từ bước 1, rồi chạy test_eval một lần.

Why: test_eval/ của bạn hiện vẫn là Ep 28 cũ, nên báo cáo chưa có số cuối của model tốt nhất. Chạy Test sau bước 1 để chỉ tốn đúng một lần, giữ nguyên quy tắc 0% leakage.

3. Làm tracking/Kalman cho video (Task 2)
Dùng ByteTrack hoặc Kalman cho ball, kèm interpolation khi mất bóng 1–5 frame.

Why: gần một nửa FN là bóng bị che (heavy_or_inside_person) và FP chủ yếu là găng tay hoặc bàn tay xuất hiện đơn khung. Cả hai loại lỗi này single-frame detector không thể sửa, nhưng temporal context thì sửa được. Đây cũng là hướng ứng dụng thực tế mà bạn đang theo, và demo video trông thuyết phục hơn nhiều so với tăng thêm 1 điểm AP.

4. Audit label trên train (làm song song nếu rảnh)
Chạy model trên train, xem các ca conf > 0.6 mà mâu thuẫn với GT, rồi sửa nhãn.

Why: rẻ, và nếu label noise là nguyên nhân thì nó nâng trần cho mọi lần train sau.
Việc nên bỏ (ít nhất là lúc này)
Bỏ	Why
Train E3 (P2) full	Bóng < 8 px chỉ còn 2.5%, P2 không giải quyết được bóng bị che. Tốn nhiều compute ở 1280.
model.tune()	Mỗi run 8 giờ, chênh lệch nhỏ hơn noise của val (2,205 ball, sai số Recall ≈ ±0.9%).
RT-DETR / RF-DETR	Nặng, khó train trên 8 GB, vật nhỏ không phải điểm mạnh.
Train thêm epoch	Đã bão hòa từ Ep 60–65, val/box_loss còn nhích lên.
Nếu còn thời gian GPU sau 4 bước

Chạy E5 pilot (scale=0.25, mosaic=0.5, thêm MotionBlur), 20 epoch. Đây là thí nghiệm train có xác suất cho gain cao nhất, vì nó nhắm đúng hai failure mode thật là bóng bị co nhỏ và motion blur. Nếu pilot không hơn E2 rõ rệt thì dừng.

Phản biện nhỏ

Bạn đang vượt paper (Ball AP11 0.63 so với 0.536), nên báo cáo Task 1 đã đủ mạnh. Nếu tiếp tục chỉ tối ưu AP single-frame, bạn sẽ đổi nhiều giờ GPU lấy vài điểm, trong khi chuyển sang tracking mới là bước làm cho hệ thống dùng được thật.