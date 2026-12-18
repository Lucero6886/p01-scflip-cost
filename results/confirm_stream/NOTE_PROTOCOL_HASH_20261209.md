# EXP-027 — ghi chú về băm của đề cương (09/12/2026)

Đề cương `PROTOCOL_EXP027_20261209.md` được băm HAI lần trong cùng buổi, đều TRƯỚC khi sinh bất kỳ khung nào của luồng 95001.

- Bản băm đầu (SHA-256 bắt đầu bằng `99286b29`; giá trị đầy đủ không được lưu lại) ghi nhầm một con số ở phần "Dự đoán ghi
  trước": tỉ lệ ba hạng lỗi không phụ thuộc luật tại 1,5 dB ghi 50 %, trong khi giá trị của luồng 91001 in trong bản thảo v7.8
  là 79,9 %. Chỉ con số dự đoán này được sửa (thành 80 %); điểm cuối, phép kiểm, quy tắc kết luận và cấu hình khoá không đổi.
- Bản hiệu lực: SHA-256 `91d6c0be38acd001e63a97af91f24cca0896bf301ddd8be87212015954a3691f`, ghi trong
  `PROTOCOL_EXP027_20261209.sha256` và trong `analysis_20261209.json`.

Thứ tự thời gian theo dấu giờ của tệp trong bản sao của trợ lý (UTC): đề cương và tệp băm 10:43; băm của script 10:44; tệp khung
đầu tiên (1,5 dB) 10:45; tệp phân tích 10:53.

Một dự đoán ghi trước KHÔNG đúng: tại 3,0 dB, cùng số lượt thử, đề cương dự đoán bộ xếp hạng và D_s không khác nhau có ý nghĩa;
trên luồng 95001 bộ xếp hạng có 168 lỗi so với 161 (7 khung chỉ bộ xếp hạng sai, 0 khung chỉ D_s sai; p = 0,016, sau Holm 0,031).
Kết cục theo quy tắc nêu trước vẫn là K1.
