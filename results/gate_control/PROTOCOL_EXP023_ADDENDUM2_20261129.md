# EXP-023 — phụ lục đề cương số 2: ngưỡng cổng theo SNR (viết trước khi phân tích các luồng xác nhận, 29/11/2026)

Thời điểm viết: sau khi có phân tích giai đoạn 1 (luồng 91001 của (1024, 512) — luồng thăm dò), TRƯỚC khi chạy
lệnh phân tích trên bất kỳ luồng nào khác (93001 của (1024, 512); các luồng của (512, 256), (1024, 768), (1024, 256)).
Các lượt giải mã của những luồng đó đang chạy hoặc đã lưu, nhưng chưa có kết cục nào được đọc.

**Quan sát thăm dò dẫn tới phụ lục này** (luồng 91001, đường cong vận hành): tại 3,0 dB, nới ngưỡng của cổng H\* để
tỉ lệ kích hoạt tăng gấp đôi làm số khung lỗi giảm từ 154 xuống 141, trong khi C_f chỉ tăng 0,04 lượt SC. Tức ngưỡng
đặt theo quy tắc "giữ 99 % khung lỗi của tập kiểm định GỘP" kích hoạt quá ít ở SNR cao, vì tập gộp chủ yếu là khung
SNR thấp. Đây là quan sát nhìn sau trên luồng thử, nên không được dùng làm kết quả; phải thử một quy tắc nêu trước
trên các luồng chưa nhìn.

**Quy tắc nêu trước.** Ngưỡng theo SNR θ(SNR): tại mỗi điểm SNR, ngưỡng có tỉ lệ kích hoạt nhỏ nhất còn giữ ít nhất
99 % khung lỗi của tập kiểm định TẠI SNR ĐÓ (ba điểm đầu: tập kiểm định của điểm đó; điểm thứ tư: luồng kiểm định
riêng 120 000 khung). Không dùng luồng thử nào. Bộ giải mã vốn đã cần biết SNR để tra α, nên thêm một bảng ngưỡng
không thêm đầu vào.

**Thiết kế thêm:** D0s = (H\*, θ theo SNR, α theo SNR) — thiết kế chính của phụ lục; D1s = (G7, ngưỡng theo SNR,
α theo SNR) — báo kèm. α vẫn là bảng α theo SNR đã chọn ở ngưỡng thiết kế gộp.

**Điểm cuối** (hai điểm SNR cao nhất của mỗi mã, T = 4; luồng 93001 là xác nhận cho (1024, 512); luồng 91001 của
(1024, 512) chỉ là thăm dò):
1. không-kém so với SCL-2 trên cùng khung, biên RR < 1,10, p một phía; 
2. hơn SCL-2: McNemar chính xác hai phía;
3. C_f và tỉ số so với SCL-2;
4. so với D0 (cùng cổng, ngưỡng gộp): số khung lỗi và C_f.
Hiệu chỉnh Holm riêng cho họ này: hai SNR × (không-kém, hơn) của D0s trong từng mã.
Vì khung nằm ngoài hợp kích hoạt thiết kế chỉ được giải lại tới T = 4, phụ lục này không có số T = 8.
Nếu ngưỡng theo SNR đòi tỉ lệ kích hoạt vượt tập phủ đã lưu thì ghi "không tính được", không chạy lại để cứu.
