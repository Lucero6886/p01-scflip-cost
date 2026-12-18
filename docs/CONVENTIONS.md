# CONVENTIONS — Hợp đồng quy ước kỹ thuật (đóng phát hiện F4 của AUDIT)

> Một trang, cố định cho MỌI thí nghiệm/báo cáo/bài báo của repo. Đổi bất kỳ mục
> nào = đổi hệ quy chiếu của mọi con số → phải qua branch + tag mốc mới.
> Chi tiết lý do từng quyết định: `implementation-notes.md` (D1–D12).

## Đại số mã
- Thứ tự chỉ số **TỰ NHIÊN, không bit-reversal**: `x = u · F^{⊗n}`, `F = [[1,0],[1,1]]`, KHÔNG nhân B_N. Khóa bằng golden vector `polar_transform(I₈) == kron(F,F,F)`.
- Frozen bit = 0. Information set liệt kê theo chỉ số tăng dần.
- Construction: **GA (Chung)**, design Eb/N0 = 2.0 dB (mọi mốc); chưa dùng 5G NR sequence — kết quả là *standalone polar*, không phải chuỗi NR.

## Kênh, năng lượng, LLR
- BPSK: bit 0 → +1, bit 1 → −1. AWGN thực, float32.
- **Eb quy trên BIT DỮ LIỆU (K_msg); CRC là overhead**: `σ² = 1/(2·(K_msg/N)·10^{EbN0/10})`. Giá trị neo: σ(2 dB, R=½) = **0.794328**.
- Quy đổi khi so bài dùng R = K_total/N: cộng `10·log₁₀(K_total/K_msg)` dB (≈ +0.09 dB tại N=1024/CRC-8·11; +0.69 dB tại N=128/CRC-11).
- **LLR = 2y/σ²; LLR > 0 ⇒ bit 0**; quyết định `u = (Λ < 0)`.

## Kế toán bit (khi có CRC)
- `K_msg` (bit thật — BER/FER/Eb tính trên đây) + `K_crc` (bậc poly) = `K_total` = số vị trí information set. Khung: `u[info_set] = [msg ‖ crc(msg)]` tăng dần.
- Poly hỗ trợ: CRC-4-ITU 0x13, CRC-8 I.432.1 0x107, CRC-11 NR 0xE21 (gồm hệ số bậc cao nhất; CRC học thuật — không init/xorout/reflection).

## Giải mã
- f mặc định: **exact boxplus** ổn định số; min-sum chỉ là cờ deployment (`--mode minsum`), không thuộc mốc nào.
- SCL: path metric miền LLR `pen(λ,u) = log(1+e^{−(1−2u)λ})`; sort ổn định; hoán vị TOÀN BỘ bộ nhớ trạng thái theo path cha.
- CA-SCL: min-PM trong nhóm pass CRC; all-fail → min-PM toàn cục (np.where — F3 đã sửa).
- Tự kiểm không CRC (selective v2): chọn min `PM(u) = Σᵢ softplus(−(1−2uᵢ)λᵢ)` giữa các quỹ đạo ứng viên tường minh.

## Thống kê & xuất bản
- FER ≡ BLER (một khối = một frame). BER trên bit dữ liệu, không tính CRC.
- **Chỉ công bố điểm có FE ≥ 100**; FER luôn kèm **CI Clopper–Pearson 95%**; BER không kèm CI (lỗi bit tương quan trong frame). Điểm yếu: cột `low_stat=1`, marker rỗng, không nối đường.
- Mọi thống kê trên dataset subsample dùng `sample_weight`.

## Seed & tái lập
- Seed mô phỏng chuẩn **20260724**; mỗi điểm SNR: `default_rng([seed, point_idx])`. Dataset split: 41001/41002/41003 (ba stream độc lập — định nghĩa chống leak); flipset 31001–3; vòng kín CRC-arch 51001; vòng kín v2 71001; huấn luyện 42.
- **Tái lập bit-exact = seed + BATCH** (stream phụ thuộc kích thước lô; batch ghi trong meta.json từng run).
- Mọi run: CSV lưu tăng dần theo điểm + `.meta.json` (cấu hình, seed, batch, phiên bản) + SHA-256 trong summary khi đóng mốc.
- Test split của dataset: PHONG TỎA — mở đúng một lần cho đánh giá headline; vòng lặp thiết kế chỉ dùng train/val; đánh giá end-to-end dùng stream tươi seed riêng.

## Học máy
- NumPy thuần (v1): backprop tự viết + **gradcheck bắt buộc** (dung sai 1e-4 — roundoff sai phân hữu hạn); chuẩn hóa đặc trưng (mu/sd) lưu trong checkpoint; chỉ phép toán INT8-friendly (matmul + ReLU).
- Luôn báo: parameter count, MACs/lần suy diễn, MACs khấu hao theo activation rate, và chi phí always-on tách riêng.

## Hình
- Màu cố định THEO THỰC THỂ xuyên mọi hình (SC xanh dương #2a78d6; SCL2 cam #eb6834; SCL4 vàng #eda100; CA-SCL/DSCF xanh ngọc #1baf7a; CA-SCL8 hồng #e87ba4; oracle tím #4a3aa7; đúng/lỗi = xanh/cam). Một trục y; log cho FER/BER; error bar = CI; marker rỗng = low-stat.
