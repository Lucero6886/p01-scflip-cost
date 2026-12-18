# EXP-024 — PHỤ LỤC ĐỀ CƯƠNG (01/12/2026): α khớp SNR tại điểm thiết kế của hai mã (512,256) và (1024,256)

Viết SAU khi các phần P1–P6 đã chạy và bản thảo v7.4 đã dựng, và TRƯỚC khi chạy lượt giải mã nêu ở mục 3.
Đề cương gốc: `PROTOCOL_EXP024_20261201.md` (sha256 0c6d6d2e34bdbbaa150c212194149d441ddee87b806c1c64a89ab15e73e7b2bb).

## 1. Vì sao có phụ lục này

Câu kết luận của v7.4 nói về "một hằng số khớp với SNR đang chạy, tại điểm thiết kế của bốn mã". Khi rà lại câu đó,
thấy với hai mã (512,256) và (1024,256) phép so trong EXP-021 dùng α gộp (0,5), và CHƯA có tệp nào cho biết α tối ưu
kiểm định tại riêng SNR thiết kế của hai mã ấy. Với (1024,512) và (1024,768) thì đã có.

## 2. Bước chỉ dùng dữ liệu kiểm định (đã chạy trước khi viết phụ lục này; không chạm luồng thử)

`python scripts/alpha_validation_by_snr.py --tag 20261201 --N 512 --K 256` và `--N 1024 --K 256`
(sinh lại đúng tập kiểm định của `extra_config_train.py`, hạt giống [51002, N, K, i]; tiêu chí như EXP-021:
trung bình độ phủ lỗi đầu @1, 2, 4, 8 trên khung lỗi kiểm định đã qua cổng). Kết quả:

- (512,256): 0,7 / 0,5 / 0,4 tại 1,5 / 2,0 / 2,5 dB; α gộp 0,5. Tại SNR thiết kế (2,0 dB) α tối ưu = α gộp.
  → phép so đã có trong EXP-021 chính là phép so với α khớp SNR; KHÔNG chạy thêm gì.
- (1024,256): 0,5 / 0,4 / 0,4 tại 1,0 / 1,5 / 2,0 dB; α gộp 0,5. Tại SNR thiết kế (1,5 dB) α tối ưu là 0,4
  (tiêu chí 0,859 so với 0,858 của 0,5, trên 211 khung: gần như hoà). → α khớp SNR KHÁC α gộp; cần một lượt thử.

## 3. Lượt thử duy nhất (CHƯA chạy lúc viết)

`python scripts/regime_study.py --N 1024 --K 256 --snr 1.5 --frames 100000 --idx 1 --tag 20261201_a04 --alpha 0.4`

Cùng 100 000 khung của luồng thử [91001, 1024, 256, 1] như EXP-021; cùng cổng, cùng bộ xếp hạng; chỉ đổi α của luật
DSCF từ 0,5 sang 0,4. Tệp mới: `results/regime_study/N1024_K256_20261201_a04{.csv,_pairs.csv,.meta.json}`.
Phép kiểm: số lỗi của bộ xếp hạng (nn2) và của luật α = 0,3 phải trùng từng số với lượt EXP-021.

## 4. Đại lượng đọc và cách dùng, nêu trước

Đọc MỘT đại lượng: hiệu tương đối số lỗi của bộ xếp hạng so với luật DSCF α = 0,4 tại T = 4 (McNemar chính xác).
Dù ra thế nào, con số đó THAY con số so với α gộp trong khoảng "… below … above" của câu kết luận, và được nêu trong
đoạn "Other codes". Không chọn giữa 0,4 và 0,5 theo kết quả thử: 0,4 được chọn ở mục 2, trước khi chạy.

## 5. Giới hạn

Đây là phép kiểm thêm sau khi nhìn kết quả chính (hậu nghiệm); luồng 91001 của mã này đã được dùng ở EXP-021 và
EXP-023. Chỉ một điểm SNR, một mã. α tối ưu tại 1,5 dB dựa trên 211 khung lỗi kiểm định và gần như hoà với 0,5.
