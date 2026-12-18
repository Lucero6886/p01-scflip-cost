# EXP-023 — phụ lục đề cương: thêm hai mã (viết trước khi chạy hai mã này, 29/11/2026)

Viết sau khi giai đoạn 1 (luồng 91001 của (1024, 512)) đã có kết quả, và TRƯỚC khi huấn luyện cổng hay giải mã
bất kỳ khung nào của hai mã dưới đây cho EXP-023. Lý do thêm: máy còn thời gian, và giới hạn "một mã" là điểm yếu
đã nêu của EXP-022. Đề cương chính ghi "không làm mã thứ ba và thứ tư" — đây là một chỗ LỆCH ĐỀ CƯƠNG có khai báo;
mọi kết quả của hai mã này được báo đủ, kể cả bất lợi.

| Giai đoạn | Mã | Điểm thiết kế GA | Luồng thử (của EXP-021) | Số khung tại bốn điểm SNR |
|---|---|---|---|---|
| 4 | (1024, 768) | 3,0 dB | [91001, 1024, 768, idx] | 2,5 / 3,0 / 3,5 / 4,0 dB: 30 000 / 100 000 / 150 000 / 300 000 |
| 5 | (1024, 256) | 1,5 dB | [91001, 1024, 256, idx] | 1,0 / 1,5 / 2,0 / 2,5 dB: 30 000 / 100 000 / 150 000 / 300 000 |

Mọi thứ khác như Q3 của đề cương chính, phát biểu lại cho mã bất kỳ:

- Bốn điểm SNR của một mã = điểm thiết kế − 0,5; +0; +0,5; +1,0 dB. Huấn luyện và kiểm định tại ba điểm đầu
  (hạt giống 51001 và 51002, như EXP-021); luồng kiểm định riêng tại điểm thứ tư: [51002, N, K, 3], 120 000 khung.
- Cổng G12 = cổng của EXP-021 cho mã đó; G7, G5, G3 và bảy cổng H_j lập lại theo cùng công thức; H\* chọn trên
  kiểm định của mã đó; α theo SNR chọn trên kiểm định của mã đó.
- Điểm cuối chính: tại HAI điểm SNR cao nhất của mã, T = 4 — (Q1) H\* đặt lại ngưỡng về cùng C_f với G7, McNemar,
  Holm trên bốn SNR; (Q2) không-kém so với SCL-2 trên cùng khung cho D1 = (G7, α theo SNR) và D0 = (H\*, α theo SNR),
  biên RR < 1,10, p một phía, Holm trên bốn phép thử của mã đó, mức 2,5 %; kèm tỉ số C_f.
- SCL-2 chỉ chạy tại hai điểm SNR cao nhất của mỗi mã (không chạy tại điểm thiết kế — khác (1024, 512) và (512, 256)).
- Kiểm tái lập: số khung SC sai và tỉ lệ kích hoạt của G12 phải trùng tệp CSV của EXP-021 cho mã đó.
