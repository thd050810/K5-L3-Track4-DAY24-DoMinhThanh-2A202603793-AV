# Báo cáo Day 24 · AV

## Thông tin và kết quả tổng quát

- Họ tên: Do Minh Thanh; MSSV: `2A202603793`.
- Python 3.12.0; NumPy 2.5.5.
- Commit chạy và commit chẩn đoán trước reveal: `9b988de`; fingerprint lời giải: `c6043274bf65`.
- Kết quả: `src/av/results.json`, `src/av/results/A.csv`, `B.csv`, `C.csv`, `runs.csv`.
- Test nhánh AV: 27 passed, 4 skipped. Verifier `--rerun`: 60/60 mục PASS; A, B, C và diagnose tái lập trong dung sai 1e-4.

## A · Lag và độ tươi

**Dự đoán ghi trước:** “Tôi dự đoán lag khoảng 0,10–0,15 giây sẽ cân bằng độ trễ danh định và số đo đến muộn: buffer ngắn bỏ cập nhật, còn quá dài có thể làm tăng độ cũ của dữ liệu.” Kết quả không ủng hộ dự đoán này: lựa chọn tuning là timestamp của phép đo (`stamp`) với lag thêm 0 giây.

Bảng dưới là trung vị của bốn seed trong mỗi split. RMSE tính bằng mét; MOTA/HOTA là tỷ lệ; NIS là NIS/dof. `n_late` là số đo bỏ vì đến muộn.

| Split | Nguồn thời gian | Lag (s) | RMSE vị trí (m) | RMSE vận tốc (m/s) | MOTA | HOTA | NIS/dof | n_late |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tuning | stamp | 0.00 | 0.557 | 0.450 | 0.838 | 0.709 | 1.044 | 0 |
| Tuning | stamp | 0.05 | 0.557 | 0.450 | 0.823 | 0.703 | 1.041 | 0 |
| Tuning | stamp | 0.10 | 0.553 | 0.437 | 0.844 | 0.716 | 0.983 | 0 |
| Tuning | stamp | 0.15 | 0.586 | 0.448 | 0.824 | 0.700 | 0.985 | 0 |
| Tuning | stamp | 0.25 | 0.587 | 0.455 | 0.832 | 0.695 | 0.984 | 0 |
| Tuning | stamp | 0.40 | 0.642 | 0.467 | 0.804 | 0.664 | 0.986 | 0 |
| Tuning | arrival | 0.15 | 0.607 | 0.468 | 0.826 | 0.667 | 1.059 | 0 |
| Eval | stamp | 0.00 | 0.642 | 0.496 | 0.887 | 0.703 | 1.071 | 0 |

Tiêu chí chọn là RMSE vị trí trung bình trên tuning; `stamp, 0.00 s` có RMSE trung bình 0,561 m, thấp hơn các cấu hình còn lại (ví dụ stamp 0,10 s: 0,573 m). Lag thêm có thể khiến dữ liệu được xử lý như cũ hơn. Tại tốc độ ego khoảng 11 m/s, chênh lệch 0,10 s tương ứng `11 × 0,10 = 1,1 m`; 0,15 s tương ứng 1,65 m. Trong lần chạy này, `n_late` bằng 0 ở các cấu hình A, nên lợi ích buffer không thể hiện qua số đo bị bỏ.

## B · Quỹ đạo và quyết định cảnh báo

**Dự đoán ghi trước:** “Tôi dự đoán đa mode giảm FDE ở xe đổi làn vì giữ nhiều giả thuyết đến 6 giây; CV có thể tốt hơn khi chạy thẳng, còn xác suất mode tự gán chưa chắc đã được hiệu chỉnh tốt.” Tuning chọn `multi`, ngưỡng cảnh báo `p* = 0,2`.

Bảng là trung vị qua bốn seed của split. ADE/FDE/minFDE tính bằng mét; miss rate là tỷ lệ FDE@6 s lớn hơn 2 m. minFDE chọn mode có endpoint gần ground truth nhất; Brier-minFDE cộng phạt xác suất của mode tốt nhất.

| Split | Mô hình | ADE (m) | FDE@1s (m) | FDE@3s (m) | FDE@6s (m) | Miss rate | minFDE@6s (m) | Brier-minFDE (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tuning | CV | 1.276 | 0.594 | 1.176 | 2.163 | 0.318 | 2.163 | 2.163 |
| Tuning | CTRV | 2.127 | 0.636 | 1.786 | 4.299 | 0.574 | 4.299 | 4.299 |
| Tuning | Multi | 0.724 | 0.372 | 0.669 | 1.186 | 0.186 | 0.758 | 0.916 |
| Eval | CV | 1.259 | 0.636 | 1.146 | 2.147 | 0.329 | 2.147 | 2.147 |
| Eval | CTRV | 2.183 | 0.698 | 1.825 | 4.437 | 0.567 | 4.437 | 4.437 |
| Eval | Multi | 0.744 | 0.406 | 0.684 | 1.224 | 0.182 | 0.796 | 0.950 |

Trên tuning, chi phí trung bình `4 × bỏ sót + báo giả` thấp nhất tại `p* = 0,2` (2,25); so sánh: p*=0,05: 11,00; 0,1: 3,00; 0,3: 5,00; 0,5: 4,50. Tổng số báo giả trên bốn seed tuning lần lượt là 44, 12, 9, 8, 6. Ngưỡng 0,5 giảm báo giả nhưng chi phí bỏ sót tăng. Trên eval với p*=0,2, ba trong bốn seed có cảnh báo; có một miss và bốn báo giả, tổng chi phí 8 (trung bình 2 mỗi seed).

Đa mode có ADE và miss rate thấp nhất ở cả hai split; CV đứng thứ hai, còn CTRV kém trong các kịch bản này. minFDE của multi thấp hơn FDE của một mode được chọn, vì nó nhìn lại mode tốt nhất sau khi biết quỹ đạo thật. Brier-minFDE cao hơn minFDE (eval 0,950 so với 0,796 m), phản ánh xác suất mode tốt nhất chưa phải 1. Đây là chỉ số tổng hợp của lab, chưa đủ để khẳng định xác suất đã được hiệu chỉnh tốt ngoài các seed này. Cảnh báo chỉ được tính đúng nếu mode có xác suất ít nhất p* dự đoán xe qua vạch làn ego trong 3 giây, TTC dưới 3 giây, và phát trong cửa sổ 3,5 giây trước lúc xâm nhập đến thời điểm xâm nhập.

## C · Chẩn đoán lỗi

**Dự đoán ghi trước:** bias làm innovation lệch kéo dài; latency tạo residual liên hệ với đạo hàm phép đo; dropout tạo khoảng trống timestamp. Dự đoán nhận diện dạng dấu hiệu đúng, nhưng khả năng định thời onset không đồng đều.

Commit chẩn đoán trước reveal: `9b988de`. Diagnose được ghi lúc `2026-12-10 22:17:09 +07:00`; reveal lúc `2026-12-10 22:18:09 +07:00`. Bảng chỉ gồm bốn seed eval sau reveal. NIS là NIS/dof; MOTA là tỷ lệ.

| Lỗi thật | Chẩn đoán | Đúng? | Sai số onset (s) | NIS trước → sau | MOTA trước → sau |
|---|---|---:|---:|---:|---:|
| Camera latency, onset 9.51 s | Camera latency, onset 10.05 s | Có | 0.54 | 1.084 → 1.012 | 0.913 → 0.879 |
| Camera bias, onset 8.30 s | Camera bias, onset 23.75 s | Có | 15.45 | 1.058 → 1.071 | 0.933 → 0.895 |
| LiDAR latency, onset 9.59 s | LiDAR latency, onset 9.60 s | Có | 0.01 | 1.133 → 0.979 | 0.760 → 0.878 |
| LiDAR dropout, onset 11.16 s | LiDAR dropout, onset 11.10 s | Có | 0.06 | 1.050 → 1.068 | 0.861 → 0.809 |

Phân loại đúng 4/4. Tuy nhiên, bias camera có onset sai 15,45 giây: GLR tích lũy innovation về sau nên chốt một thời điểm muộn dù cảm biến và loại lỗi đúng. Sau bù, NIS giảm ở hai lỗi latency nhưng tăng nhẹ ở bias và dropout; MOTA tăng mạnh ở LiDAR latency, giảm ở ba trường hợp kia. Việc nhận diện đúng loại lỗi không bảo đảm bản sửa cải thiện mọi metric.

Với dropout, detector chỉ dựa vào khoảng trống timestamp dài; track có thể coast tối đa 1,5 giây rồi bị prune, còn gating có thể loại phép đo sau khi track đã trôi xa. Vì thế phương pháp khó phân biệt dropout toàn cảm biến với mất detection tự nhiên hoặc dropout từng phần, và không thể tái tạo thông tin đã mất.

## Giới hạn và tái lập

1. Kết quả chỉ áp dụng cho kịch bản mô phỏng FusionNight 2D, tám seed tuning/eval và các ngưỡng của lab; chưa chứng minh hiệu năng trên đường thật.
2. Nhiễu radar mô phỏng là mô hình đơn giản theo khoảng cách với sai số range, bearing và range-rate. Radar thực có multipath, phản xạ tĩnh, clutter tương quan, che khuất và sai số hiệu chuẩn; kết quả hiệu chỉnh ở đây không nên chuyển thẳng sang phần cứng.
3. Dự đoán đa mode giả định đổi làn trơn theo smoothstep và dùng prior/likelihood vận tốc ngang cố định. Hành vi người lái, giao cắt làn bất thường và xác suất mode thay đổi theo ngữ cảnh chưa được mô hình hóa đầy đủ.

Lệnh tái lập từ `src/av/`:

```bash
python3 run_lab.py all --mssv 2A202603793
python3 run_lab.py reveal --mssv 2A202603793
python3 verify.py --mssv 2A202603793 --rerun
```

Test: `27 passed, 4 skipped`. `python3 verify.py --mssv 2A202603793 --rerun` hoàn tất với `60/60 mục PASS`, bao gồm chạy lại A–C và diagnose trong dung sai 1e-4. Không triển khai bonus.
