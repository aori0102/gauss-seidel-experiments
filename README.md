# Khảo sát mức độ chéo trội và hội tụ Gauss–Seidel

Chương trình chỉ khảo sát ma trận đặc, tập trung vào hai câu hỏi:

1. Mức độ chéo trội ảnh hưởng thế nào đến tốc độ hội tụ?
2. Khi q >= 1, Gauss–Seidel hội tụ trong trường hợp nào?

## Chạy chương trình

Từ thư mục BTL, chạy không argument:

```powershell
.\.venv\Scripts\python.exe .\src\program.py
```

Chương trình tự chạy tuần tự:

1. Mọi q đã cấu hình → `output/q-variants`.
2. Chạy lại các q >= 1 → `output/non-diag-dominance`.
3. Đọc lại hai bộ, đối chiếu các trường hợp trùng nhau → `output/final`.

Đường dẫn được tính theo thư mục dự án. Chạy lại cập nhật các file kết quả. Thay cấu hình ở `src/prepare.py`: `DEFAULT_SIZES`, `DEFAULT_Q_VALUES`, `DEFAULT_SEEDS`; ngưỡng dừng và giới hạn vòng ở `src/program.py`: `DEFAULT_TOL`, `DEFAULT_MAX_ITERATION`. `DEFAULT_VERBOSE` bật log từng trường hợp. Không còn cấu hình độ thưa.

Mặc định n thuộc {3,7,24,50,100}, 20 seed từ 42 đến 61, q thuộc {0.1,0.3,0.5,0.7,0.9,0.95,0.99,1,1.05,1.2,1.8}. Bộ đầu có 1.100 trường hợp; bộ sau có 400. Tổng 1.500 lượt thực thi, 1.100 trường hợp duy nhất. Các mẫu q >= 1 trùng nhau được kiểm tra và chỉ đếm một lần trong thống kê chung.

## Phương pháp

Với mỗi (n, seed), sinh ma trận nền bằng `default_rng(seed).uniform(-1,1,(n,n))`. Giữ nguyên các hệ số ngoài đường chéo khi thay q, chỉ đặt:

```text
a_ii = sum(j != i, abs(a_ij)) / q
q_actual = max_i(sum(j != i, abs(a_ij)) / abs(a_ii))
x_exact = ones(n); b = A @ x_exact; x0 = zeros(n)
```

Trong cách sinh này, q < 1 là chéo trội nghiêm ngặt trên mọi hàng; q = 1 là chéo trội không nghiêm ngặt; q > 1 là không chéo trội. Ma trận không bị ép đối xứng.

GS cập nhật hàng 0 đến n-1, dùng ngay giá trị mới tại j < i. Dừng khi `||b-Ax||_inf / max(1,||b||_inf) <= 1e-8` hoặc hết 10.000 vòng. Nghiệm đúng chỉ dùng đo sai số, không tham gia điều kiện dừng. Lịch sử ghi từ vòng 0; NaN biểu thị phép tính không hữu hạn.

Với A = D + L + U, tính `B_GS = solve(D+L,-U)` và `rho = max(abs(eigvals(B_GS)))`. Chéo trội nghiêm ngặt là điều kiện đủ. Điều kiện cần và đủ để GS hội tụ với mọi nghiệm khởi đầu là rho < 1; q >= 1 không tự suy ra phân kỳ. `max_iterations` chỉ có nghĩa hết ngân sách, `numerical_error` là lỗi số học. Kết luận thực nghiệm áp dụng cho cách sinh ma trận và tiêu chuẩn dừng này.

## Kết quả cho báo cáo

Mỗi bộ dữ liệu giữ `results.csv`, `summary.csv`, `convergence_history.csv`, `config.json` và ba hình chi tiết. Không có cột hoặc hình so sánh độ thưa.

`output/final` có bốn hình PNG 300 dpi:

- `01_q_vs_iterations.png`: chỉ q < 1; so sánh số vòng trung vị và khoảng tứ phân vị theo n, kèm tỷ lệ đạt ngưỡng. Số vòng chỉ tổng hợp các lần đạt ngưỡng.
- `02_error_vs_iterations.png`: cùng phần ngoài đường chéo, kích thước nhỏ nhất và seed đầu tiên trong cấu hình, không chọn theo kết quả. Chọn các q gần {0.1,0.9,1.2,1.8}. Sai số hiển thị trong [1e-12,10]; tam giác đánh dấu lần vượt ngưỡng trên, giữ nguyên CSV.
- `03_non_diag_dominance.png`: q >= 1; trung vị/khoảng tứ phân vị rho và tỷ lệ đạt ngưỡng theo n, có đường rho = 1. Trung vị rho < 1 không bảo đảm mọi seed có rho < 1.

- `04_strict_spectral_radius.png`: q < 1; trung vị/khoảng tứ phân vị rho ở ô trái, cực đại qua mọi seed của từng nhóm (n,q) ở ô phải. Cả hai có đường rho = 1. Không lọc theo trạng thái dừng; cực đại giúp kiểm tra mọi trường hợp thay vì suy từ trung vị.

Các bảng gọn:

- `strict_spectral_summary.csv`: min/trung vị/tứ phân vị/max rho, số trường hợp có rho < 1 và rho >= 1 theo từng (n,q) trong miền q < 1.
- `q_summary.csv`: thống kê theo từng n và q (55 dòng mặc định).
- `convergence_by_regime.csv`: thống kê q < 1, q = 1, q > 1 theo n (15 dòng).
- `non_diagonal_examples.csv`: tối đa bốn ví dụ đạt/không đạt ngưỡng, tách q > 1 và q = 1. Chọn trường hợp đầu tiên theo n, seed, q trong mỗi nhóm; toàn bộ trường hợp vẫn có ở dữ liệu gốc.
- `spectral_vs_outcome.csv`: đối chiếu trạng thái dừng với rho < 1, rho gần 1, rho > 1; vùng gần 1 dùng sai khác không quá 1e-10 để lưu ý sai số làm tròn.
- `provenance.json`: đường dẫn nguồn tương đối từ `output/final`, số trường hợp và quy tắc chọn hình.
- `HUONG-DAN.txt`: cách đọc và giới hạn diễn giải.

Chỉ vẽ lại bộ cuối từ dữ liệu đã lưu (chạy từ thư mục src):

```python
from pathlib import Path
from report import build_report_bundle

build_report_bundle(Path('../output/q-variants'),
                    Path('../output/non-diag-dominance'),
                    Path('../output/final'))
```

## Mã nguồn và kiểm tra

| File | Trách nhiệm |
| --- | --- |
| `src/prepare.py` | Sinh hệ theo n, seed và q, tính chỉ số chéo trội. |
| `src/solve.py` | Bộ giải GS, chuẩn vô cùng, ma trận lặp và bán kính phổ. |
| `src/visualization.py` | Thống kê theo n/q và vẽ hình chi tiết. |
| `src/report.py` | Đối chiếu hai bộ, tạo bốn hình cuối và bảng gọn. |
| `src/program.py` | Nối toàn bộ pipeline, ghi dữ liệu và cấu hình. |
| `src/utils.py` | Kiểu kết quả và kiểm tra đầu vào. |
| `src/test_program.py`, `src/test_report.py` | Kiểm tra số học, dữ liệu, thứ tự pipeline và tổng hợp. |

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s src -p "test_*.py"
```
