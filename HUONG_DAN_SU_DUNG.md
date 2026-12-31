# Hướng Dẫn Sử Dụng Ứng Dụng Dự Báo & Tối Ưu Vận Hành Nhà Hàng (Recruit v7)

Tài liệu này hướng dẫn chi tiết cách cài đặt, nạp dữ liệu (từ Google Drive hoặc dữ liệu mô phỏng không thiên lệch), vận hành giao diện **Streamlit**, và triển khai ứng dụng lên **Streamlit Community Cloud**.

---

## 1. Tổng quan hệ thống & Kiến trúc mã nguồn

Ứng dụng chuyển hóa pipeline nghiên cứu trong `upgraded_pipeline_v7.py` thành hệ thống hỗ trợ ra quyết định tương tác theo thời gian thực:

- `app.py`: Giao diện web Streamlit gồm 4 tab chức năng (NLP What-If, Benchmark 42 ngày, Chẩn đoán phân khúc, Kiểm định độ nhạy).
- `upgraded_pipeline_v7.py`: Lõi thuật toán v7 gồm:
  - **Context-Aware Gating Ensemble**: Kết hợp `HistGradientBoosting` (L2 & L1), `Ridge` và `Same-DOW Naive` qua mạng Softmax Gating.
  - **ACQR (Adaptive Conformalized Quantile Regression)**: Tạo khoảng dự báo 80% tự thích nghi khi biến động thị trường thay đổi.
  - **ER-DRO Newsvendor**: Tối ưu lượng nhập nguyên liệu tươi sống, bảo vệ rủi ro đuôi vào dịp lễ ít mẫu.
  - **Two-Stage CVaR Staffing**: Xếp ca cố định tối hôm trước và tính phương án gọi nhân viên khẩn cấp buổi sáng.
- `data_loader.py`: Nạp dữ liệu Recruit thật (CSV) hoặc sinh dữ liệu mô phỏng không thiên lệch (phân tầng đều 9 loại hình quán, giữ tỷ lệ quán vãng lai `res_adv = 0`, không rò rỉ dữ liệu tương lai).
- `nlp_intent.py`: Bộ phân tích ý định ngôn ngữ tự nhiên (Tiếng Việt & Tiếng Anh), chuyển câu truy vấn quản lý thành tham số kịch bản có cấu trúc.

---

## 2. Yêu cầu môi trường & Cài đặt (Chạy Local)

### Bước 1: Tải mã nguồn từ GitHub
```bash
git clone https://github.com/teratran2908-cyber/recruit-restaurant-forecasting.git
cd recruit-restaurant-forecasting
```

### Bước 2: Tạo môi trường ảo và cài thư viện
Yêu cầu **Python 3.10 – 3.12**.
```bash
python -m venv .venv
# Trên Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Trên macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Bước 3: Khởi chạy ứng dụng Streamlit
```bash
streamlit run app.py
```
Trình duyệt sẽ tự mở tại địa chỉ `http://localhost:8501`.

---

## 3. Hướng dẫn sử dụng Dữ liệu

### Cách A: Dùng dữ liệu Recruit thật từ Google Drive
1. Truy cập link Google Drive dữ liệu của dự án và tải về ít nhất 4 file cốt lõi:
   - `air_visit_data.csv`
   - `air_store_info.csv`
   - `air_reserve.csv`
   - `date_info.csv`
2. Chọn một trong hai cách nạp:
   - **Cách 1 (Khuyên dùng khi chạy local)**: Tạo thư mục `data/` nằm cùng cấp với `app.py` và chép 4 file CSV vào đó. Ứng dụng sẽ tự động nhận diện.
   - **Cách 2 (Upload trực tiếp)**: Ở thanh bên trái (**Sidebar**), chọn **"Dữ liệu Recruit thật (CSV)"** và upload lần lượt 4 file CSV.
3. Có thể chỉnh **Số lượng quán lấy mẫu phân tầng** (mặc định 45 quán) để chạy nhanh hoặc mở rộng quy mô.

### Cách B: Dùng bộ mô phỏng không thiên lệch (Unbiased Synthetic Simulator)
Nếu chưa có sẵn file CSV (ví dụ khi demo nhanh hoặc deploy online):
1. Ở **Sidebar**, chọn **"Mô phỏng không thiên lệch (Unbiased Simulator)"**.
2. Bạn có thể tự thay đổi **Random Seed**, **Số nhà hàng mô phỏng**, **Số ngày lịch sử** và **Tỷ lệ quán vãng lai** để kiểm chứng kết quả không bị lệ thuộc vào một hạt giống ngẫu nhiên cố định.

---

## 4. Hướng dẫn sử dụng 4 Tab chức năng

### Tab 1: 🎯 Trợ lý Quyết định (NLP & What-If)
- Nhập câu mô tả tình huống bằng tiếng Việt hoặc tiếng Anh (ví dụ: *"Cuối tuần mưa lớn ở quán Izakaya, đặt bàn tăng mạnh, cần an toàn tránh thiếu"*), hoặc bấm các nút kịch bản mẫu.
- Hệ thống sẽ tự động bóc tách thành **Intent có cấu trúc** (loại hình quán, ngày lễ/cuối tuần, lượng mưa, hệ số đặt bàn, mức ưu tiên rủi ro).
- Bạn có thể tinh chỉnh thêm các thanh trượt và xem ngay:
  - Dự báo lượng khách & Khoảng bất định **ACQR 80%**.
  - **Trọng số Context-Aware Gating** (xem mô hình đang dồn trọng số cho GBDT, Ridge hay Naive).
  - **Lượng nhập món tươi tối ưu ER-DRO** và **Số ca nhân viên tối ưu (x cố định + r gọi sáng)**.

### Tab 2: 📊 Benchmark 42 ngày Out-of-Sample
- Hiển thị các chỉ số đối chứng nghiêm ngặt trên 42 ngày cuối cùng: `RMSLE`, độ phủ `ACQR 80%`, tổng chi phí lệch tồn kho (Triệu VND) và tổng chi phí nhân sự (Triệu VND) so với `Same-DOW Naive`, `P50` và `ER-SAA (v6)`.
- Biểu đồ độ phủ theo từng ngày minh họa khả năng tự điều chỉnh ngưỡng của thuật toán ACI sau các ngày biến động mạnh.

### Tab 3: 🔍 Chẩn đoán theo Quán & Phân khúc
- Bảng tổng hợp sai số và độ phủ theo **Loại hình quán (`air_genre_name`)** và **Chế độ ngày (Ngày thường / Cuối tuần / Ngày lễ)** để đảm bảo mô hình không thiên lệch ở một nhóm quán cụ thể.
- Chọn từng mã quán (`air_store_id`) để xem biểu đồ chuỗi thời gian 42 ngày kèm dải bất định ACQR.

### Tab 4: ⚙️ Dữ liệu & Kiểm định độ nhạy
- Kiểm tra phân bố loại hình quán và các nguyên tắc chống thiên lệch dữ liệu.
- Chạy **Phân tích độ nhạy Food Cost (25% / 35% / 45%)** để kiểm chứng chiến lược **ER-DRO v7** vẫn giữ được lợi thế chi phí dưới nhiều giả định giá vốn khác nhau.

---

## 5. Hướng dẫn Deploy miễn phí lên Streamlit Community Cloud

1. Đẩy toàn bộ code lên GitHub (không cần đẩy các file CSV nặng vì đã có bộ mô phỏng không thiên lệch).
2. Truy cập [https://share.streamlit.io](https://share.streamlit.io) và đăng nhập bằng tài khoản GitHub.
3. Chọn **New app** → Chọn repository của bạn → Branch `main` → Main file path: `app.py`.
4. Nhấn **Deploy!** — ứng dụng sẽ có đường dẫn công khai để mở trực tiếp khi thuyết trình hoặc bảo vệ đồ án.
