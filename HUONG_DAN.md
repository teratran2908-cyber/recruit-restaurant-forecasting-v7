# Hướng dẫn sử dụng: Trợ lý nhập hàng và xếp ca

## 0. Đọc trước
- App **tua lại kỳ test trong quá khứ**, không dự báo cho ngày hôm nay.
- Số liệu có sẵn trong `outputs_demo/` là **dữ liệu mô phỏng**, chạy ở chế độ nhanh. Không đưa vào báo cáo.
  Muốn có số thật, làm theo mục 3.
- Ô "Hỏi bằng câu chữ" hiểu câu hỏi bằng **luật từ khóa**, không phải mô hình NLP hay LLM.
  Khi viết báo cáo hoặc thuyết trình, hãy mô tả đúng như vậy.

## 1. Chạy app trên máy
Cần Python 3.10 trở lên. Mở terminal tại thư mục dự án:

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Trình duyệt mở tại http://localhost:8501.

## 2. Cách dùng
Thanh bên trái: chọn **quán**, **ngày**, và chỉnh **giá bán, giá vốn**.

| Tab | Dùng để |
|---|---|
| Việc cần làm | Khách dự báo, số suất nên nhập, số người xếp trước. Bật công tắc buổi sáng để xem số người gọi thêm |
| Hỏi bằng câu chữ | Hỏi tiếng Việt, xem mẫu bên dưới |
| Tự quyết định | Tự chọn số suất, rồi bấm xem khách thật để so với mô hình |
| Bảng thành tích | Chênh lệch tiền cộng dồn so với cách nhập theo trung bình cùng thứ |
| Đánh giá mô hình | Các bảng validation, test, chính sách nhập hàng, xếp ca |

Câu hỏi mẫu:
- Ngày mai nên nhập bao nhiêu và xếp mấy người?
- Quán izakaya nào đông nhất thứ Bảy?
- Ngày 20/03 quán nào khó đoán?

Từ khóa nhận được: *khách, đông, vắng* · *nhập, suất, nguyên liệu* · *người, nhân viên, xếp ca* · *rủi ro, khó đoán* ·
*ngày/tháng, thứ Hai … Chủ nhật, ngày mai* · *izakaya, cafe, Italia, Pháp, Nhật, bar* · 6 ký tự cuối của mã quán.
"Ngày mai" nghĩa là ngày kế tiếp ngày đang chọn.

Đổi giá chỉ làm đổi **số suất nên nhập** và các phép tính tiền ở tab Tự quyết định và Bảng thành tích.
Số người xếp ca và các bảng ở tab Đánh giá giữ theo giả định lúc chạy pipeline.

## 3. Chạy với dữ liệu thật
1. Tải thư mục dữ liệu từ Google Drive về, giải nén vào `data/`. Cần các file:
   `air_visit_data.csv`, `air_reserve.csv`, `hpg_reserve.csv`, `store_id_relation.csv`,
   `air_store_info.csv`, `hpg_store_info.csv`, `date_info.csv`, và `quan_thoi_tiet.csv` (thời tiết 45 quán).
2. Cài thư viện cho pipeline và chạy:
```bash
pip install -r requirements-pipeline.txt
python pipeline/run.py --data data
```
   Thời gian tùy máy, có thể lâu. Muốn thử trước thì thêm `--fast` (số kém chính xác hơn).
3. Kết quả nằm trong `outputs_real/`. Chạy lại `streamlit run app.py`, app tự dùng thư mục này.

Nếu bạn đã chạy notebook trên Colab: notebook gốc **không** xuất `app_scenarios.csv` và `app_stores.csv`,
nên hãy dùng `pipeline/run.py` (hoặc chạy `pipeline/recruit_pipeline.py` trên Colab) rồi tải lên app
4 file `app_data.csv`, `app_scenarios.csv`, `app_stores.csv`, `manifest.json`.

## 4. Đưa app lên web (Streamlit Community Cloud)
1. Đăng nhập https://share.streamlit.io bằng GitHub.
2. Chọn tạo app mới: repo `teratran2908-cyber/recruit-restaurant-forecasting-v7`, nhánh `streamlit-v7-notebook`, file `app.py`.
3. Bấm Deploy.

`outputs_real/` bị `.gitignore` chặn để tránh đẩy nhầm kết quả từ dữ liệu thật lên repo công khai.
Trên web, hãy tải 4 file lên bằng nút ở thanh bên; hoặc bỏ dòng đó nếu bạn được phép công bố.

## 5. Dữ liệu mô phỏng được tạo thế nào
`pipeline/simulate_data.py` (seed 2026) sinh đúng tên file và cột. Để hạn chế thiên lệch:
- Bộ sinh không dùng feature hay mô hình của pipeline, và không chỉnh tham số sau khi xem kết quả.
- Ảnh hưởng của thứ, lễ, mưa được bốc ngẫu nhiên theo từng quán, cả tăng lẫn giảm.

Không có bộ mô phỏng nào hoàn toàn không thiên lệch: mô hình nào "thắng" trên dữ liệu này
không nói lên điều gì về dữ liệu thật. Trong lần chạy demo, cách mới còn **kém** cách cũ ở 4/5 phép so sánh
(xem `outputs_demo/19_summary.csv`); mình giữ nguyên, không chỉnh dữ liệu cho đẹp.

## 6. Lỗi thường gặp
| Hiện tượng | Cách xử lý |
|---|---|
| `streamlit` không nhận lệnh | Dùng `python -m streamlit run app.py` |
| Báo "Còn thiếu: …" khi tải file | Tải đủ 4 file cùng lúc |
| `pipeline/run.py` báo không thấy thời tiết | Đặt `quan_thoi_tiet.csv` vào `data/` hoặc thêm `--weather <đường dẫn>` |
| Hết bộ nhớ khi chạy pipeline | Thử `--fast` hoặc chạy trên Colab |
