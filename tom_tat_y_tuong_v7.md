# Báo cáo chuyên sâu: Nâng cấp Mảng Dự báo Bất định và Tối ưu Ngẫu nhiên (v7)

Tài liệu này trình bày chi tiết thiết kế nâng cấp cho giai đoạn từ Phần 8 đến Phần 12 trong luồng bài toán dự báo khách và tối ưu vận hành cho 45 nhà hàng thuộc bộ dữ liệu Recruit (AirREGI và Hot Pepper Gourmet). Nội dung giữ nguyên các số liệu thực nghiệm của bản v6 (chạy ngày 29/12/2026) làm mốc đối chứng, đồng thời giải quyết các điểm yếu còn tồn tại ở cả hai mảng bằng các phương pháp có cơ sở học thuật và kèm mã nguồn chạy được trong `upgraded_pipeline_v7.py`.

---

## 1. Bối cảnh và điểm nghẽn của bản v6

Ở bản v6, nhóm đã chuyển từ cách dùng một mức sai số chung cho mọi quán sang mô phỏng 1.000 kịch bản nhu cầu cho từng quán-ngày bằng Heteroscedastic ER-SAA. Kết quả chạy thử qua 42 ngày test cho thấy hướng đi này đúng: chi phí nhập hàng trong ngày giảm từ 749,2 triệu xuống 719,6 triệu đồng (giảm 4,0%), chi phí xếp ca giảm từ 1.207,7 triệu xuống 1.178,8 triệu đồng (giảm 2,4%), và lợi nhuận mô phỏng tăng từ 1.767,5 triệu lên 1.822,0 triệu đồng (tăng 3,1%).

Tuy nhiên, chính bản báo cáo v6 cũng chỉ ra 4 điểm nghẽn thực tế cần xử lý nếu muốn bài đạt chiều sâu nghiên cứu và thuyết phục hơn khi bảo vệ:

1. **Độ phủ khoảng dự báo bị hụt mục tiêu**: Mục tiêu đặt ra là khoảng P10–P90 phủ 80% số ngày thực tế, nhưng bản v6 mới đạt 77,5%. Khi bước vào những tuần có biến động mạnh hoặc phân phối dịch chuyển, khoảng dự báo sinh từ phần dư tĩnh không kịp nới ra.
2. **Thua nhẹ vào dịp lễ**: Trên tập test có cầu tăng kiểu ngày lễ, phương án mới của v6 thua nhẹ bản cũ có gọi thêm người. Nguyên nhân nằm ở chỗ ER-SAA bám sát phân phối phần dư lịch sử, trong khi số ngày lễ trong tập dữ liệu quá ít (mẫu nhỏ), khiến tập kịch bản chưa phản ánh hết rủi ro đuôi.
3. **Giả định gọi thêm nhân sự chưa sát thực tế**: Trong bài toán xếp ca, v6 cho phép gọi thêm tối đa 2 người với điều kiện đã biết đúng nhu cầu thực tế của ngày hôm đó. Ngoài đời, quản lý chỉ nắm được thêm lượng đặt bàn phát sinh vào buổi sáng chứ chưa biết chính xác tổng khách cuối ngày.
4. **Chi phí hàng để 2 ngày chưa đủ chắc**: Chính sách Base-Stock FIFO cho hàng 2 ngày giảm chi phí từ 120,4 triệu xuống 114,3 triệu đồng (giảm 5,1%), nhưng khoảng tin cậy bootstrap 95% vẫn vắt qua số 0 nên chưa khẳng định được mức cải thiện ổn định.

---

## 2. Mảng 1 (Phần 8–10): Context-Aware Gating và Adaptive Conformalized Quantile Regression (ACQR)

### 2.1. Vấn đề của cách ghép mô hình cố định
Mỗi họ mô hình có vùng mạnh riêng trên dữ liệu nhà hàng. Các mô hình cây quyết định như LightGBM, XGBoost hay CatBoost chia ô rất mịn khi dữ liệu nằm trong vùng đã học, bắt tốt tương tác phi tuyến giữa thứ trong tuần, mưa và loại hình quán (Izakaya, Cafe, Italian). Ngược lại, khi số đặt bàn tăng vượt đỉnh lịch sử, mô hình cây bị chặn ở giá trị lá cao nhất từng thấy, trong khi hồi quy tuyến tính (Ridge/Lasso) lại kéo được đường xu hướng đi lên. Dùng tỷ trọng cố định kiểu `0,7 LGB + 0,2 XGB + 0,1 NN` bỏ qua sự khác biệt theo ngữ cảnh này.

### 2.2. Giải pháp 1: Context-Aware Gating Meta-Learner
Trong `upgraded_pipeline_v7.py`, lớp `ContextAwareGatingEnsemble` thay thế phép cộng trọng số cố định bằng một mạng gating tuyến tính-softmax học trực tiếp trên dự báo ngoài mẫu (Out-of-Fold) theo đúng thứ tự thời gian:

- **Các mô hình cơ sở**: Gồm `HistGradientBoostingRegressor` tối ưu L2 (bắt trung bình có điều kiện), `HistGradientBoostingRegressor` tối ưu L1 (giảm ảnh hưởng ngày đột biến), `Ridge` (hỗ trợ ngoại suy khi đặt bàn cao), và mốc `same_dow_mean_4w` (trung bình 4 lần cùng thứ). Ngoài ra, khi chạy trên GPU/Colab với 821 hoặc 45 quán, có thể gắn thêm một mạng `ResidualEmbeddingNet` (PyTorch) dùng Entity Embedding cho mã quán và thể loại để tăng độ đa dạng cho tập ensemble.
- **Đầu vào của bộ gating**: Chỉ dùng 4 tín hiệu gọn và không rò rỉ tương lai: hệ số chặn, cờ cuối tuần (`is_weekend`), cờ ngày lễ hoặc đêm trước lễ (`holiday_flg` / `is_holiday_eve`), và cờ đặt bàn cao (`res_ratio > 0,5`).
- **Cơ chế học**: Bộ gating tìm ma trận trọng số $W$ bằng phương pháp tối ưu BFGS có phạt L2 nhỏ ($10^{-3}\|W\|^2$) sao cho tổng trọng số qua hàm softmax bằng 1 tại mỗi ngữ cảnh. Nhờ vậy, ngày thường hệ thống dồn trọng số cho GBDT, còn ngày lễ hoặc ngày đặt bàn vọt thì trọng số tự dịch sang nhánh phù hợp hơn.

### 2.3. Giải pháp 2: Adaptive Conformalized Quantile Regression (ACQR)
Độ dao động sai số log giữa 45 quán chênh nhau gần 3 lần (từ 0,23 đến 0,67 ở v6). Để không phải ước lượng gián tiếp qua một mô hình phụ $\hat{\sigma}$ rồi giả định phần dư chuẩn hóa đồng nhất, v7 kết hợp hai kỹ thuật:

1. **Conformalized Quantile Regression — CQR (Romano, Patterson, & Candès, 2019)**: Huấn luyện trực tiếp cặp mô hình phân vị P10 và P90 (`fit_quantile_models`), cộng thêm phân vị tới hạn Newsvendor $q^* = 90 / (90 + 50) \approx 0,643$. Trên tập hiệu chỉnh (42 ngày trước test), ta tính điểm bất tương thích:
   $$E_i = \max(\hat{q}_{0,10}(x_i) - y_i,\; y_i - \hat{q}_{0,90}(x_i))$$
   Khoảng dự báo thô được nới đều hai đầu một lượng đúng bằng phân vị của $E_i$, giúp khoảng tự rộng ở quán thất thường và tự hẹp ở quán ổn định.
2. **Adaptive Conformal Inference — ACI (Gibbs & Candès, 2021)**: Khi chạy cuốn chiếu qua 42 ngày test, hàm `adaptive_conformal_cqr` cập nhật mức rủi ro mục tiêu $\alpha_t$ sau mỗi ngày theo quy tắc:
   $$\alpha_{t+1} = \text{clip}\big(\alpha_t + \gamma (\alpha_{\text{target}} - \text{err}_t),\; 0,01,\; 0,45\big)$$
   Trong đó $\alpha_{\text{target}} = 0,20$ (tương ứng độ phủ 80%), $\gamma = 0,05$ là tốc độ học, và $\text{err}_t$ là tỷ lệ quán rơi ra ngoài khoảng dự báo trong ngày $t$. Nếu một ngày lễ khiến nhiều quán vượt biên P90, $\alpha_{t+1}$ tự giảm xuống, kéo mức phân vị hiệu chỉnh tăng lên ngay ngày hôm sau. Cách cập nhật này xử lý trực tiếp hiện tượng hụt độ phủ 77,5% của v6.

---

## 3. Mảng 2 (Phần 11–12): ER-DRO và Xếp ca cập nhật buổi sáng

### 3.1. ER-DRO cho hàng tươi sống trong ngày lễ ít mẫu
Trong mô hình Newsvendor chuẩn với hàng dùng trong ngày (cá ăn sống: thiếu 1 suất mất lãi 90.000 đ, dư 1 suất mất vốn 50.000 đ, tỷ lệ gọi món 0,85), phân vị tối ưu là $q^* = 90 / (90 + 50) \approx 0,643$. Khi áp dụng ER-SAA trên 1.000 kịch bản quá khứ, công thức này hoạt động tốt ở ngày thường vì có hàng trăm ngày tương tự để lấy mẫu phần dư. Nhưng vào ngày lễ hoặc đêm trước lễ, cỡ mẫu quá nhỏ khiến phân phối thực nghiệm bị lệch.

Dựa trên khung **Residuals-based Distributionally Robust Optimization (ER-DRO)** của Kannan, Bayraksan, & Luedtke (2024), hàm `solve_erdro_newsvendor` thay mục tiêu tối thiểu hóa chi phí kỳ vọng thuần túy bằng tổ hợp lồi giữa kỳ vọng và rủi ro đuôi:
$$\min_Q \; (1 - \epsilon)\,\mathbb{E}_P[\text{Cost}(Q, D)] + \epsilon\,\text{CVaR}_{0,85}[\text{Cost}(Q, D)]$$
Trọng số bất định $\epsilon$ được đặt theo chế độ ngày: ngày thường $\epsilon = 0,08$ (giữ chi phí sát mức tối ưu trung bình), còn ngày lễ hoặc đêm trước lễ đẩy lên $\epsilon = 0,25$. Về mặt toán học, tổ hợp lồi này tương đương với việc nâng nhẹ phân vị đặt hàng theo hướng bảo thủ có kiểm soát vào những ngày ít dữ liệu, giúp giảm rủi ro thiếu hàng đột biến dịp lễ mà không làm phình chi phí hủy hàng ở ngày thường.

### 3.2. Xếp ca Two-Stage Stochastic + CVaR với cập nhật buổi sáng
Ở bài toán xếp ca, quán chốt $x$ nhân viên cố định vào tối hôm trước với lương 250.000 đ/ca (tối thiểu 2 người, mỗi người phục vụ tối đa 15 khách). Hôm sau có thể gọi thêm tối đa $r \in \{0, 1, 2\}$ người với lương 325.000 đ/ca; nếu vẫn thiếu so với nhu cầu thực, mỗi vị trí thiếu $u$ bị phạt 600.000 đ. Mục tiêu tối ưu là:
$$\min_x \; \mathbb{E}[250x + 325r + 600u] + 0,2 \cdot \text{CVaR}_{90\%}$$

Điểm sửa quan trọng trong `solve_twostage_cvar_staffing` (`realistic_morning=True`) là tách bạch thông tin giữa các giai đoạn:
- **Tối hôm trước (21:00)**: Chỉ dùng đặt bàn đặt trước (`res_adv`) và 400 kịch bản ER-SAA để chọn $x$ tối ưu.
- **Buổi sáng hôm sau**: Quản lý không biết trước con số khách thực tế cuối ngày như giả định của v6. Thay vào đó, quyết định gọi thêm $r$ chỉ được phép dùng trung bình kịch bản cộng với tín hiệu đặt bàn mới phát sinh buổi sáng (`res_morning`). Sai số còn lại trong ngày vẫn có thể dẫn đến thiếu người $u$ nếu khách vãng lai buổi tối tăng bất ngờ. Cách mô phỏng này phản ánh đúng quy trình vận hành thật của nhà hàng và giúp phần đối chứng với mốc cơ sở công bằng hơn.

---

## 4. Tích hợp với Feature Engineering, SHAP và Kiểm định độ vững (Robustness Check)

Để bài báo cáo hoàn chỉnh từ dữ liệu thô tới quyết định kinh doanh, khi đưa code v7 vào notebook chính trên Colab với dữ liệu Recruit thật, nhóm nên ghép thêm 3 mảnh sau:

1. **Khai thác toàn bộ `hpg_reserve.csv` bằng Haversine KNN**: Không bỏ 2 triệu dòng đặt bàn HPG ở các quán ngoài bảng `store_id_relation.csv`. Tính chỉ số nhu cầu khu vực lân cận theo nghịch đảo khoảng cách (`hpg_knn_demand_idx`) để bổ sung tín hiệu cho cả 45 quán.
2. **Giải thích mô hình bằng SHAP và kiểm lỗi theo phân khúc**: Xuất biểu đồ SHAP beeswarm cho top 20 biến quan trọng nhất và lập bảng kiểm tra riêng `RMSLE`, `Pinball Loss`, `PICP` theo 4 lát cắt: Ngày thường vs Cuối tuần, Ngày thường vs Golden Week, Nhóm thể loại (`air_genre_name`), và Quán ít đặt bàn vs Quán nhiều đặt bàn.
3. **Kiểm định độ nhạy kinh doanh (Sensitivity Analysis)**: Chạy lại toàn bộ bước tính tiền ở Mảng 2 dưới 3 mức giả định Food Cost (25%, 35% cơ sở, và 45%) và các mức phạt thiếu nhân sự khác nhau. Nếu chiến lược ER-DRO + ACQR vẫn giữ chi phí thấp hơn mốc P50 và trung bình cùng thứ trên cả 3 kịch bản giá vốn, kết luận kinh doanh sẽ rất vững khi bảo vệ trước hội đồng.
