# 11 bài báo NCKH về dự báo lượng khách và tối ưu vận hành nhà hàng

Tài liệu gom 11 bài báo (tạp chí bình duyệt, hội nghị NeurIPS và arXiv) chia làm 3 nhóm, kèm link tải trực tiếp.

---

## Nhóm A: Machine Learning dự báo lượng khách nhà hàng (4 bài)

1. **Shah, H., Myller, N., & Sedano, C. I. (2025).** *Forecasting daily customer flow in restaurants: a multifactor machine learning approach.* **Applied Computing and Intelligence**, 5(2), 168–190.
   - Link tải (Open Access): https://www.aimspress.com/article/doi/10.3934/aci.2025011 (DOI: https://doi.org/10.3934/aci.2025011)
   - Nội dung: So sánh Linear Regression, Random Forest, LSTM và XGBoost với dữ liệu thời tiết, ngày lễ, thực đơn; XGBoost kết hợp lag và làm mượt hàm mũ cho MAE/MSE thấp nhất.

2. **Schmidt, A., Kabir, M. W. U., & Hoque, M. T. (2022).** *Machine Learning Based Restaurant Sales Forecasting.* **Machine Learning and Knowledge Extraction**, 4(1), 105–130.
   - Link tải (Open Access): https://doi.org/10.3390/make4010006
   - Nội dung: Dùng ML và chuỗi thời gian dự báo nhu cầu nhà hàng để xếp ca nhân sự (crew scheduling) và kiểm soát tồn kho (inventory control).

3. **Fildes, R., Ma, S., & Kolassa, S. (2022).** *Retail forecasting: Research and practice.* **International Journal of Forecasting**.
   - Link bài báo: https://doi.org/10.1016/j.ijforecast.2021.09.006
   - Nội dung: Tổng quan so sánh mô hình thống kê (ARIMA, ETS/Holt-Winters) với ML (GBDT, Neural Networks) và ensembles trong bán lẻ/F&B.

4. **Abbasimehr, H., Shabani, M., & Yousefi, M. (2020).** *An optimized model using LSTM network for demand forecasting.* **Computers & Industrial Engineering**.
   - Link bài báo: https://doi.org/10.1016/j.cie.2020.106435
   - Nội dung: Kiến trúc LSTM tối ưu cho chuỗi thời gian nhu cầu phi tuyến và có mùa vụ.

---

## Nhóm B: Dự báo phân vị và Conformal Prediction — Mảng 1 (4 bài)

5. **Huber, J., Müller, S., Fleischmann, M., & Stuckenschmidt, H. (2019).** *A data-driven newsvendor problem: From data to decision.* **European Journal of Operational Research**.
   - Link bài báo: https://doi.org/10.1016/j.ejor.2019.04.043
   - Nội dung: Dùng Quantile Regression trên dữ liệu POS chuỗi tiệm bánh để dự báo thẳng phân vị tới hạn $q^* = C_u / (C_u + C_o)$.

6. **Romano, Y., Patterson, E., & Candès, E. (2019).** *Conformalized Quantile Regression (CQR).* **NeurIPS 2019**.
   - Link tải PDF (arXiv): https://arxiv.org/pdf/1905.03222 | Trang arXiv: https://arxiv.org/abs/1905.03222
   - Nội dung: Tạo khoảng dự báo co giãn theo độ biến động từng quán (heteroscedastic) kèm bảo chứng độ phủ hữu hạn.

7. **Gibbs, I., & Candès, E. (2021).** *Adaptive Conformal Inference Under Distribution Shift.* **NeurIPS 2021**.
   - Link tải PDF (arXiv): https://arxiv.org/pdf/2106.00170 | Trang arXiv: https://arxiv.org/abs/2106.00170
   - Nội dung: Thuật toán ACI cập nhật mức $\alpha_t$ trực tuyến mỗi ngày khi phân phối dữ liệu dịch chuyển (như tuần lễ / thay đổi thời tiết).

8. **Cao, J. (2024).** *A Conformal Approach to Feature-based Newsvendor under Model Misspecification.*
   - Link tải PDF (arXiv): https://arxiv.org/pdf/2412.13159 | Trang arXiv: https://arxiv.org/abs/2412.13159
   - Nội dung: Áp dụng Conformal Prediction thẳng cho bài toán Feature-based Newsvendor khi mô hình dự báo bị lệch dạng hàm.

---

## Nhóm C: Tối ưu ngẫu nhiên, ER-SAA và ER-DRO — Mảng 2 (3 bài)

9. **Kannan, R., Bayraksan, G., & Luedtke, J. R. (2025).** *Technical Note—Data-Driven Sample Average Approximation with Covariate Information.* **Operations Research**.
   - Link tải PDF (arXiv): https://arxiv.org/pdf/2207.13554.pdf | DOI: https://doi.org/10.1287/opre.2020.0533
   - Nội dung: Bài báo gốc đề xuất ER-SAA (ghép dự báo ML với phần dư ngoài mẫu để sinh kịch bản cho tối ưu ngẫu nhiên).

10. **Kannan, R., Bayraksan, G., & Luedtke, J. R. (2024).** *Residuals-based distributionally robust optimization with covariate information.* **Mathematical Programming**, 207, 369–425.
    - Link tải PDF (arXiv): https://arxiv.org/pdf/2012.01088 | DOI: https://doi.org/10.1007/s10107-023-02014-7
    - Nội dung: Mở rộng ER-SAA thành ER-DRO, đặt tập bất định quanh phân phối phần dư để giữ quyết định vững khi cỡ mẫu nhỏ (như ngày lễ).

11. **Ban, G.-Y., & Rudin, C. (2019).** *The Big Data Newsvendor: Practical Insights from Machine Learning.* **Operations Research**.
    - Link bài báo: https://doi.org/10.1287/opre.2018.1806
    - Nội dung: Dùng Empirical Risk Minimization (ERM) ánh xạ thẳng từ đặc trưng đầu vào ra lượng nhập tối ưu.
