"""
Recruit Restaurant Visitor Forecasting & Stochastic Operations (v7) - Streamlit App
Integrates Context-Aware Gating, ACQR, ER-DRO Newsvendor, and Two-Stage CVaR Staffing
from upgraded_pipeline_v7.py with an interactive bilingual NLP query interface and
unbiased synthetic / real Recruit CSV data loading.
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    REQUIRED_CSV_FILES,
    generate_unbiased_synthetic_data,
    has_real_recruit_data,
    load_real_recruit_data,
)
from nlp_intent import parse_operational_query
from upgraded_pipeline_v7 import (
    ECON,
    FEATURE_COLS,
    ContextAwareGatingEnsemble,
    adaptive_conformal_cqr,
    build_features,
    build_heteroscedastic_ersaa_scenarios,
    fit_quantile_models,
    solve_erdro_newsvendor,
    solve_twostage_cvar_staffing,
)

st.set_page_config(
    page_title="Recruit v7 | Dự báo & Tối ưu Vận hành Nhà hàng",
    page_icon="🍽️",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def prepare_synthetic_dataset(n_stores: int, n_days: int, seed: int, walkin_frac: float):
    raw_df, meta = generate_unbiased_synthetic_data(
        n_stores=n_stores,
        n_days=n_days,
        seed=seed,
        walkin_store_frac=walkin_frac,
    )
    feat_df = build_features(raw_df)
    return raw_df, feat_df, meta


@st.cache_resource(show_spinner="Đang huấn luyện Context-Aware Gating, ACQR & sinh kịch bản ER-SAA...")
def run_full_pipeline(
    df: pd.DataFrame,
    cu: float,
    co: float,
    order_rate: float,
    guests_per_staff: float,
    wage_fixed: float,
    wage_callin: float,
    penalty_under: float,
    cvar_lambda: float,
    n_scenarios: int = 400,
):
    # Temporarily sync ECON dict for pipeline functions
    ECON["cu_underage"] = cu
    ECON["co_overage"] = co
    ECON["order_rate"] = order_rate
    ECON["guests_per_staff"] = guests_per_staff
    ECON["wage_fixed"] = wage_fixed
    ECON["wage_callin"] = wage_callin
    ECON["penalty_under"] = penalty_under
    ECON["cvar_lambda"] = cvar_lambda
    crit_fractile = cu / (cu + co)

    max_date = df["visit_date"].max()
    test_start = max_date - pd.Timedelta(days=41)
    calib_start = test_start - pd.Timedelta(days=42)

    train_df = df[df["visit_date"] < calib_start].copy()
    calib_df = df[(df["visit_date"] >= calib_start) & (df["visit_date"] < test_start)].copy()
    test_df = df[df["visit_date"] >= test_start].copy()

    gating = ContextAwareGatingEnsemble().fit(train_df, calib_df)
    y_hat_cal = gating.predict(calib_df)
    y_hat_te = gating.predict(test_df)

    q_models = fit_quantile_models(train_df, quantiles=(0.10, 0.50, crit_fractile, 0.90))
    test_acqr = adaptive_conformal_cqr(calib_df, test_df, q_models, alpha_target=0.20, gamma=0.05)

    # Override qstar_raw using the dynamic crit_fractile
    test_acqr["qstar_raw"] = q_models[crit_fractile].predict(test_acqr[FEATURE_COLS].values)
    test_acqr["pred_gating"] = np.expm1(y_hat_te)
    test_acqr["pred_naive"] = np.expm1(test_acqr["same_dow_mean_4w"].values)
    test_acqr["pred_q10_raw"] = np.expm1(test_acqr["q10_raw"].values)
    test_acqr["pred_q90_raw"] = np.expm1(test_acqr["q90_raw"].values)

    scen_te = build_heteroscedastic_ersaa_scenarios(
        calib_df, test_df, y_hat_cal, y_hat_te, n_scenarios=n_scenarios
    )

    # Evaluate 42-day operational decisions
    inv_costs = {"naive": 0.0, "p50": 0.0, "ersaa_v6": 0.0, "erdro_v7": 0.0}
    staff_costs = {"naive": 0.0, "cvar_v7_realistic": 0.0}
    row_records = []

    for i in range(len(test_acqr)):
        row = test_acqr.iloc[i]
        actual_dish = row["visitors"] * order_rate
        s_vec = scen_te[i]

        q_naive = row["pred_naive"] * order_rate
        q_p50 = float(np.quantile(s_vec, 0.50) * order_rate)
        q_ersaa = float(np.quantile(s_vec, crit_fractile) * order_rate)
        is_hol = int(row["holiday_flg"] or row["is_holiday_eve"])
        q_erdro = solve_erdro_newsvendor(s_vec, is_hol, cu, co, order_rate)

        row_inv = {}
        for key, q_ord in [("naive", q_naive), ("p50", q_p50), ("ersaa_v6", q_ersaa), ("erdro_v7", q_erdro)]:
            over = max(0.0, q_ord - actual_dish)
            under = max(0.0, actual_dish - q_ord)
            c = over * co + under * cu
            inv_costs[key] += c
            row_inv[key] = c

        req_actual = int(np.ceil(row["visitors"] / guests_per_staff))
        x_naive = max(ECON["min_staff"], int(np.ceil(row["pred_naive"] / guests_per_staff)))
        u_naive = max(0, req_actual - x_naive)
        c_staff_naive = x_naive * wage_fixed + u_naive * penalty_under
        staff_costs["naive"] += c_staff_naive

        x_v7, _ = solve_twostage_cvar_staffing(s_vec, row["res_morning"], realistic_morning=True)
        expected_req_morn = np.ceil((np.mean(s_vec) + 0.35 * row["res_morning"]) / guests_per_staff)
        r_morn = int(np.clip(expected_req_morn - x_v7, 0, ECON["max_callin"]))
        u_v7 = max(0, req_actual - x_v7 - r_morn)
        c_staff_v7 = x_v7 * wage_fixed + r_morn * wage_callin + u_v7 * penalty_under
        staff_costs["cvar_v7_realistic"] += c_staff_v7

        row_records.append(
            {
                "q_erdro": q_erdro,
                "q_ersaa": q_ersaa,
                "x_v7": x_v7,
                "r_morn": r_morn,
                "cost_inv_naive": row_inv["naive"],
                "cost_inv_erdro": row_inv["erdro_v7"],
                "cost_staff_naive": c_staff_naive,
                "cost_staff_v7": c_staff_v7,
            }
        )

    rec_df = pd.DataFrame(row_records, index=test_acqr.index)
    test_full = pd.concat([test_acqr, rec_df], axis=1)

    return {
        "train_df": train_df,
        "calib_df": calib_df,
        "test_df": test_full,
        "gating": gating,
        "q_models": q_models,
        "scen_te": scen_te,
        "inv_costs": inv_costs,
        "staff_costs": staff_costs,
        "crit_fractile": crit_fractile,
    }


def compute_gating_probs(gating: ContextAwareGatingEnsemble, df_row: pd.DataFrame) -> np.ndarray:
    C = gating._context_matrix(df_row)
    logits = C @ gating.gate_weights
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs[0]


# ==============================================================================
# SIDEBAR: DATA SOURCE & UNIT ECONOMICS
# ==============================================================================
st.sidebar.title("⚙️ Cấu hình Hệ thống")

default_data_dir = os.path.join(os.path.dirname(__file__), "data")
default_app_csv = os.path.join(os.path.dirname(__file__), "outputs_v3", "app_data.csv")
has_local_csv = has_real_recruit_data(default_data_dir)
has_notebook_csv = os.path.isfile(default_app_csv)

data_mode = st.sidebar.radio(
    "Nguồn dữ liệu",
    options=[
        "Mô phỏng không thiên lệch (Unbiased Simulator)",
        "Dữ liệu Recruit thật (CSV)",
        "Kết quả từ Notebook (app_data.csv)",
    ],
    index=2 if has_notebook_csv else (1 if has_local_csv else 0),
)

raw_df = None
feat_df = None
notebook_df = None
data_meta = {}

if data_mode == "Kết quả từ Notebook (app_data.csv)":
    up_app = st.sidebar.file_uploader("Upload outputs_v3/app_data.csv", type=["csv"], key="up_app_csv")
    if up_app is not None:
        notebook_df = pd.read_csv(up_app, parse_dates=["date"])
    elif has_notebook_csv:
        notebook_df = pd.read_csv(default_app_csv, parse_dates=["date"])

    if notebook_df is not None:
        data_meta = {
            "source": "Notebook Export (recruit_full_pipeline_v7.ipynb)",
            "n_stores": int(notebook_df["air_store_id"].nunique()),
            "n_rows": int(len(notebook_df)),
            "date_min": str(notebook_df["date"].min().date()),
            "date_max": str(notebook_df["date"].max().date()),
            "walkin_only_stores": int((notebook_df.groupby("air_store_id")["res_total"].sum() == 0).sum()) if "res_total" in notebook_df else 0,
        }
    else:
        st.sidebar.warning("Chưa có outputs_v3/app_data.csv. Đang dùng tạm bộ mô phỏng không thiên lệch.")
        raw_df, feat_df, data_meta = prepare_synthetic_dataset(45, 460, 42, 0.35)
elif data_mode == "Dữ liệu Recruit thật (CSV)":
    st.sidebar.caption("Tải 4 file từ Google Drive vào thư mục `data/` hoặc upload bên dưới:")
    uploaded = {}
    if not has_local_csv:
        for fname in REQUIRED_CSV_FILES:
            uploaded[fname] = st.sidebar.file_uploader(f"Upload {fname}", type=["csv"], key=f"up_{fname}")
        max_stores = st.sidebar.slider("Số lượng quán lấy mẫu phân tầng", 10, 100, 45, 5)
        sample_seed = st.sidebar.number_input("Seed lấy mẫu quán", min_value=1, max_value=9999, value=42)
        if all(uploaded.get(f) is not None for f in REQUIRED_CSV_FILES):
            raw_df, data_meta = load_real_recruit_data(
                uploaded_files=uploaded, max_stores=max_stores, seed=int(sample_seed)
            )
            feat_df = build_features(raw_df)
        else:
            st.sidebar.warning("Chưa đủ 4 file CSV. Đang dùng tạm bộ mô phỏng không thiên lệch.")
            raw_df, feat_df, data_meta = prepare_synthetic_dataset(45, 460, 42, 0.35)
    else:
        max_stores = st.sidebar.slider("Số lượng quán lấy mẫu phân tầng", 10, 100, 45, 5)
        sample_seed = st.sidebar.number_input("Seed lấy mẫu quán", min_value=1, max_value=9999, value=42)
        raw_df, data_meta = load_real_recruit_data(
            data_dir=default_data_dir, max_stores=max_stores, seed=int(sample_seed)
        )
        feat_df = build_features(raw_df)
else:
    sim_stores = st.sidebar.slider("Số nhà hàng mô phỏng", 15, 90, 45, 5)
    sim_days = st.sidebar.slider("Số ngày lịch sử", 240, 600, 460, 20)
    walkin_frac = st.sidebar.slider("Tỷ lệ quán vãng lai (0 đặt trước)", 0.0, 0.7, 0.35, 0.05)
    sim_seed = st.sidebar.number_input("Random Seed (kiểm chứng không bias)", min_value=1, max_value=9999, value=42)
    raw_df, feat_df, data_meta = prepare_synthetic_dataset(sim_stores, sim_days, int(sim_seed), walkin_frac)

st.sidebar.markdown("---")
st.sidebar.subheader("💰 Tham số Kinh tế Vận hành")
order_rate = st.sidebar.slider("Tỷ lệ gọi món tươi (order_rate)", 0.50, 1.00, 0.85, 0.05)
cu_underage = st.sidebar.number_input("Thiệt hại thiếu 1 suất (VND)", 20_000, 250_000, 90_000, 5_000)
co_overage = st.sidebar.number_input("Thiệt hại hủy 1 suất (VND)", 10_000, 150_000, 50_000, 5_000)
guests_per_staff = st.sidebar.slider("Công suất 1 nhân viên (khách/ca)", 8, 25, 15, 1)
wage_fixed = st.sidebar.number_input("Lương ca cố định tối hôm trước (VND)", 100_000, 500_000, 250_000, 10_000)
wage_callin = st.sidebar.number_input("Lương gọi khẩn cấp buổi sáng (VND)", 150_000, 700_000, 325_000, 10_000)
penalty_under = st.sidebar.number_input("Phạt thiếu 1 nhân viên (VND)", 200_000, 1_200_000, 600_000, 50_000)
cvar_lambda = st.sidebar.slider("Trọng số rủi ro đuôi CVaR (λ)", 0.0, 0.60, 0.20, 0.05)

if notebook_df is not None:
    st.title("🍽️ Trợ lý Nhập hàng & Xếp ca (Kết quả từ Notebook v7)")
    st.markdown(
        f"**Nguồn dữ liệu:** `{data_meta['source']}` | "
        f"**Số quán:** `{data_meta['n_stores']}` | "
        f"**Khoảng thời gian:** `{data_meta['date_min']}` → `{data_meta['date_max']}`"
    )
    store_pick = st.sidebar.selectbox("Chọn quán", sorted(notebook_df["air_store_id"].unique()))
    sdf_nb = notebook_df[notebook_df["air_store_id"] == store_pick].sort_values("date").reset_index(drop=True)
    day_pick = st.sidebar.selectbox("Ngày cần quyết định", sdf_nb["date"].dt.date)
    row_nb = sdf_nb.loc[sdf_nb["date"].dt.date == day_pick].iloc[0]

    nb_t1, nb_t2, nb_t3 = st.tabs(["📋 Việc cần làm", "🎛️ Tự quyết định", "🏆 Bảng thành tích"])
    suggest_qty = int(np.ceil(row_nb["nv_guests"] * order_rate))

    with nb_t1:
        a, b, c = st.columns(3)
        a.metric("Khách dự báo (P50)", f"{row_nb['p50_guests']:.0f}", f"Khoảng ACI: {row_nb['aci_lo']:.0f} - {row_nb['aci_hi']:.0f}", delta_color="off")
        b.metric("Số suất nên nhập (ER-DRO)", f"{suggest_qty}")
        c.metric("Nhân sự xếp trước", f"{row_nb['staff_plan']:.0f}", f"Gọi thêm buổi sáng: {row_nb['staff_call']:.0f}", delta_color="off")
        st.info(f"Đã đặt bàn trước: **{row_nb['res_total']:.0f}** khách.")
        if row_nb.get("holiday_flg", 0) or row_nb.get("pre_off", 0):
            st.warning("Ngày nghỉ hoặc trước ngày nghỉ — hệ thống đã kích hoạt biên bảo thủ.")
        if row_nb.get("high_risk", 0):
            st.error("Ngày biến động cao: khoảng dự báo ACI rộng.")

    with nb_t2:
        mine = st.slider("Bạn muốn nhập bao nhiêu suất?", 0, max(10, suggest_qty * 3), suggest_qty)
        lo_dish, hi_dish = row_nb["aci_lo"] * order_rate, row_nb["aci_hi"] * order_rate
        st.write(f"Nếu khách ở mức thấp (ACI Low): **dư {max(mine - lo_dish, 0):.0f} suất**. Ở mức cao (ACI High): **thiếu {max(hi_dish - mine, 0):.0f} suất**.")
        if st.button("Xem kết quả thực tế cuối ngày"):
            need = row_nb["visitors"] * order_rate
            loss_fn = lambda q: co_overage * max(q - need, 0) + cu_underage * max(need - q, 0)
            st.success(f"Khách thực tế: **{row_nb['visitors']:.0f}**. Chi phí lệch của bạn: **{loss_fn(mine):,.0f} VND** | Mô hình v7: **{loss_fn(suggest_qty):,.0f} VND**.")

    with nb_t3:
        need_s = sdf_nb["visitors"] * order_rate
        def _loss_series(guests_s):
            q = np.ceil(guests_s * order_rate)
            return co_overage * np.maximum(q - need_s, 0) + cu_underage * np.maximum(need_s - q, 0)
        saved_cum = (_loss_series(sdf_nb["baseline_guests"]) - _loss_series(sdf_nb["nv_guests"])).cumsum()
        st.metric("Tiết kiệm cộng dồn so với Trung bình cùng thứ", f"{saved_cum.iloc[-1]:,.0f} VND")
        fig_nb = px.line(x=sdf_nb["date"], y=saved_cum, labels={"x": "Ngày", "y": "Tiết kiệm cộng dồn (VND)"}, title=f"Hiệu quả tích lũy - {store_pick}")
        st.plotly_chart(fig_nb, use_container_width=True)
    st.stop()

# Run pipeline
results = run_full_pipeline(
    feat_df,
    float(cu_underage),
    float(co_overage),
    float(order_rate),
    float(guests_per_staff),
    float(wage_fixed),
    float(wage_callin),
    float(penalty_under),
    float(cvar_lambda),
)

test_df = results["test_df"]
gating = results["gating"]

# ==============================================================================
# HEADER
# ==============================================================================
st.title("🍽️ Recruit Restaurant Forecasting & Stochastic Operations (v7)")
st.markdown(
    f"**Nguồn dữ liệu:** `{data_meta.get('source', 'N/A')}` | "
    f"**Số quán:** `{data_meta.get('n_stores', 0)}` (trong đó `{data_meta.get('walkin_only_stores', 0)}` quán vãng lai 100%) | "
    f"**Khoảng thời gian:** `{data_meta.get('date_min', '')}` → `{data_meta.get('date_max', '')}`"
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🎯 Trợ lý Quyết định (NLP & What-If)",
        "📊 Benchmark 42 ngày Out-of-Sample",
        "🔍 Chẩn đoán theo Quán & Phân khúc",
        "⚙️ Dữ liệu & Kiểm định độ nhạy",
    ]
)

# ==============================================================================
# TAB 1: INTERACTIVE NLP QUERY + REAL-TIME DECISION SIMULATOR
# ==============================================================================
with tab1:
    st.subheader("Nhập truy vấn vận hành bằng ngôn ngữ tự nhiên")
    st.caption(
        "Mô phỏng quy trình end-to-end: Ngôn ngữ tự nhiên → Trích xuất ý định có cấu trúc → "
        "Context-Aware Gating + ACQR → Tối ưu nhập hàng ER-DRO & Xếp ca Two-Stage CVaR."
    )

    col_q1, col_q2, col_q3 = st.columns(3)
    preset_query = ""
    if col_q1.button("📌 Cuối tuần mưa lớn ở quán Izakaya, đặt bàn tăng mạnh"):
        preset_query = "Cuối tuần mưa lớn ở quán Izakaya, đặt bàn tăng mạnh, cần an toàn tránh thiếu"
    if col_q2.button("📌 Ngày lễ Golden Week tại Cafe, nhiều khách buổi sáng"):
        preset_query = "Ngày lễ Golden Week tại Cafe, buổi sáng tăng, ít đặt bàn trước"
    if col_q3.button("📌 Đêm trước lễ Italian/French, tối ưu chi phí"):
        preset_query = "Đêm trước lễ ở quán Italian/French, đặt bàn tăng, tối ưu chi phí"

    user_query = st.text_input(
        "Câu hỏi / Kịch bản của quản lý (Tiếng Việt hoặc English):",
        value=preset_query or "Cuối tuần mưa nhẹ ở quán Izakaya, đặt bàn tăng",
    )

    parsed = parse_operational_query(user_query)

    with st.expander("🧩 Kết quả trích xuất ý định có cấu trúc (NLP Intent Output)", expanded=True):
        st.info(parsed.summary)
        st.json(parsed.to_dict())

    st.markdown("#### Tinh chỉnh tham số kịch bản thực tế")
    matching_stores = test_df[test_df["air_genre_name"] == parsed.genre]["air_store_id"].unique()
    if len(matching_stores) == 0:
        matching_stores = test_df["air_store_id"].unique()

    c1, c2, c3, c4 = st.columns(4)
    sel_store = c1.selectbox("Chọn nhà hàng mẫu", matching_stores)
    store_rows = test_df[test_df["air_store_id"] == sel_store]
    base_row = store_rows.iloc[-1:].copy()

    is_wknd_in = c2.checkbox("Cuối tuần (Fri/Sat)", value=bool(parsed.is_weekend))
    is_hol_in = c3.checkbox("Ngày lễ (Holiday)", value=bool(parsed.holiday_flg))
    is_eve_in = c4.checkbox("Đêm trước lễ (Holiday Eve)", value=bool(parsed.is_holiday_eve))

    c5, c6, c7 = st.columns(3)
    rain_in = c5.slider("Lượng mưa (mm)", 0.0, 30.0, float(parsed.rain_mm), 0.5)
    base_adv = float(store_rows["res_adv"].mean())
    base_morn = float(store_rows["res_morning"].mean())
    res_adv_in = c6.slider(
        "Đặt bàn trước (tối hôm trước)",
        0.0,
        max(50.0, base_adv * 3.0),
        float(min(max(50.0, base_adv * 3.0), max(0.0, base_adv * parsed.res_adv_multiplier))),
        1.0,
    )
    res_morn_in = c7.slider(
        "Đặt bàn phát sinh buổi sáng",
        0.0,
        max(20.0, base_morn * 3.0),
        float(min(max(20.0, base_morn * 3.0), max(0.0, base_morn * parsed.res_morning_multiplier))),
        0.5,
    )

    # Apply scenario overrides to base_row
    base_row["is_weekend"] = int(is_wknd_in)
    base_row["holiday_flg"] = int(is_hol_in)
    base_row["is_holiday_eve"] = int(is_eve_in)
    base_row["rain_mm"] = float(rain_in)
    base_row["res_adv"] = float(res_adv_in)
    base_row["res_morning"] = float(res_morn_in)
    base_row["res_adv_log"] = np.log1p(res_adv_in)
    base_row["res_ratio"] = res_adv_in / (np.expm1(float(base_row["roll_mean_28"].iloc[0])) + 1.0)

    # Real-time inference
    y_log_pred = float(gating.predict(base_row)[0])
    y_pred_guests = float(np.expm1(y_log_pred))
    y_naive_guests = float(np.expm1(base_row["same_dow_mean_4w"].iloc[0]))
    gate_probs = compute_gating_probs(gating, base_row)

    # Approximate ACQR interval using calibration margin
    calib_df = results["calib_df"]
    X_cal = calib_df[FEATURE_COLS].values
    y_cal = calib_df["y_log"].values
    scores_cal = np.maximum(
        results["q_models"][0.10].predict(X_cal) - y_cal,
        y_cal - results["q_models"][0.90].predict(X_cal),
    )
    margin_80 = float(np.quantile(scores_cal, 0.80))
    lo_log = float(results["q_models"][0.10].predict(base_row[FEATURE_COLS].values)[0]) - margin_80
    hi_log = float(results["q_models"][0.90].predict(base_row[FEATURE_COLS].values)[0]) + margin_80
    acqr_lo = float(np.expm1(max(0.0, lo_log)))
    acqr_hi = float(np.expm1(max(0.0, hi_log)))

    # Generate 400 scenario draws for this single what-if row
    y_hat_cal = gating.predict(calib_df)
    scen_single = build_heteroscedastic_ersaa_scenarios(
        calib_df, base_row, y_hat_cal, np.array([y_log_pred]), n_scenarios=400
    )[0]

    q_erdro_single = solve_erdro_newsvendor(
        scen_single, int(is_hol_in or is_eve_in), float(cu_underage), float(co_overage), float(order_rate)
    )
    q_ersaa_single = float(np.quantile(scen_single, results["crit_fractile"]) * order_rate)
    x_staff_single, _ = solve_twostage_cvar_staffing(
        scen_single, float(res_morn_in), realistic_morning=True
    )
    exp_req_morn = np.ceil((np.mean(scen_single) + 0.35 * res_morn_in) / guests_per_staff)
    r_callin_single = int(np.clip(exp_req_morn - x_staff_single, 0, ECON["max_callin"]))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dự báo Gating (khách)", f"{y_pred_guests:.1f}", f"{y_pred_guests - y_naive_guests:+.1f} vs Naive")
    m2.metric("Khoảng ACQR 80%", f"[{acqr_lo:.0f} – {acqr_hi:.0f}]", f"Độ rộng: {acqr_hi - acqr_lo:.0f} khách")
    m3.metric("Nhập hàng ER-DRO (suất)", f"{q_erdro_single:.1f}", f"{q_erdro_single - q_ersaa_single:+.1f} vs ER-SAA")
    m4.metric("Nhân sự tối ưu (x + r)", f"{x_staff_single} cố định + {r_callin_single} gọi sáng", f"Công suất {(x_staff_single + r_callin_single) * guests_per_staff:.0f} khách")

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        model_names = ["HGB-L2", "HGB-L1", "Ridge (Ngoại suy)", "Same-DOW Naive"]
        fig_gate = px.bar(
            x=model_names,
            y=gate_probs * 100,
            labels={"x": "Mô hình thành phần", "y": "Trọng số Softmax (%)"},
            title="Trọng số Context-Aware Gating theo ngữ cảnh hiện tại",
            text=np.round(gate_probs * 100, 1),
        )
        fig_gate.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_gate.update_layout(yaxis_range=[0, 105], height=340)
        st.plotly_chart(fig_gate, use_container_width=True)

    with g_col2:
        fig_scen = px.histogram(
            x=scen_single * order_rate,
            nbins=30,
            labels={"x": "Nhu cầu món tươi mô phỏng (suất)"},
            title="Phân phối 400 kịch bản nhu cầu ER-SAA & Ngưỡng đặt hàng ER-DRO",
        )
        fig_scen.add_vline(x=q_ersaa_single, line_dash="dash", line_color="orange", annotation_text="ER-SAA (v6)")
        fig_scen.add_vline(x=q_erdro_single, line_dash="solid", line_color="red", annotation_text="ER-DRO (v7)")
        fig_scen.update_layout(height=340)
        st.plotly_chart(fig_scen, use_container_width=True)

# ==============================================================================
# TAB 2: 42-DAY OUT-OF-SAMPLE BENCHMARK
# ==============================================================================
with tab2:
    st.subheader("Kết quả đối chứng Out-of-Sample 42 ngày cuối")

    y_true = test_df["visitors"].values
    rmsle_naive = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_naive"].values)) ** 2)))
    rmsle_gating = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_gating"].values)) ** 2)))

    cov_raw = float(
        np.mean((y_true >= test_df["pred_q10_raw"].values) & (y_true <= test_df["pred_q90_raw"].values))
    )
    cov_acqr = float(np.mean((y_true >= test_df["acqr_lo"].values) & (y_true <= test_df["acqr_hi"].values)))
    width_acqr = float(np.mean(test_df["acqr_hi"].values - test_df["acqr_lo"].values))

    inv_costs = results["inv_costs"]
    staff_costs = results["staff_costs"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RMSLE (Context-Gating)", f"{rmsle_gating:.4f}", f"{rmsle_gating - rmsle_naive:+.4f} vs Naive")
    k2.metric("Độ phủ ACQR 80% (Mục tiêu 80%)", f"{cov_acqr * 100:.1f}%", f"{(cov_acqr - cov_raw) * 100:+.1f}% vs Raw Quantile")
    k3.metric(
        "Chi phí tồn kho ER-DRO (42 ngày)",
        f"{inv_costs['erdro_v7'] / 1e6:.2f} M",
        f"{(inv_costs['erdro_v7'] - inv_costs['naive']) / 1e6:+.2f} M vs Naive",
        delta_color="inverse",
    )
    k4.metric(
        "Chi phí nhân sự CVaR v7 (42 ngày)",
        f"{staff_costs['cvar_v7_realistic'] / 1e6:.2f} M",
        f"{(staff_costs['cvar_v7_realistic'] - staff_costs['naive']) / 1e6:+.2f} M vs Naive",
        delta_color="inverse",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        inv_df = pd.DataFrame(
            {
                "Phương pháp": ["Same-DOW Naive", "P50 (Median)", "ER-SAA (v6)", "ER-DRO (v7)"],
                "Chi phí (Triệu VND)": [
                    inv_costs["naive"] / 1e6,
                    inv_costs["p50"] / 1e6,
                    inv_costs["ersaa_v6"] / 1e6,
                    inv_costs["erdro_v7"] / 1e6,
                ],
            }
        )
        fig_inv = px.bar(
            inv_df,
            x="Phương pháp",
            y="Chi phí (Triệu VND)",
            color="Phương pháp",
            title="So sánh Tổng chi phí Lệch tồn kho (42 ngày)",
            text=inv_df["Chi phí (Triệu VND)"].round(2),
        )
        fig_inv.update_traces(textposition="outside")
        fig_inv.update_layout(showlegend=False, height=360)
        st.plotly_chart(fig_inv, use_container_width=True)

    with c_right:
        daily = (
            test_df.assign(
                covered_acqr=((test_df["visitors"] >= test_df["acqr_lo"]) & (test_df["visitors"] <= test_df["acqr_hi"])).astype(float),
                covered_raw=((test_df["visitors"] >= test_df["pred_q10_raw"]) & (test_df["visitors"] <= test_df["pred_q90_raw"])).astype(float),
            )
            .groupby("visit_date", as_index=False)[["covered_acqr", "covered_raw"]]
            .mean()
        )
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_raw"] * 100, name="Raw Quantile (P10-P90)", line=dict(dash="dot")))
        fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_acqr"] * 100, name="ACQR (v7 Adaptive)", line=dict(width=3)))
        fig_cov.add_hline(y=80, line_dash="dash", line_color="green", annotation_text="Mục tiêu 80%")
        fig_cov.update_layout(
            title=f"Độ phủ khoảng dự báo theo từng ngày (Độ rộng TB ACQR: {width_acqr:.1f} khách)",
            yaxis_title="Độ phủ (%)",
            height=360,
        )
        st.plotly_chart(fig_cov, use_container_width=True)

# ==============================================================================
# TAB 3: STORE & SEGMENT DIAGNOSTICS
# ==============================================================================
with tab3:
    st.subheader("Kiểm tra công bằng & chẩn đoán theo phân khúc")
    diag_df = test_df.copy()
    diag_df["log_err2"] = (np.log1p(diag_df["visitors"]) - np.log1p(diag_df["pred_gating"])) ** 2
    diag_df["covered"] = ((diag_df["visitors"] >= diag_df["acqr_lo"]) & (diag_df["visitors"] <= diag_df["acqr_hi"])).astype(float)
    diag_df["regime"] = np.where(
        diag_df["holiday_flg"] == 1,
        "Ngày lễ",
        np.where(diag_df["is_weekend"] == 1, "Cuối tuần", "Ngày thường"),
    )

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        by_genre = (
            diag_df.groupby("air_genre_name", as_index=False)
            .agg(
                RMSLE=("log_err2", lambda s: float(np.sqrt(np.mean(s)))),
                Coverage_Pct=("covered", lambda s: float(np.mean(s) * 100)),
                Observations=("visitors", "count"),
            )
            .sort_values("RMSLE")
        )
        st.markdown("**Theo loại hình nhà hàng (`air_genre_name`)**")
        st.dataframe(by_genre.style.format({"RMSLE": "{:.4f}", "Coverage_Pct": "{:.1f}%"}), use_container_width=True)

    with col_d2:
        by_regime = (
            diag_df.groupby("regime", as_index=False)
            .agg(
                RMSLE=("log_err2", lambda s: float(np.sqrt(np.mean(s)))),
                Coverage_Pct=("covered", lambda s: float(np.mean(s) * 100)),
                Inv_Cost_Naive_M=("cost_inv_naive", lambda s: float(np.sum(s) / 1e6)),
                Inv_Cost_ERDRO_M=("cost_inv_erdro", lambda s: float(np.sum(s) / 1e6)),
            )
        )
        st.markdown("**Theo chế độ ngày (Thường / Cuối tuần / Lễ)**")
        st.dataframe(
            by_regime.style.format(
                {"RMSLE": "{:.4f}", "Coverage_Pct": "{:.1f}%", "Inv_Cost_Naive_M": "{:.2f}", "Inv_Cost_ERDRO_M": "{:.2f}"}
            ),
            use_container_width=True,
        )

    st.markdown("---")
    pick_store = st.selectbox("Xem chi tiết 42 ngày cho từng quán:", sorted(test_df["air_store_id"].unique()))
    sdf = test_df[test_df["air_store_id"] == pick_store].sort_values("visit_date")
    fig_store = go.Figure()
    fig_store.add_trace(
        go.Scatter(
            x=pd.concat([sdf["visit_date"], sdf["visit_date"][::-1]]),
            y=pd.concat([sdf["acqr_hi"], sdf["acqr_lo"][::-1]]),
            fill="toself",
            fillcolor="rgba(0, 150, 255, 0.18)",
            line=dict(color="rgba(255,255,255,0)"),
            name="Khoảng ACQR 80%",
        )
    )
    fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["visitors"], name="Khách thực tế", mode="lines+markers"))
    fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["pred_gating"], name="Dự báo Context-Gating", line=dict(width=2.5)))
    fig_store.update_layout(title=f"Diễn biến 42 ngày - {pick_store} ({sdf['air_genre_name'].iloc[0]})", height=380)
    st.plotly_chart(fig_store, use_container_width=True)

# ==============================================================================
# TAB 4: DATA AUDIT & SENSITIVITY ANALYSIS
# ==============================================================================
with tab4:
    st.subheader("Kiểm định tính không thiên lệch (Unbiased Audit) & Độ nhạy kinh doanh")
    st.markdown(
        """
        - **Không rò rỉ tương lai (Zero Leakage)**: Toàn bộ biến trễ (`lag_1..28`, `roll_mean_7/28`, `roll_std_28`) đều dịch `shift(1)`. Chia tập nghiêm ngặt theo thời gian: `Train → Calib (42d) → Test (42d)`.
        - **Phân tầng đồng đều & quán vãng lai**: Bộ mô phỏng tạo đều trên 9 loại hình ẩm thực và giữ tỷ lệ quán không có đặt bàn trước (`res_adv = 0`) giống thực tế Recruit.
        """
    )

    genre_counts = raw_df.groupby("air_genre_name")["air_store_id"].nunique().reset_index(name="Số quán")
    st.dataframe(genre_counts, use_container_width=True)

    st.markdown("#### Phân tích độ nhạy Food Cost (25% / 35% / 45%)")
    sens_rows = []
    scen_te = results["scen_te"]
    for label, co_ratio in [("Food Cost thấp (25%)", 0.35), ("Cơ sở (35%)", 0.556), ("Food Cost cao (45%)", 0.80)]:
        cu_s = float(cu_underage)
        co_s = round(cu_s * co_ratio, -3)
        c_naive, c_p50, c_erdro = 0.0, 0.0, 0.0
        for i in range(len(test_df)):
            r = test_df.iloc[i]
            act = r["visitors"] * order_rate
            sv = scen_te[i]
            qn = r["pred_naive"] * order_rate
            qp = float(np.quantile(sv, 0.50) * order_rate)
            qe = solve_erdro_newsvendor(sv, int(r["holiday_flg"] or r["is_holiday_eve"]), cu_s, co_s, order_rate)
            for acc_name, qv in [("n", qn), ("p", qp), ("e", qe)]:
                cost_i = max(0.0, qv - act) * co_s + max(0.0, act - qv) * cu_s
                if acc_name == "n":
                    c_naive += cost_i
                elif acc_name == "p":
                    c_p50 += cost_i
                else:
                    c_erdro += cost_i
        sens_rows.append(
            {
                "Kịch bản": label,
                "Cu / Co (VND)": f"{cu_s:,.0f} / {co_s:,.0f}",
                "Naive (M VND)": c_naive / 1e6,
                "P50 (M VND)": c_p50 / 1e6,
                "ER-DRO v7 (M VND)": c_erdro / 1e6,
                "Tiết kiệm vs Naive": f"{(c_naive - c_erdro) / max(1.0, c_naive) * 100:.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(sens_rows), use_container_width=True)
