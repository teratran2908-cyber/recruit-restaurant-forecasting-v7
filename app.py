"""
Recruit Restaurant Forecasting & Stochastic Operations (v11-2 / 829 Stores)
Interactive Streamlit Decision Support System with:
- All 8 Recruit CSVs support (Air + HPG + store_id_relation + sample_submission) or Unbiased 829-Store Simulator
- Genre-specific & Size-tier (Nhỏ / Trung bình / Lớn) Unit Economics
- Weekly Base-Roster Staffing + Morning Call-in (up to 10:00 AM)
- Interactive 3-Day 1-Day vs 2-Day FIFO Inventory Simulator
- Bilingual (VI/EN) NLP Scenario Parser + Context-Aware Gating + ACQR + ER-DRO
"""

from __future__ import annotations

import gc
import io
import json
import os
import zipfile
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from data_loader import (
    ALL_CSV_FILES,
    CORE_CSV_FILES,
    generate_unbiased_synthetic_data,
    has_real_recruit_data,
    load_real_recruit_data,
)
from economics import (
    GENRE_PROFILES,
    SIZE_TIERS,
    assign_store_tiers_and_profiles,
    get_genre_profile,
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
    page_title="Recruit Operations | Dự báo & Tối ưu 829 Nhà hàng",
    page_icon="🍽️",
    layout="wide",
)

# ==============================================================================
# EDITORIAL CULINARY THEME (Taste Skill / Frontend Design)
# ==============================================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --bg-canvas: #FAF9F6;
        --bg-surface: #F2EFE9;
        --ink-primary: #1E242B;
        --ink-muted: #5B636B;
        --border-hair: #E4E0D8;
        --accent-terracotta: #C84B31;
        --accent-sage: #2E6F40;
    }

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--ink-primary);
    }

    .stApp {
        background-color: var(--bg-canvas);
    }

    section[data-testid="stSidebar"] {
        background-color: var(--bg-surface);
        border-right: 1px solid var(--border-hair);
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid var(--border-hair);
        border-radius: 6px;
        padding: 14px 16px;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.84rem;
        color: var(--ink-muted);
        font-weight: 500;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
        font-weight: 700;
        color: var(--ink-primary);
    }

    .stButton > button {
        background-color: #FFFFFF;
        color: var(--ink-primary);
        border: 1px solid var(--border-hair);
        border-radius: 6px;
        font-weight: 500;
        transition: border-color 0.15s ease, background-color 0.15s ease;
    }

    .stButton > button:hover {
        border-color: var(--accent-terracotta);
        color: var(--accent-terracotta);
        background-color: #FFFDFB;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        border-bottom: 1px solid var(--border-hair);
    }

    .stTabs [data-baseweb="tab"] {
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
        color: var(--ink-muted);
    }

    .stTabs [aria-selected="true"] {
        color: var(--accent-terracotta) !important;
        border-bottom-color: var(--accent-terracotta) !important;
    }

    .note-box {
        background-color: var(--bg-surface);
        border-left: 3px solid var(--accent-terracotta);
        padding: 12px 16px;
        border-radius: 0 6px 6px 0;
        margin: 8px 0 16px 0;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Đang sinh dữ liệu mô phỏng phân tầng không thiên lệch...")
def prepare_synthetic_dataset(n_stores: int, n_days: int, seed: int, walkin_frac: float):
    raw_df, meta = generate_unbiased_synthetic_data(
        n_stores=n_stores,
        n_days=n_days,
        seed=seed,
        walkin_store_frac=walkin_frac,
    )
    raw_df = assign_store_tiers_and_profiles(raw_df)
    feat_df = build_features(raw_df)
    del raw_df
    gc.collect()
    return feat_df, meta


@st.cache_resource(show_spinner="Đang huấn luyện mô hình Context-Aware Gating, ACQR & tối ưu ER-DRO...")
def run_full_pipeline(
    df: pd.DataFrame,
    use_genre_economics: bool,
    global_cu: float,
    global_co: float,
    global_attach: float,
    guests_per_staff: float,
    wage_fixed: float,
    wage_callin: float,
    penalty_under: float,
    cvar_lambda: float,
    n_scenarios: int = 100,
):
    ECON["cu_underage"] = global_cu
    ECON["co_overage"] = global_co
    ECON["order_rate"] = global_attach
    ECON["guests_per_staff"] = guests_per_staff
    ECON["wage_fixed"] = wage_fixed
    ECON["wage_callin"] = wage_callin
    ECON["penalty_under"] = penalty_under
    ECON["cvar_lambda"] = cvar_lambda
    global_crit = global_cu / (global_cu + global_co)

    max_date = df["visit_date"].max()
    test_start = max_date - pd.Timedelta(days=41)
    calib_start = test_start - pd.Timedelta(days=42)

    train_df = df[df["visit_date"] < calib_start].copy()
    calib_df = df[(df["visit_date"] >= calib_start) & (df["visit_date"] < test_start)].copy()
    test_df = df[df["visit_date"] >= test_start].copy()

    gating = ContextAwareGatingEnsemble().fit(train_df, calib_df)
    y_hat_cal = gating.predict(calib_df)
    y_hat_te = gating.predict(test_df)

    q_models = fit_quantile_models(train_df, quantiles=(0.10, 0.50, global_crit, 0.90))
    test_acqr = adaptive_conformal_cqr(calib_df, test_df, q_models, alpha_target=0.20, gamma=0.05)

    test_acqr["qstar_raw"] = q_models[global_crit].predict(test_acqr[FEATURE_COLS].values)
    test_acqr["pred_gating"] = np.expm1(y_hat_te)
    test_acqr["pred_naive"] = np.expm1(test_acqr["same_dow_mean_4w"].values)
    test_acqr["pred_q10_raw"] = np.expm1(test_acqr["q10_raw"].values)
    test_acqr["pred_q90_raw"] = np.expm1(test_acqr["q90_raw"].values)

    scen_te = build_heteroscedastic_ersaa_scenarios(
        calib_df, test_df, y_hat_cal, y_hat_te, n_scenarios=n_scenarios
    ).astype(np.float32)

    # Vectorized 42-day evaluation (scales cleanly to 829 stores / ~34,000 rows)
    if use_genre_economics and "unit_price" in test_acqr.columns:
        cu_vec = (test_acqr["unit_price"] - test_acqr["unit_cost"]).to_numpy()
        co_vec = test_acqr["unit_cost"].to_numpy()
        rate_vec = test_acqr["attach_rate"].to_numpy()
    else:
        cu_vec = np.full(len(test_acqr), global_cu)
        co_vec = np.full(len(test_acqr), global_co)
        rate_vec = np.full(len(test_acqr), global_attach)

    actual_dish = test_acqr["visitors"].to_numpy() * rate_vec
    q_base_vec = cu_vec / (cu_vec + co_vec)
    is_hol_vec = ((test_acqr["holiday_flg"].to_numpy() == 1) | (test_acqr["is_holiday_eve"].to_numpy() == 1))
    eps_vec = np.where(is_hol_vec, 0.25, 0.08)
    q_dro_vec = np.minimum(0.95, q_base_vec + eps_vec * (1.0 - q_base_vec) * 0.65)

    q_naive = test_acqr["pred_naive"].to_numpy() * rate_vec
    q_p50 = np.quantile(scen_te, 0.50, axis=1) * rate_vec
    # Per-row quantile for ER-SAA & ER-DRO
    scen_sorted = np.sort(scen_te, axis=1)
    idx_saa = np.clip((q_base_vec * (n_scenarios - 1)).astype(int), 0, n_scenarios - 1)
    idx_dro = np.clip((q_dro_vec * (n_scenarios - 1)).astype(int), 0, n_scenarios - 1)
    rows_idx = np.arange(len(test_acqr))
    q_ersaa = scen_sorted[rows_idx, idx_saa] * rate_vec
    q_erdro = scen_sorted[rows_idx, idx_dro] * rate_vec

    def _inv_loss(q_ord):
        return np.maximum(0.0, q_ord - actual_dish) * co_vec + np.maximum(0.0, actual_dish - q_ord) * cu_vec

    c_inv_naive = _inv_loss(q_naive)
    c_inv_p50 = _inv_loss(q_p50)
    c_inv_saa = _inv_loss(q_ersaa)
    c_inv_dro = _inv_loss(q_erdro)

    inv_costs = {
        "naive": float(c_inv_naive.sum()),
        "p50": float(c_inv_p50.sum()),
        "ersaa_v6": float(c_inv_saa.sum()),
        "erdro_v7": float(c_inv_dro.sum()),
    }

    # Vectorized Weekly Base-Roster + Morning Call-in (up to 10:00 AM) Staffing
    visitors_arr = test_acqr["visitors"].to_numpy()
    req_actual = np.ceil(visitors_arr / guests_per_staff).astype(int)
    x_naive = np.maximum(ECON["min_staff"], np.ceil(test_acqr["pred_naive"].to_numpy() / guests_per_staff).astype(int))
    u_naive = np.maximum(0, req_actual - x_naive)
    c_staff_naive = x_naive * wage_fixed + u_naive * penalty_under

    # Base roster x_v7 anchored to high-quantile / CVaR-protected weekly expectation
    scen_mean = scen_te.mean(axis=1)
    scen_q80 = np.quantile(scen_te, 0.80, axis=1)
    x_v7 = np.maximum(ECON["min_staff"], np.ceil((0.65 * scen_mean + 0.35 * scen_q80) / guests_per_staff).astype(int))
    res_morn_arr = test_acqr["res_morning"].to_numpy()
    expected_req_morn = np.ceil((scen_mean + 0.35 * res_morn_arr) / guests_per_staff).astype(int)
    r_morn = np.clip(expected_req_morn - x_v7, 0, ECON["max_callin"])
    u_v7 = np.maximum(0, req_actual - x_v7 - r_morn)
    c_staff_v7 = x_v7 * wage_fixed + r_morn * wage_callin + u_v7 * penalty_under

    staff_costs = {
        "naive": float(c_staff_naive.sum()),
        "cvar_v7_realistic": float(c_staff_v7.sum()),
    }

    test_acqr["q_erdro"] = q_erdro
    test_acqr["q_ersaa"] = q_ersaa
    test_acqr["x_v7"] = x_v7
    test_acqr["r_morn"] = r_morn
    test_acqr["cost_inv_naive"] = c_inv_naive
    test_acqr["cost_inv_erdro"] = c_inv_dro
    test_acqr["cost_staff_naive"] = c_staff_naive
    test_acqr["cost_staff_v7"] = c_staff_v7

    calib_compact = calib_df.tail(5000).copy()
    del train_df, calib_df, test_df, scen_te, scen_sorted
    gc.collect()

    return {
        "calib_df": calib_compact,
        "test_df": test_acqr,
        "gating": gating,
        "q_models": q_models,
        "inv_costs": inv_costs,
        "staff_costs": staff_costs,
        "crit_fractile": global_crit,
    }


def style_fig(fig: go.Figure, height: int = 340, show_legend: bool = True) -> go.Figure:
    """Apply clean, overlap-free light editorial styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E242B", family="Plus Jakarta Sans, sans-serif", size=12),
        title=None,
        showlegend=show_legend,
        hovermode="x unified",
        margin=dict(l=44, r=20, t=20, b=52 if show_legend else 36),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(color="#1E242B", size=12),
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E4E0D8", tickfont=dict(color="#1E242B"), title_font=dict(color="#1E242B"))
    fig.update_yaxes(gridcolor="#F2EFE9", linecolor="#E4E0D8", tickfont=dict(color="#1E242B"), title_font=dict(color="#1E242B"))
    return fig


PLOT_CFG = {"displayModeBar": False}


def build_action_recommendations(
    store_id: str,
    profile,
    tier_name: str,
    tier_limits: dict,
    y_pred: float,
    acqr_lo: float,
    acqr_hi: float,
    q_1d: float,
    q_2d: float,
    q_erdro: float,
    q_ersaa: float,
    x_staff: int,
    r_callin: int,
    guests_per_staff: float,
    is_hol: int,
    is_eve: int,
    rain_mm: float,
    res_ratio: float,
    risk_mode: str,
) -> list[dict]:
    """Generate prioritized, actionable operational recommendations."""
    recs = []
    est_cost = q_erdro * profile.cost
    est_kg = q_1d * 0.35 + q_2d * 0.30
    cap_total = (x_staff + r_callin) * guests_per_staff
    load_pct = (y_pred / max(1.0, cap_total)) * 100.0

    # 1. Inventory & cold-storage check
    if est_cost > tier_limits["budget"] or est_kg > tier_limits["cold_kg"]:
        recs.append({
            "Mức độ": "Cảnh báo",
            "Hạng mục": "Ngân sách & Kho lạnh",
            "Đề xuất": (
                f"Tổng nhập dự kiến ({est_cost:,.0f} VND / {est_kg:.1f} kg) vượt trần quy mô {tier_name} "
                f"({tier_limits['budget']:,.0f} VND / {tier_limits['cold_kg']:.0f} kg). "
                f"Ưu tiên giữ đủ nhóm 2 ngày ({q_2d:.0f} suất) và cắt giảm bớt nhóm 1 ngày."
            ),
        })
    else:
        recs.append({
            "Mức độ": "Tối ưu",
            "Hạng mục": "Nhập nguyên liệu",
            "Đề xuất": (
                f"Nhập {q_1d:.0f} suất {profile.item_1d_name} (dùng trong ngày) và {q_2d:.0f} suất "
                f"{profile.item_2d_name} (hạn 2 ngày FIFO). Tổng chi phí vốn ~{est_cost:,.0f} VND, "
                f"chiếm {est_kg / tier_limits['cold_kg'] * 100:.0f}% sức chứa kho lạnh."
            ),
        })

    # 2. Staffing & peak capacity check
    if acqr_hi > cap_total:
        gap_staff = int(np.ceil((acqr_hi - cap_total) / guests_per_staff))
        recs.append({
            "Mức độ": "Lưu ý",
            "Hạng mục": "Nhân sự & Công suất",
            "Đề xuất": (
                f"Lịch tuần {x_staff} người + gọi sáng {r_callin} người (tải {load_pct:.0f}% ở mức dự báo). "
                f"Nếu khách chạm biên trên ACQR ({acqr_hi:.0f} khách), có thể thiếu ~{gap_staff} người sau 10h sáng."
            ),
        })
    else:
        recs.append({
            "Mức độ": "An toàn",
            "Hạng mục": "Nhân sự & Công suất",
            "Đề xuất": (
                f"Giữ {x_staff} nhân viên lịch tuần"
                + (f" và kích hoạt gọi thêm {r_callin} người trước 10h sáng." if r_callin > 0 else ", chưa cần gọi thêm ca sáng.")
                + f" Công suất tối đa {cap_total:.0f} khách đủ phủ cả biên trên ACQR."
            ),
        })

    # 3. Context / risk regime advice
    if is_hol or is_eve or res_ratio > 0.5:
        recs.append({
            "Mức độ": "Ưu tiên duyệt",
            "Hạng mục": "Ngữ cảnh biến động",
            "Đề xuất": (
                "Phát hiện tín hiệu ngày lễ hoặc đặt bàn cao (res_ratio > 0.5): hệ thống đã tự động "
                f"tăng biên bảo thủ ER-DRO (+{max(0.0, q_erdro - q_ersaa):.0f} suất so với ER-SAA). "
                "Quản lý nên kiểm tra lại đơn đặt bàn lúc 9h30 sáng."
            ),
        })
    elif rain_mm >= 10.0:
        recs.append({
            "Mức độ": "Điều chỉnh thời tiết",
            "Hạng mục": "Mưa lớn",
            "Đề xuất": (
                f"Mưa {rain_mm:.0f} mm làm giảm khách vãng lai; mô hình đã hạ dự báo điểm và "
                "siết lượng hàng 1 ngày để hạn chế hủy cuối ngày."
            ),
        })
    elif risk_mode == "conservative":
        recs.append({
            "Mức độ": "Chế độ An toàn",
            "Hạng mục": "Ưu tiên tránh thiếu",
            "Đề xuất": "Đang bật chế độ ưu tiên tránh hết món — cân nhắc nhập sát mức ER-DRO thay vì trung vị P50.",
        })

    return recs


def compute_gating_probs(gating: ContextAwareGatingEnsemble, df_row: pd.DataFrame) -> np.ndarray:
    C = gating._context_matrix(df_row)
    logits = C @ gating.gate_weights
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs[0]


# ==============================================================================
# SIDEBAR: DATA SOURCE (ALL 8 CSVs / 829 STORES / NOTEBOOK) & ECONOMICS
# ==============================================================================
st.sidebar.title("Cấu hình dữ liệu & Kinh tế")

default_data_dir = os.path.join(os.path.dirname(__file__), "data")
default_app_csv = os.path.join(os.path.dirname(__file__), "outputs_v7_all_stores", "app_data.csv")
cache_panel_path = os.path.join(default_data_dir, "cached_real_panel.pkl.gz")
cache_meta_path = os.path.join(default_data_dir, "cached_real_meta.json")
has_local_csv = has_real_recruit_data(default_data_dir)
has_cached_upload = os.path.isfile(cache_panel_path) and os.path.isfile(cache_meta_path)
has_notebook_csv = os.path.isfile(default_app_csv)

data_mode = st.sidebar.radio(
    "Nguồn dữ liệu đầu vào",
    options=[
        "Mô phỏng 829 quán (Không thiên lệch)",
        "Dữ liệu Recruit thật (Tất cả 8 file CSV)",
        "Kết quả xuất từ Notebook (app_data.csv)",
    ],
    index=2 if has_notebook_csv else (1 if (has_local_csv or has_cached_upload) else 0),
)

raw_df = None
feat_df = None
notebook_df = None
data_meta = {}

if data_mode == "Kết quả xuất từ Notebook (app_data.csv)":
    up_app = st.sidebar.file_uploader("Upload app_data.csv (từ recruit_pipeline_v11-2)", type=["csv"], key="up_app_csv")
    if up_app is not None:
        notebook_df = pd.read_csv(up_app, parse_dates=["date"])
    elif has_notebook_csv:
        notebook_df = pd.read_csv(default_app_csv, parse_dates=["date"])

    if notebook_df is not None:
        data_meta = {
            "source": "Notebook Export (recruit_pipeline_v11-2.ipynb)",
            "n_stores": int(notebook_df["air_store_id"].nunique()),
            "n_rows": int(len(notebook_df)),
            "date_min": str(notebook_df["date"].min().date()),
            "date_max": str(notebook_df["date"].max().date()),
            "walkin_only_stores": int((notebook_df.groupby("air_store_id")["res_total"].sum() == 0).sum()) if "res_total" in notebook_df else 0,
        }
    else:
        st.sidebar.info("Chưa có app_data.csv. Đang hiển thị bộ mô phỏng 829 quán.")
        raw_df, feat_df, data_meta = None, *prepare_synthetic_dataset(829, 180, 42, 0.35)

elif data_mode == "Dữ liệu Recruit thật (Tất cả 8 file CSV)":
    st.sidebar.caption("Chọn cùng lúc tối đa 8 file CSV (hoặc 1 file .zip) — dữ liệu sẽ được lưu lại để không cần upload lại khi F5.")
    use_all_829 = st.sidebar.checkbox("Chạy toàn bộ 829 quán (không lọc 45 quán)", value=True)
    max_stores = None if use_all_829 else st.sidebar.slider("Số lượng quán lấy mẫu phân tầng", 45, 500, 150, 15)
    sample_seed = st.sidebar.number_input("Seed lấy mẫu", min_value=1, max_value=9999, value=42)

    if has_local_csv:
        raw_df, data_meta = load_real_recruit_data(data_dir=default_data_dir, max_stores=max_stores, seed=int(sample_seed))
        raw_df = assign_store_tiers_and_profiles(raw_df)
        feat_df = build_features(raw_df)
    else:
        multi_files = st.sidebar.file_uploader(
            "Kéo thả hoặc chọn 1 lần cả 8 file CSV (hoặc .zip)",
            type=["csv", "zip"],
            accept_multiple_files=True,
            key="up_multi_recruit",
        )
        if multi_files:
            uploaded = {}
            for uf in multi_files:
                uname = os.path.basename(uf.name)
                if uname.lower().endswith(".zip"):
                    with zipfile.ZipFile(uf) as zf:
                        for zname in zf.namelist():
                            bname = os.path.basename(zname)
                            if bname in ALL_CSV_FILES:
                                uploaded[bname] = io.BytesIO(zf.read(zname))
                elif uname in ALL_CSV_FILES:
                    uploaded[uname] = uf

            if all(uploaded.get(f) is not None for f in CORE_CSV_FILES):
                raw_df, data_meta = load_real_recruit_data(uploaded_files=uploaded, max_stores=max_stores, seed=int(sample_seed))
                raw_df = assign_store_tiers_and_profiles(raw_df)
                feat_df = build_features(raw_df)
                # Persist processed dataset so F5 page reloads don't require re-uploading
                os.makedirs(default_data_dir, exist_ok=True)
                raw_df.to_pickle(cache_panel_path, compression="gzip")
                with open(cache_meta_path, "w", encoding="utf-8") as mf:
                    json.dump(data_meta, mf, ensure_ascii=False)
                st.sidebar.success(f"Đã nạp & lưu {len(uploaded)} file ({data_meta['n_stores']} quán). Lần sau F5 không cần upload lại.")
            else:
                missing = [f for f in CORE_CSV_FILES if f not in uploaded]
                st.sidebar.warning(f"Còn thiếu file bắt buộc: {', '.join(missing)}. Đang chạy tạm bộ mô phỏng 829 quán.")
                raw_df, feat_df, data_meta = None, *prepare_synthetic_dataset(829, 180, 42, 0.35)
        elif has_cached_upload:
            raw_df = pd.read_pickle(cache_panel_path, compression="gzip")
            with open(cache_meta_path, "r", encoding="utf-8") as mf:
                data_meta = json.load(mf)
            feat_df = build_features(raw_df)
            st.sidebar.success(f"Đang dùng dữ liệu đã lưu ({data_meta.get('source', 'CSV')}).")
            if st.sidebar.button("Xóa dữ liệu đã lưu để upload bộ mới"):
                for p in (cache_panel_path, cache_meta_path):
                    if os.path.isfile(p):
                        os.remove(p)
                st.rerun()
        else:
            st.sidebar.info("Chọn 1 lần các file CSV (tối thiểu 4 file Air cốt lõi) để chạy dữ liệu thật. Đang hiển thị tạm bộ mô phỏng 829 quán.")
            raw_df, feat_df, data_meta = None, *prepare_synthetic_dataset(829, 180, 42, 0.35)
else:
    sim_stores = st.sidebar.slider("Số nhà hàng mô phỏng", 45, 829, 829, 45)
    sim_days = st.sidebar.slider("Số ngày lịch sử mỗi quán", 160, 360, 180, 20)
    walkin_frac = st.sidebar.slider("Tỷ lệ quán vãng lai (0 đặt trước)", 0.0, 0.7, 0.35, 0.05)
    sim_seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=42)
    raw_df, feat_df, data_meta = None, *prepare_synthetic_dataset(sim_stores, sim_days, int(sim_seed), walkin_frac)

st.sidebar.markdown("---")
st.sidebar.subheader("Giả định Kinh tế & Quy mô quán")
use_genre_econ = st.sidebar.checkbox("Phân nhóm theo Loại hình & Quy mô (Nhỏ/TB/Lớn)", value=True)
order_rate = st.sidebar.slider("Tỷ lệ gọi món chính mặc định", 0.50, 1.00, 0.75, 0.05)
cu_underage = st.sidebar.number_input("Thiệt hại thiếu 1 suất mặc định (VND)", 20_000, 250_000, 90_000, 5_000)
co_overage = st.sidebar.number_input("Giá vốn / hủy 1 suất mặc định (VND)", 10_000, 150_000, 50_000, 5_000)

with st.sidebar.expander("Tham số Nhân sự (Lịch tuần + Gọi sáng)"):
    guests_per_staff = st.slider("Công suất 1 nhân viên (khách/ca)", 8, 25, 15, 1)
    wage_fixed = st.number_input("Lương ca cố định (VND)", 100_000, 500_000, 250_000, 10_000)
    wage_callin = st.number_input("Lương gọi khẩn cấp đến 10h sáng (VND)", 150_000, 700_000, 400_000, 10_000)
    penalty_under = st.number_input("Phạt thiếu 1 nhân viên (VND)", 200_000, 1_200_000, 600_000, 50_000)
    cvar_lambda = st.slider("Trọng số rủi ro đuôi CVaR (λ)", 0.0, 0.60, 0.20, 0.05)

# ==============================================================================
# NOTEBOOK EXPORT MODE (if app_data.csv loaded)
# ==============================================================================
if notebook_df is not None:
    st.title("Trợ lý Nhập hàng & Xếp ca — Kết quả Notebook v11-2")
    st.caption(
        f"Nguồn: {data_meta['source']} · {data_meta['n_stores']} quán · {data_meta['date_min']} đến {data_meta['date_max']}"
    )
    store_pick = st.sidebar.selectbox("Chọn quán", sorted(notebook_df["air_store_id"].unique()))
    sdf_nb = notebook_df[notebook_df["air_store_id"] == store_pick].sort_values("date").reset_index(drop=True)
    day_pick = st.sidebar.selectbox("Ngày quyết định", sdf_nb["date"].dt.date)
    row_nb = sdf_nb.loc[sdf_nb["date"].dt.date == day_pick].iloc[0]

    nb_t1, nb_t2 = st.tabs(["Phiếu quyết định trong ngày", "Hiệu quả tích lũy"])
    with nb_t1:
        a, b, c = st.columns(3)
        a.metric("Khách dự báo", f"{row_nb.get('expected_guests', row_nb.get('p50_guests', 0)):.0f}", f"Khoảng ACI: {row_nb['aci_lo']:.0f} – {row_nb['aci_hi']:.0f}", delta_color="off")
        b.metric("Suất 1 ngày / 2 ngày", f"{row_nb.get('order_1d', 0):.0f} / {row_nb.get('buy_2d', 0):.0f}")
        c.metric("Ca trực (Trưa / Tối)", f"{row_nb.get('staff_lunch', 0):.0f} / {row_nb.get('staff_dinner', 0):.0f}")
        st.dataframe(sdf_nb.tail(14), use_container_width=True)
    with nb_t2:
        if "loss_manual" in sdf_nb.columns and "loss_model" in sdf_nb.columns:
            saved_cum = (sdf_nb["loss_manual"] - sdf_nb["loss_model"]).cumsum()
            st.metric("Tiết kiệm cộng dồn", f"{saved_cum.iloc[-1]:,.0f} VND")
            st.line_chart(saved_cum)
    st.stop()

# ==============================================================================
# MAIN PIPELINE EXECUTION (829 STORES)
# ==============================================================================
results = run_full_pipeline(
    feat_df,
    bool(use_genre_econ),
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
st.title("Hệ thống Dự báo Nhu cầu & Tối ưu Vận hành Nhà hàng")
st.markdown(
    f"Đang vận hành trên **{data_meta.get('n_stores', 0):,} quán** "
    f"({data_meta.get('walkin_only_stores', 0):,} quán vãng lai hoàn toàn) · "
    f"Nguồn: `{data_meta.get('source', 'N/A')}` · "
    f"Chuỗi ngày: `{data_meta.get('date_min', '')}` → `{data_meta.get('date_max', '')}`"
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Trợ lý Quyết định (NLP & What-If)",
        "Mô phỏng Tồn kho 3 ngày (1D vs 2D FIFO)",
        "Benchmark 42 ngày Out-of-Sample",
        "Chẩn đoán 829 Quán & Quy mô",
        "Giả định, Giới hạn & Độ nhạy",
    ]
)

# ==============================================================================
# TAB 1: NLP QUERY + REAL-TIME DECISION SIMULATOR
# ==============================================================================
with tab1:
    st.subheader("Mô phỏng quyết định theo ngữ cảnh ngôn ngữ tự nhiên")
    st.write(
        "Nhập tình huống thực tế của cửa hàng; hệ thống bóc tách tham số, cập nhật trọng số mô hình "
        "và đề xuất lượng nhập hàng theo từng loại hình quán."
    )

    col_q1, col_q2, col_q3 = st.columns(3)
    preset_query = ""
    if col_q1.button("Cuối tuần mưa lớn ở quán Izakaya, đặt bàn tăng mạnh"):
        preset_query = "Cuối tuần mưa lớn ở quán Izakaya, đặt bàn tăng mạnh, cần an toàn tránh thiếu"
    if col_q2.button("Ngày lễ tại Cafe, nhiều khách buổi sáng"):
        preset_query = "Ngày lễ Golden Week tại Cafe, buổi sáng tăng, ít đặt bàn trước"
    if col_q3.button("Đêm trước lễ Italian/French, tối ưu chi phí"):
        preset_query = "Đêm trước lễ ở quán Italian/French, đặt bàn tăng, tối ưu chi phí"

    user_query = st.text_input(
        "Câu hỏi / Kịch bản vận hành (Tiếng Việt hoặc English):",
        value=preset_query or "Cuối tuần mưa nhẹ ở quán Izakaya, đặt bàn tăng",
    )
    parsed = parse_operational_query(user_query)

    with st.expander("Cấu trúc ý định đã trích xuất (NLP Intent)", expanded=True):
        st.info(parsed.summary)
        st.json(parsed.to_dict())

    matching_stores = test_df[test_df["air_genre_name"] == parsed.genre]["air_store_id"].unique()
    if len(matching_stores) == 0:
        matching_stores = test_df["air_store_id"].unique()

    c1, c2, c3, c4 = st.columns(4)
    sel_store = c1.selectbox("Chọn nhà hàng mẫu", sorted(matching_stores))
    store_rows = test_df[test_df["air_store_id"] == sel_store]
    base_row = store_rows.iloc[-1:].copy()
    store_genre = str(base_row["air_genre_name"].iloc[0])
    store_tier = str(base_row["size_tier"].iloc[0]) if "size_tier" in base_row else "Trung bình"
    profile = get_genre_profile(store_genre)
    tier_limits = SIZE_TIERS.get(store_tier, SIZE_TIERS["Trung bình"])

    is_wknd_in = c2.checkbox("Cuối tuần (Thứ 6 / Thứ 7)", value=bool(parsed.is_weekend))
    is_hol_in = c3.checkbox("Ngày lễ (Holiday)", value=bool(parsed.holiday_flg))
    is_eve_in = c4.checkbox("Đêm trước lễ", value=bool(parsed.is_holiday_eve))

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
        "Đặt bàn phát sinh buổi sáng (đến 10h)",
        0.0,
        max(20.0, base_morn * 3.0),
        float(min(max(20.0, base_morn * 3.0), max(0.0, base_morn * parsed.res_morning_multiplier))),
        0.5,
    )

    base_row["is_weekend"] = int(is_wknd_in)
    base_row["holiday_flg"] = int(is_hol_in)
    base_row["is_holiday_eve"] = int(is_eve_in)
    base_row["rain_mm"] = float(rain_in)
    base_row["res_adv"] = float(res_adv_in)
    base_row["res_morning"] = float(res_morn_in)
    base_row["res_adv_log"] = np.log1p(res_adv_in)
    base_row["res_ratio"] = res_adv_in / (np.expm1(float(base_row["roll_mean_28"].iloc[0])) + 1.0)

    y_log_pred = float(gating.predict(base_row)[0])
    y_pred_guests = float(np.expm1(y_log_pred))
    y_naive_guests = float(np.expm1(base_row["same_dow_mean_4w"].iloc[0]))
    gate_probs = compute_gating_probs(gating, base_row)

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

    y_hat_cal = gating.predict(calib_df)
    scen_single = build_heteroscedastic_ersaa_scenarios(
        calib_df, base_row, y_hat_cal, np.array([y_log_pred]), n_scenarios=300
    )[0]

    eff_cu = (profile.price - profile.cost) if use_genre_econ else float(cu_underage)
    eff_co = profile.cost if use_genre_econ else float(co_overage)
    eff_rate = profile.attach_rate if use_genre_econ else float(order_rate)
    eff_share2d = profile.share_2d if use_genre_econ else 0.40

    q_erdro_single = solve_erdro_newsvendor(
        scen_single, int(is_hol_in or is_eve_in), eff_cu, eff_co, eff_rate
    )
    q_ersaa_single = float(np.quantile(scen_single, eff_cu / (eff_cu + eff_co)) * eff_rate)
    q_1d = q_erdro_single * (1.0 - eff_share2d)
    q_2d = q_erdro_single * eff_share2d

    x_staff_single, _ = solve_twostage_cvar_staffing(scen_single, float(res_morn_in), realistic_morning=True)
    exp_req_morn = np.ceil((np.mean(scen_single) + 0.35 * res_morn_in) / guests_per_staff)
    r_callin_single = int(np.clip(exp_req_morn - x_staff_single, 0, ECON["max_callin"]))

    st.markdown(
        f"<div class='note-box'><b>Hồ sơ quán {sel_store}:</b> {profile.label_vi} · "
        f"Quy mô <b>{store_tier}</b> (Ngân sách {tier_limits['budget']:,.0f} VND · Kho lạnh {tier_limits['cold_kg']:.0f} kg) · "
        f"Tỷ lệ gọi món {eff_rate*100:.0f}% ({profile.item_1d_name} {(1-eff_share2d)*100:.0f}% / {profile.item_2d_name} {eff_share2d*100:.0f}%).</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dự báo khách (Gating)", f"{y_pred_guests:.1f}", f"{y_pred_guests - y_naive_guests:+.1f} vs Naive")
    m2.metric("Khoảng bất định ACQR 80%", f"[{acqr_lo:.0f} – {acqr_hi:.0f}]", f"Độ rộng {acqr_hi - acqr_lo:.0f} khách")
    m3.metric("Nhập hàng ER-DRO (1D / 2D)", f"{q_1d:.0f} / {q_2d:.0f} suất", f"Tổng {q_erdro_single:.0f} vs ER-SAA {q_ersaa_single:.0f}")
    m4.metric("Nhân sự (Lịch tuần + Gọi 10h)", f"{x_staff_single} + {r_callin_single} người", f"Phục vụ tối đa {(x_staff_single + r_callin_single) * guests_per_staff:.0f} khách")

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        with st.container(border=True):
            st.markdown("**Phân bổ trọng số Context-Aware Gating**")
            st.caption("Tỷ trọng đóng góp của từng mô hình thành phần theo ngữ cảnh hiện tại.")
            model_names = ["HGB-L2", "HGB-L1", "Ridge (Ngoại suy)", "Same-DOW Naive"]
            fig_gate = px.bar(
                x=model_names,
                y=gate_probs * 100,
                labels={"x": "Mô hình thành phần", "y": "Trọng số (%)"},
                text=np.round(gate_probs * 100, 1),
                color_discrete_sequence=["#C84B31"],
            )
            fig_gate.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont=dict(color="#1E242B"))
            y_gate_max = min(105.0, max(45.0, float(np.max(gate_probs * 100)) * 1.28))
            fig_gate.update_layout(yaxis_range=[0, y_gate_max], bargap=0.28)
            st.plotly_chart(style_fig(fig_gate, 320, show_legend=False), use_container_width=True, config=PLOT_CFG)

    with g_col2:
        with st.container(border=True):
            st.markdown("**Phân phối 300 kịch bản nhu cầu & Ngưỡng đặt hàng**")
            st.caption("Đường đứt: ER-SAA (kỳ vọng) · Đường liền: ER-DRO (bảo vệ rủi ro đuôi).")
            scen_dishes = scen_single * eff_rate
            p2, p98 = np.percentile(scen_dishes, [2, 98])
            scen_trimmed = scen_dishes[(scen_dishes >= p2) & (scen_dishes <= p98)]
            counts, edges = np.histogram(scen_trimmed if len(scen_trimmed) > 5 else scen_dishes, bins=18)
            centers = 0.5 * (edges[:-1] + edges[1:])
            max_y = float(counts.max()) if len(counts) else 10.0
            x_lo = max(0.0, min(float(p2), q_ersaa_single, q_erdro_single) * 0.88)
            x_hi = max(float(p98), q_ersaa_single, q_erdro_single) * 1.08

            fig_scen = go.Figure()
            fig_scen.add_trace(go.Bar(x=centers, y=counts, name="Kịch bản nhu cầu", marker_color="#6B7280", opacity=0.82))
            fig_scen.add_trace(go.Scatter(
                x=[q_ersaa_single, q_ersaa_single], y=[0, max_y * 1.08],
                mode="lines", name=f"ER-SAA: {q_ersaa_single:.0f} suất",
                line=dict(color="#D97706", width=2.5, dash="dash"),
            ))
            fig_scen.add_trace(go.Scatter(
                x=[q_erdro_single, q_erdro_single], y=[0, max_y * 1.08],
                mode="lines", name=f"ER-DRO: {q_erdro_single:.0f} suất",
                line=dict(color="#C84B31", width=3),
            ))
            fig_scen.update_layout(
                xaxis_title="Nhu cầu món chính (suất)",
                yaxis_title="Số kịch bản",
                xaxis_range=[x_lo, x_hi],
                bargap=0.06,
            )
            st.plotly_chart(style_fig(fig_scen, 320, show_legend=True), use_container_width=True, config=PLOT_CFG)

    # Actionable Recommendation Panel
    with st.container(border=True):
        st.markdown("**Phiếu Đề Xuất Vận Hành Tự Động**")
        recs = build_action_recommendations(
            store_id=sel_store,
            profile=profile,
            tier_name=store_tier,
            tier_limits=tier_limits,
            y_pred=y_pred_guests,
            acqr_lo=acqr_lo,
            acqr_hi=acqr_hi,
            q_1d=q_1d,
            q_2d=q_2d,
            q_erdro=q_erdro_single,
            q_ersaa=q_ersaa_single,
            x_staff=x_staff_single,
            r_callin=r_callin_single,
            guests_per_staff=float(guests_per_staff),
            is_hol=int(is_hol_in),
            is_eve=int(is_eve_in),
            rain_mm=float(rain_in),
            res_ratio=float(base_row["res_ratio"].iloc[0]),
            risk_mode=parsed.risk_mode,
        )
        st.dataframe(pd.DataFrame(recs), hide_index=True, use_container_width=True)
        ticket_df = pd.DataFrame([{
            "air_store_id": sel_store,
            "genre": store_genre,
            "size_tier": store_tier,
            "forecast_guests": round(y_pred_guests, 1),
            "acqr_lo": round(acqr_lo, 1),
            "acqr_hi": round(acqr_hi, 1),
            "order_1d": int(np.ceil(q_1d)),
            "order_2d": int(np.ceil(q_2d)),
            "staff_weekly": x_staff_single,
            "staff_callin_10am": r_callin_single,
        }])
        st.download_button(
            "Tải phiếu đề xuất (CSV)",
            data=ticket_df.to_csv(index=False).encode("utf-8-sig"),
            file_name=f"de_xuat_{sel_store}.csv",
            mime="text/csv",
        )

# ==============================================================================
# TAB 2: INTERACTIVE 3-DAY FIFO INVENTORY SIMULATOR
# ==============================================================================
with tab2:
    st.subheader("Mô phỏng nhập hàng & xử lý tồn kho qua 3 ngày (1 ngày vs 2 ngày FIFO)")
    st.write(
        "Minh họa cách mô hình tách nhóm nguyên liệu dùng trong ngày (không chuyển tồn) và "
        "nhóm nguyên liệu hạn 2 ngày (xuất kho theo nguyên tắc FIFO — dùng hàng cũ trước)."
    )

    s1, s2, s3 = st.columns(3)
    sim_fc_guests = s1.number_input("Dự báo mỗi ngày (khách)", 20, 300, 100, 5)
    sim_attach = s2.slider("Tỷ lệ gọi nhóm món tối ưu (%)", 40, 100, 85, 5) / 100.0
    sim_share2d = s3.slider("Tỷ trọng nhóm hạn 2 ngày (%)", 10, 80, 40, 5) / 100.0

    d1, d2, d3 = st.columns(3)
    g_day1 = d1.number_input("Khách thực tế Ngày 1", 10, 400, 88, 1)
    g_day2 = d2.number_input("Khách thực tế Ngày 2", 10, 400, 118, 1)
    g_day3 = d3.number_input("Khách thực tế Ngày 3", 10, 400, 103, 1)

    target_total = round(sim_fc_guests * sim_attach)
    target_2d = round(target_total * sim_share2d)
    target_1d = target_total - target_2d

    rows_1d, rows_2d = [], []
    old_stock = 0
    for day_idx, actual_g in enumerate([g_day1, g_day2, g_day3], start=1):
        need_total = round(actual_g * sim_attach)
        need_2d = round(need_total * sim_share2d)
        need_1d = need_total - need_2d

        # 1-day: no carryover
        waste_1d = max(0, target_1d - need_1d)
        short_1d = max(0, need_1d - target_1d)
        rows_1d.append({
            "Ngày": f"Ngày {day_idx}",
            "Khách thực tế": actual_g,
            "Nhu cầu 1D": need_1d,
            "Nhập mới": target_1d,
            "Dư / Hủy cuối ngày": waste_1d,
            "Thiếu": short_1d,
        })

        # 2-day FIFO: order up to target_2d, use old_stock first
        buy_2d = max(0, target_2d - old_stock)
        used_old = min(old_stock, need_2d)
        rem_need = max(0, need_2d - used_old)
        used_new = min(buy_2d, rem_need)
        short_2d = max(0, rem_need - used_new)
        end_stock = buy_2d - used_new  # unused old_stock expires at end of day 2
        rows_2d.append({
            "Ngày": f"Ngày {day_idx}",
            "Tồn cũ đầu ngày": old_stock,
            "Nhập mới (đạt mục tiêu)": buy_2d,
            "Nhu cầu 2D": need_2d,
            "Dùng hàng cũ": used_old,
            "Dùng hàng mới": used_new,
            "Tồn cuối ngày (chuyển FIFO)": end_stock,
            "Thiếu": short_2d,
        })
        old_stock = end_stock

    st.markdown(f"**Mục tiêu mỗi ngày:** `{target_1d}` suất nhóm 1 ngày + tồn mục tiêu `{target_2d}` suất nhóm 2 ngày (phần còn lại `{100 - int(sim_attach*100)}%` khách gọi đồ uống / món khác ngoài phạm vi tối ưu).")
    c_tbl1, c_tbl2 = st.columns(2)
    with c_tbl1:
        st.markdown("**Nhóm nguyên liệu dùng trong ngày (Không chuyển tồn)**")
        st.dataframe(pd.DataFrame(rows_1d), hide_index=True, use_container_width=True)
    with c_tbl2:
        st.markdown("**Nhóm nguyên liệu hạn 2 ngày (FIFO — Dùng hàng cũ trước)**")
        st.dataframe(pd.DataFrame(rows_2d), hide_index=True, use_container_width=True)

# ==============================================================================
# TAB 3: 42-DAY OUT-OF-SAMPLE BENCHMARK
# ==============================================================================
with tab3:
    st.subheader(f"Đối chứng Out-of-Sample 42 ngày cuối trên {data_meta.get('n_stores', 0):,} quán")

    y_true = test_df["visitors"].to_numpy()
    rmsle_naive = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_naive"].to_numpy())) ** 2)))
    rmsle_gating = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_gating"].to_numpy())) ** 2)))

    cov_raw = float(np.mean((y_true >= test_df["pred_q10_raw"].to_numpy()) & (y_true <= test_df["pred_q90_raw"].to_numpy())))
    cov_acqr = float(np.mean((y_true >= test_df["acqr_lo"].to_numpy()) & (y_true <= test_df["acqr_hi"].to_numpy())))
    width_acqr = float(np.mean(test_df["acqr_hi"].to_numpy() - test_df["acqr_lo"].to_numpy()))

    inv_costs = results["inv_costs"]
    staff_costs = results["staff_costs"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RMSLE (Context-Gating)", f"{rmsle_gating:.4f}", f"{rmsle_gating - rmsle_naive:+.4f} vs Naive")
    k2.metric("Độ phủ ACQR 80%", f"{cov_acqr * 100:.1f}%", f"{(cov_acqr - cov_raw) * 100:+.1f}% vs Raw")
    k3.metric(
        "Chi phí tồn kho ER-DRO (42d)",
        f"{inv_costs['erdro_v7'] / 1e6:,.1f} M",
        f"{(inv_costs['erdro_v7'] - inv_costs['naive']) / 1e6:+,.1f} M vs Naive",
        delta_color="inverse",
    )
    k4.metric(
        "Chi phí nhân sự (42d)",
        f"{staff_costs['cvar_v7_realistic'] / 1e6:,.1f} M",
        f"{(staff_costs['cvar_v7_realistic'] - staff_costs['naive']) / 1e6:+,.1f} M vs Naive",
        delta_color="inverse",
    )

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("**Tổng chi phí Lệch tồn kho 42 ngày (Triệu VND)**")
            st.caption("Chi phí càng thấp càng tối ưu (tính cả chi phí hủy hàng và mất lãi do thiếu).")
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
                text=inv_df["Chi phí (Triệu VND)"].round(1),
                color="Phương pháp",
                color_discrete_sequence=["#9CA3AF", "#6B7280", "#D97706", "#C84B31"],
            )
            fig_inv.update_traces(textposition="outside", textfont=dict(color="#1E242B"))
            c_min = float(inv_df["Chi phí (Triệu VND)"].min())
            c_max = float(inv_df["Chi phí (Triệu VND)"].max())
            fig_inv.update_layout(yaxis_range=[max(0.0, c_min * 0.80), c_max * 1.08], bargap=0.3)
            st.plotly_chart(style_fig(fig_inv, 340, show_legend=False), use_container_width=True, config=PLOT_CFG)

    with c_right:
        with st.container(border=True):
            st.markdown("**Độ phủ khoảng dự báo theo ngày**")
            st.caption(f"Mục tiêu 80% · Độ rộng trung bình của ACQR: {width_acqr:.1f} khách.")
            daily = (
                test_df.assign(
                    covered_acqr=((test_df["visitors"] >= test_df["acqr_lo"]) & (test_df["visitors"] <= test_df["acqr_hi"])).astype(float),
                    covered_raw=((test_df["visitors"] >= test_df["pred_q10_raw"]) & (test_df["visitors"] <= test_df["pred_q90_raw"])).astype(float),
                )
                .groupby("visit_date", as_index=False)[["covered_acqr", "covered_raw"]]
                .mean()
            )
            fig_cov = go.Figure()
            fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_raw"] * 100, name="Raw Quantile (P10-P90)", line=dict(dash="dot", color="#6B7280")))
            fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_acqr"] * 100, name="ACQR (Adaptive)", line=dict(width=3, color="#C84B31")))
            fig_cov.add_trace(go.Scatter(x=[daily["visit_date"].min(), daily["visit_date"].max()], y=[80, 80], name="Mục tiêu 80%", line=dict(dash="dash", color="#2E6F40", width=1.8)))
            cov_min = min(float(daily["covered_raw"].min()), float(daily["covered_acqr"].min())) * 100.0
            cov_max = max(float(daily["covered_raw"].max()), float(daily["covered_acqr"].max())) * 100.0
            fig_cov.update_layout(yaxis_title="Độ phủ (%)", yaxis_range=[max(40.0, cov_min - 4.0), min(100.0, cov_max + 4.0)])
            st.plotly_chart(style_fig(fig_cov, 340, show_legend=True), use_container_width=True, config=PLOT_CFG)

# ==============================================================================
# TAB 4: 829 STORES & SEGMENT DIAGNOSTICS
# ==============================================================================
with tab4:
    st.subheader("Chẩn đoán công bằng theo Loại hình & Quy mô quán (Nhỏ / Trung bình / Lớn)")
    diag_df = test_df.copy()
    diag_df["log_err2"] = (np.log1p(diag_df["visitors"]) - np.log1p(diag_df["pred_gating"])) ** 2
    diag_df["covered"] = ((diag_df["visitors"] >= diag_df["acqr_lo"]) & (diag_df["visitors"] <= diag_df["acqr_hi"])).astype(float)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        by_genre = (
            diag_df.groupby("air_genre_name", as_index=False)
            .agg(
                Số_quán=("air_store_id", "nunique"),
                RMSLE=("log_err2", lambda s: float(np.sqrt(np.mean(s)))),
                Độ_phủ_Pct=("covered", lambda s: float(np.mean(s) * 100)),
                Chi_phí_ERDRO_M=("cost_inv_erdro", lambda s: float(np.sum(s) / 1e6)),
            )
            .sort_values("RMSLE")
        )
        st.markdown("**Theo loại hình nhà hàng (`air_genre_name`)**")
        st.dataframe(
            by_genre.style.format({"RMSLE": "{:.4f}", "Độ_phủ_Pct": "{:.1f}%", "Chi_phí_ERDRO_M": "{:.1f}"}),
            hide_index=True,
            use_container_width=True,
        )

    with col_d2:
        if "size_tier" in diag_df.columns:
            by_tier = (
                diag_df.groupby("size_tier", as_index=False)
                .agg(
                    Số_quán=("air_store_id", "nunique"),
                    Khách_TB=("visitors", "mean"),
                    RMSLE=("log_err2", lambda s: float(np.sqrt(np.mean(s)))),
                    Chi_phí_Naive_M=("cost_inv_naive", lambda s: float(np.sum(s) / 1e6)),
                    Chi_phí_ERDRO_M=("cost_inv_erdro", lambda s: float(np.sum(s) / 1e6)),
                )
            )
            st.markdown("**Theo quy mô quán (Nhỏ / Trung bình / Lớn)**")
            st.dataframe(
                by_tier.style.format({"Khách_TB": "{:.1f}", "RMSLE": "{:.4f}", "Chi_phí_Naive_M": "{:.1f}", "Chi_phí_ERDRO_M": "{:.1f}"}),
                hide_index=True,
                use_container_width=True,
            )

    st.markdown("---")
    pick_store = st.selectbox("Xem diễn biến 42 ngày cho một quán bất kỳ:", sorted(test_df["air_store_id"].unique())[:200])
    sdf = test_df[test_df["air_store_id"] == pick_store].sort_values("visit_date")
    with st.container(border=True):
        st.markdown(f"**Diễn biến 42 ngày — {pick_store} ({sdf['air_genre_name'].iloc[0]})**")
        st.caption("Vùng tô mờ là khoảng bất định ACQR 80%; đường đen là khách thực tế.")
        fig_store = go.Figure()
        fig_store.add_trace(
            go.Scatter(
                x=pd.concat([sdf["visit_date"], sdf["visit_date"][::-1]]),
                y=pd.concat([sdf["acqr_hi"], sdf["acqr_lo"][::-1]]),
                fill="toself",
                fillcolor="rgba(200, 75, 49, 0.14)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Khoảng ACQR 80%",
            )
        )
        fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["visitors"], name="Khách thực tế", mode="lines+markers", line=dict(color="#1E242B")))
        fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["pred_gating"], name="Dự báo Context-Gating", line=dict(width=2.5, color="#C84B31")))
        st.plotly_chart(style_fig(fig_store, 360, show_legend=True), use_container_width=True, config=PLOT_CFG)

# ==============================================================================
# TAB 5: ASSUMPTIONS, LIMITATIONS & SENSITIVITY
# ==============================================================================
with tab5:
    st.subheader("Bảng giả định kinh doanh theo Loại hình & Giới hạn mô hình")
    prof_rows = [
        {
            "Loại hình": p.label_vi,
            "Nhóm 1 ngày": p.item_1d_name,
            "Nhóm 2 ngày (FIFO)": p.item_2d_name,
            "Giá bán (VND)": f"{p.price:,.0f}",
            "Giá vốn (VND)": f"{p.cost:,.0f}",
            "Tỷ lệ gọi món": f"{p.attach_rate*100:.0f}%",
            "Tỷ trọng 2 ngày": f"{p.share_2d*100:.0f}%",
        }
        for p in GENRE_PROFILES.values()
    ]
    st.dataframe(pd.DataFrame(prof_rows), hide_index=True, use_container_width=True)

    st.markdown(
        """
        <div class='note-box'>
        <b>Giới hạn cần nêu rõ khi bảo vệ:</b>
        <ul>
          <li><b>Nhân sự & khung giờ:</b> Lịch cố định được chốt theo tuần; hệ thống chỉ cập nhật gọi thêm tối đa 2 người đến 10h sáng. Khách đặt muộn sau 10h hoặc walk-in tăng đột biến sẽ tính vào chi phí thiếu nhân sự chứ chưa tự động gọi thêm lần hai.</li>
          <li><b>Giả định món ăn:</b> Tỷ lệ gọi món chính (65%–90% tùy loại hình) và tỷ lệ 1–2 ngày là giả định vận hành do bộ dữ liệu Recruit không ghi nhận hóa đơn chi tiết từng món; nhóm khách còn lại vẫn sử dụng đồ uống hoặc món ngoài danh mục tối ưu.</li>
          <li><b>Ngân sách & kho lạnh:</b> Được chia theo 3 bậc quy mô (Nhỏ: 2.0M / 25kg, Trung bình: 3.5M / 45kg, Lớn: 5.5M / 75kg) thay vì áp một trần cứng cho toàn bộ 829 quán.</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
