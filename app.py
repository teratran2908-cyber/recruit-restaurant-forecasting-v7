"""
Recruit Restaurant Forecasting & Stochastic Operations (v11-2 / 829 Stores)
Interactive Streamlit Decision Support System with:
- Centralized config.py & pinned requirements.txt
- Fast decoupled caching: model training cached separately from Newsvendor/CVaR evaluation
- All 8 Recruit CSVs support (multi-file upload + F5 persistence) or Unbiased 829-Store Simulator
- Genre-specific & Size-tier (Nhỏ / Trung bình / Lớn) Unit Economics
- Weekly Base-Roster Staffing + Morning Call-in (up to 10:00 AM) + CVaR 90% trade-off curve
- Interactive 3-Day 1-Day vs 2-Day FIFO Inventory Simulator
- Model Quality diagnostics (RMSLE, WAPE, Pinball Loss, PICP by Genre & Day Regime)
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

from config import CFG, LAMBDA_GRID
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
# EDITORIAL OPERATIONS THEME (Space Grotesk + Inter, #F4F6F9 / #13233A / #0B5FA5)
# ==============================================================================
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@600;700&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {CFG.ink_primary};
    }}

    h1, h2, h3, h4, div[data-testid="stMetricValue"] {{
        font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    }}

    .stApp {{
        background-color: {CFG.bg_canvas};
        color: {CFG.ink_primary};
    }}

    /* Main area explicit contrast for both Light & Dark OS/browser modes */
    .stApp [data-testid="stMain"] p,
    .stApp [data-testid="stMain"] label,
    .stApp [data-testid="stMain"] span,
    .stApp [data-testid="stMain"] li {{
        color: {CFG.ink_primary};
    }}

    section[data-testid="stSidebar"] {{
        background-color: {CFG.bg_sidebar};
    }}

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    section[data-testid="stSidebar"] [role="radiogroup"] p {{
        color: #F8FAFC !important;
    }}

    /* Keep white-card widgets inside Sidebar high-contrast dark text */
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] *,
    section[data-testid="stSidebar"] [data-baseweb="select"] *,
    section[data-testid="stSidebar"] input,
    section[data-testid="stSidebar"] select {{
        color: {CFG.ink_primary} !important;
    }}

    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {{
        background-color: #FFFFFF !important;
        border: 1px dashed #94A3B8 !important;
    }}

    section[data-testid="stSidebar"] .stButton > button {{
        background-color: #1E3A5F;
        color: #FFFFFF !important;
        border: 1px solid #334E73;
    }}

    div[data-testid="stMetric"] {{
        background-color: {CFG.bg_card};
        border: 1px solid {CFG.border_color};
        border-radius: 12px;
        padding: 14px 16px;
    }}

    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background-color: {CFG.bg_card};
        border-radius: 12px !important;
        border-color: {CFG.border_color} !important;
    }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 20px;
        border-bottom: 1px solid {CFG.border_color};
    }}

    .stTabs [data-baseweb="tab"] {{
        padding-top: 10px;
        padding-bottom: 10px;
        font-weight: 600;
        color: {CFG.ink_muted};
    }}

    .stTabs [aria-selected="true"] {{
        color: {CFG.primary_blue} !important;
        border-bottom-color: {CFG.primary_blue} !important;
    }}

    .note-box {{
        background-color: #EFF6FF;
        border-left: 4px solid {CFG.primary_blue};
        padding: 12px 16px;
        border-radius: 0 12px 12px 0;
        margin: 8px 0 16px 0;
        font-size: 0.92rem;
        color: {CFG.ink_primary};
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 340, show_legend: bool = True) -> go.Figure:
    """Apply clean, overlap-free light styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=CFG.ink_primary, family="Inter, sans-serif", size=12),
        title=None,
        showlegend=show_legend,
        hovermode="x unified",
        margin=dict(l=48, r=28, t=44 if show_legend else 18, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(color=CFG.ink_primary, size=11),
            bgcolor="rgba(255,255,255,0.85)",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=CFG.border_color,
        tickangle=0,
        title_standoff=14,
        tickfont=dict(color=CFG.ink_primary, size=11),
        title_font=dict(color=CFG.ink_primary, size=12),
    )
    fig.update_yaxes(
        gridcolor="#F1F5F9",
        linecolor=CFG.border_color,
        title_standoff=10,
        tickfont=dict(color=CFG.ink_primary, size=11),
        title_font=dict(color=CFG.ink_primary, size=12),
    )
    return fig


PLOT_CFG = {"displayModeBar": False}


def compute_gating_probs(gating: ContextAwareGatingEnsemble, df_row: pd.DataFrame) -> np.ndarray:
    C = gating._context_matrix(df_row)
    logits = C @ gating.gate_weights
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return probs[0]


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


@st.cache_resource(show_spinner="Đang huấn luyện Context-Aware Gating, ACQR & sinh kịch bản ER-SAA...")
def train_models_and_scenarios(df: pd.DataFrame, n_scenarios: int = CFG.n_scenarios):
    """Heavy model training & scenario generation cached independently of economic sliders."""
    max_date = df["visit_date"].max()
    test_start = max_date - pd.Timedelta(days=41)
    calib_start = test_start - pd.Timedelta(days=42)

    train_df = df[df["visit_date"] < calib_start].copy()
    calib_df = df[(df["visit_date"] >= calib_start) & (df["visit_date"] < test_start)].copy()
    test_df = df[df["visit_date"] >= test_start].copy()

    gating = ContextAwareGatingEnsemble().fit(train_df, calib_df)
    y_hat_cal = gating.predict(calib_df)
    y_hat_te = gating.predict(test_df)

    crit_default = CFG.default_cu_underage / (CFG.default_cu_underage + CFG.default_co_overage)
    q_models = fit_quantile_models(train_df, quantiles=(0.10, 0.50, crit_default, 0.90))
    test_acqr = adaptive_conformal_cqr(
        calib_df, test_df, q_models, alpha_target=CFG.alpha_target, gamma=CFG.aci_gamma
    )

    test_acqr["qstar_raw"] = q_models[crit_default].predict(test_acqr[FEATURE_COLS].values)
    test_acqr["pred_gating"] = np.expm1(y_hat_te)
    test_acqr["pred_naive"] = np.expm1(test_acqr["same_dow_mean_4w"].values)
    test_acqr["pred_q10_raw"] = np.expm1(test_acqr["q10_raw"].values)
    test_acqr["pred_q90_raw"] = np.expm1(test_acqr["q90_raw"].values)

    scen_te = build_heteroscedastic_ersaa_scenarios(
        calib_df, test_df, y_hat_cal, y_hat_te, n_scenarios=n_scenarios
    ).astype(np.float32)

    calib_compact = calib_df.tail(5000).copy()
    y_hat_cal_compact = y_hat_cal[-len(calib_compact):]
    del train_df, calib_df, test_df
    gc.collect()

    return {
        "calib_df": calib_compact,
        "test_base": test_acqr,
        "gating": gating,
        "q_models": q_models,
        "scen_te": scen_te,
        "y_hat_cal": y_hat_cal_compact,
    }


@st.cache_data(show_spinner=False)
def evaluate_decisions(
    _artifacts: dict,
    cache_key: str,
    use_genre_economics: bool,
    global_cu: float,
    global_co: float,
    global_attach: float,
    guests_per_staff: float,
    wage_fixed: float,
    wage_callin: float,
    penalty_under: float,
    cvar_lambda: float,
):
    """Fast vectorized Newsvendor & CVaR Staffing re-evaluation when sliders change."""
    test_acqr = _artifacts["test_base"].copy()
    scen_te = _artifacts["scen_te"]
    n_scenarios = scen_te.shape[1]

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
    is_hol_vec = (test_acqr["holiday_flg"].to_numpy() == 1) | (test_acqr["is_holiday_eve"].to_numpy() == 1)
    eps_vec = np.where(is_hol_vec, 0.25, 0.08)
    q_dro_vec = np.minimum(0.95, q_base_vec + eps_vec * (1.0 - q_base_vec) * 0.65)

    q_naive = test_acqr["pred_naive"].to_numpy() * rate_vec
    q_p50 = np.quantile(scen_te, 0.50, axis=1) * rate_vec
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

    # Staffing + CVaR 90% trade-off curve across LAMBDA_GRID
    visitors_arr = test_acqr["visitors"].to_numpy()
    req_actual = np.ceil(visitors_arr / guests_per_staff).astype(int)
    x_naive = np.maximum(CFG.min_staff, np.ceil(test_acqr["pred_naive"].to_numpy() / guests_per_staff).astype(int))
    u_naive = np.maximum(0, req_actual - x_naive)
    c_staff_naive = x_naive * wage_fixed + u_naive * penalty_under

    scen_mean = scen_te.mean(axis=1)
    scen_q80 = np.quantile(scen_te, 0.80, axis=1)
    scen_q95 = np.quantile(scen_te, 0.95, axis=1)
    res_morn_arr = test_acqr["res_morning"].to_numpy()
    expected_req_morn = np.ceil((scen_mean + 0.35 * res_morn_arr) / guests_per_staff).astype(int)

    def _eval_staff_for_lambda(lam_val: float):
        # Higher lambda shifts weekly base roster toward upper tail (q80 -> q95)
        w_tail = min(0.85, lam_val * 1.4)
        base_demand = (1.0 - w_tail) * scen_mean + w_tail * (0.5 * scen_q80 + 0.5 * scen_q95)
        x_pol = np.maximum(CFG.min_staff, np.ceil(base_demand / guests_per_staff).astype(int))
        r_pol = np.clip(expected_req_morn - x_pol, 0, CFG.max_callin)
        u_pol = np.maximum(0, req_actual - x_pol - r_pol)
        c_pol = x_pol * wage_fixed + r_pol * wage_callin + u_pol * penalty_under
        var90 = float(np.quantile(c_pol, CFG.cvar_alpha))
        tail = c_pol[c_pol >= var90]
        cvar90 = float(tail.mean()) if len(tail) > 0 else var90
        return x_pol, r_pol, c_pol, float(c_pol.mean()), cvar90

    x_v7, r_morn, c_staff_v7, mean_cost_v7, cvar90_v7 = _eval_staff_for_lambda(cvar_lambda)
    tradeoff_rows = []
    for lam in LAMBDA_GRID:
        _, _, c_l, m_l, cv_l = _eval_staff_for_lambda(lam)
        tradeoff_rows.append({"lambda": lam, "Chi phí TB/quán-ngày (VND)": m_l, "CVaR 90% (VND)": cv_l, "Tổng 42 ngày (M VND)": float(c_l.sum() / 1e6)})

    staff_costs = {
        "naive": float(c_staff_naive.sum()),
        "cvar_v7_realistic": float(c_staff_v7.sum()),
        "mean_per_day": mean_cost_v7,
        "cvar90_per_day": cvar90_v7,
    }

    test_acqr["q_erdro"] = q_erdro
    test_acqr["q_ersaa"] = q_ersaa
    test_acqr["x_v7"] = x_v7
    test_acqr["r_morn"] = r_morn
    test_acqr["cost_inv_naive"] = c_inv_naive
    test_acqr["cost_inv_erdro"] = c_inv_dro
    test_acqr["cost_staff_naive"] = c_staff_naive
    test_acqr["cost_staff_v7"] = c_staff_v7

    return {
        "test_df": test_acqr,
        "inv_costs": inv_costs,
        "staff_costs": staff_costs,
        "tradeoff_df": pd.DataFrame(tradeoff_rows),
        "crit_fractile": global_cu / (global_cu + global_co),
    }


def build_action_recommendations(
    profile,
    tier_name: str,
    tier_limits: dict,
    y_pred: float,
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

    if est_cost > tier_limits["budget"] or est_kg > tier_limits["cold_kg"]:
        recs.append({
            "Mức độ": "Cảnh báo",
            "Hạng mục": "Ngân sách & Kho lạnh",
            "Đề xuất": (
                f"Tổng nhập ({est_cost:,.0f} VND / {est_kg:.1f} kg) vượt trần quy mô {tier_name} "
                f"({tier_limits['budget']:,.0f} VND / {tier_limits['cold_kg']:.0f} kg). "
                f"Ưu tiên giữ đủ nhóm 2 ngày ({q_2d:.0f} suất) và cắt giảm nhóm 1 ngày."
            ),
        })
    else:
        recs.append({
            "Mức độ": "Tối ưu",
            "Hạng mục": "Nhập nguyên liệu",
            "Đề xuất": (
                f"Nhập {q_1d:.0f} suất {profile.item_1d_name} (1 ngày) và {q_2d:.0f} suất "
                f"{profile.item_2d_name} (2 ngày FIFO). Vốn ~{est_cost:,.0f} VND "
                f"({est_kg / tier_limits['cold_kg'] * 100:.0f}% kho lạnh)."
            ),
        })

    if acqr_hi > cap_total:
        gap_staff = int(np.ceil((acqr_hi - cap_total) / guests_per_staff))
        recs.append({
            "Mức độ": "Lưu ý",
            "Hạng mục": "Nhân sự & Công suất",
            "Đề xuất": (
                f"Lịch tuần {x_staff} người + gọi sáng {r_callin} người (tải {load_pct:.0f}%). "
                f"Nếu khách chạm biên trên ACQR ({acqr_hi:.0f} khách), có thể thiếu ~{gap_staff} người sau 10h sáng."
            ),
        })
    else:
        recs.append({
            "Mức độ": "An toàn",
            "Hạng mục": "Nhân sự & Công suất",
            "Đề xuất": (
                f"Giữ {x_staff} người lịch tuần"
                + (f" + gọi {r_callin} người trước 10h sáng." if r_callin > 0 else ", chưa cần gọi thêm ca sáng.")
                + f" Công suất {cap_total:.0f} khách phủ đủ biên trên ACQR."
            ),
        })

    if is_hol or is_eve or res_ratio > 0.5:
        recs.append({
            "Mức độ": "Ưu tiên duyệt",
            "Hạng mục": "Ngữ cảnh biến động",
            "Đề xuất": (
                f"Ngày lễ hoặc đặt bàn cao (res_ratio > 0.5): ER-DRO tăng +{max(0.0, q_erdro - q_ersaa):.0f} suất "
                "so với ER-SAA. Kiểm tra lại đơn đặt bàn lúc 9h30 sáng."
            ),
        })
    elif rain_mm >= 10.0:
        recs.append({
            "Mức độ": "Điều chỉnh thời tiết",
            "Hạng mục": "Mưa lớn",
            "Đề xuất": f"Mưa {rain_mm:.0f} mm làm giảm khách vãng lai; hệ thống đã siết hàng 1 ngày để tránh hủy.",
        })
    elif risk_mode == "conservative":
        recs.append({
            "Mức độ": "Chế độ An toàn",
            "Hạng mục": "Ưu tiên tránh thiếu",
            "Đề xuất": "Đang bật ưu tiên tránh hết món — cân nhắc nhập sát mức ER-DRO.",
        })

    return recs


# ==============================================================================
# SIDEBAR: DATA SOURCE (ALL 8 CSVs / 829 STORES / NOTEBOOK) & ECONOMICS
# ==============================================================================
st.sidebar.title("Cấu hình Hệ thống")

cache_panel_path = os.path.join(CFG.data_dir, "cached_real_panel.pkl.gz")
cache_meta_path = os.path.join(CFG.data_dir, "cached_real_meta.json")
default_app_csv = os.path.join(CFG.notebook_out_dir, "app_data.csv")
has_local_csv = has_real_recruit_data(CFG.data_dir)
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
    help="Chọn nguồn dữ liệu thật (8 file CSV), kết quả xuất từ notebook, hoặc bộ mô phỏng 829 quán không thiên lệch.",
)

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
        feat_df, data_meta = prepare_synthetic_dataset(CFG.default_n_stores, CFG.default_n_days, CFG.default_seed, CFG.default_walkin_frac)

elif data_mode == "Dữ liệu Recruit thật (Tất cả 8 file CSV)":
    st.sidebar.caption("Chọn 1 lần cả 8 file CSV (hoặc .zip) — tự lưu để không phải upload lại khi F5.")
    use_all_829 = st.sidebar.checkbox("Chạy toàn bộ 829 quán", value=True)
    max_stores = None if use_all_829 else st.sidebar.slider("Số lượng quán lấy mẫu phân tầng", 45, 500, 150, 15)
    sample_seed = st.sidebar.number_input("Seed lấy mẫu", min_value=1, max_value=9999, value=CFG.default_seed)

    if has_local_csv:
        raw_df, data_meta = load_real_recruit_data(data_dir=CFG.data_dir, max_stores=max_stores, seed=int(sample_seed))
        raw_df = assign_store_tiers_and_profiles(raw_df)
        feat_df = build_features(raw_df)
        del raw_df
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
                os.makedirs(CFG.data_dir, exist_ok=True)
                raw_df.to_pickle(cache_panel_path, compression="gzip")
                with open(cache_meta_path, "w", encoding="utf-8") as mf:
                    json.dump(data_meta, mf, ensure_ascii=False)
                del raw_df
                st.sidebar.success(f"Đã nạp & lưu {len(uploaded)} file ({data_meta['n_stores']} quán).")
            else:
                missing = [f for f in CORE_CSV_FILES if f not in uploaded]
                st.sidebar.warning(f"Thiếu file bắt buộc: {', '.join(missing)}. Đang chạy bộ mô phỏng 829 quán.")
                feat_df, data_meta = prepare_synthetic_dataset(CFG.default_n_stores, CFG.default_n_days, CFG.default_seed, CFG.default_walkin_frac)
        elif has_cached_upload:
            raw_df = pd.read_pickle(cache_panel_path, compression="gzip")
            with open(cache_meta_path, "r", encoding="utf-8") as mf:
                data_meta = json.load(mf)
            feat_df = build_features(raw_df)
            del raw_df
            st.sidebar.success(f"Đang dùng dữ liệu đã lưu ({data_meta.get('source', 'CSV')}).")
            if st.sidebar.button("Xóa dữ liệu đã lưu để upload bộ mới"):
                for p in (cache_panel_path, cache_meta_path):
                    if os.path.isfile(p):
                        os.remove(p)
                st.rerun()
        else:
            st.sidebar.info("Chọn 1 lần các file CSV để chạy dữ liệu thật. Đang hiển thị bộ mô phỏng 829 quán.")
            feat_df, data_meta = prepare_synthetic_dataset(CFG.default_n_stores, CFG.default_n_days, CFG.default_seed, CFG.default_walkin_frac)
else:
    sim_stores = st.sidebar.slider("Số nhà hàng mô phỏng", 45, 829, CFG.default_n_stores, 45)
    sim_days = st.sidebar.slider("Số ngày lịch sử mỗi quán", 160, 360, CFG.default_n_days, 20)
    walkin_frac = st.sidebar.slider("Tỷ lệ quán vãng lai (0 đặt trước)", 0.0, 0.7, CFG.default_walkin_frac, 0.05)
    sim_seed = st.sidebar.number_input("Random Seed", min_value=1, max_value=9999, value=CFG.default_seed)
    feat_df, data_meta = prepare_synthetic_dataset(sim_stores, sim_days, int(sim_seed), walkin_frac)

st.sidebar.markdown("---")
st.sidebar.subheader("Kinh tế Newsvendor & Quy mô")
use_genre_econ = st.sidebar.checkbox(
    "Phân nhóm theo Loại hình & Quy mô",
    value=True,
    help="Áp dụng giá bán, giá vốn, tỷ lệ gọi món riêng cho từng thể loại (Cafe, Izakaya...) và trần ngân sách/kho lạnh theo 3 bậc quy mô.",
)
order_rate = st.sidebar.slider("Tỷ lệ gọi món chính (attach rate)", 0.50, 1.00, CFG.default_order_rate, 0.05)
cu_underage = st.sidebar.slider("Chi phí thiếu 1 suất Cu (VND)", 20_000, 250_000, int(CFG.default_cu_underage), 5_000, help="Lợi nhuận gộp bị mất khi thiếu 1 suất phục vụ khách.")
co_overage = st.sidebar.slider("Chi phí dư/hủy 1 suất Co (VND)", 10_000, 150_000, int(CFG.default_co_overage), 5_000, help="Giá vốn mất đi khi nguyên liệu tươi không bán hết cuối ngày.")
q_star_global = cu_underage / (cu_underage + co_overage)
st.sidebar.caption(f"Phân vị tối ưu Newsvendor: **q* = Cu/(Cu+Co) = {q_star_global:.3f}**")

with st.sidebar.expander("Tham số Nhân sự (Lịch tuần + Gọi 10h)"):
    guests_per_staff = st.slider("Công suất 1 nhân viên (khách/ca)", 8, 25, CFG.default_guests_per_staff, 1)
    wage_fixed = st.number_input("Lương ca cố định (VND)", 100_000, 500_000, int(CFG.default_wage_fixed), 10_000)
    wage_callin = st.number_input("Lương gọi sáng đến 10h (VND)", 150_000, 700_000, int(CFG.default_wage_callin), 10_000)
    penalty_under = st.number_input("Phạt thiếu 1 nhân viên (VND)", 200_000, 1_200_000, int(CFG.default_penalty_under), 50_000)
    cvar_lambda = st.slider("Trọng số rủi ro đuôi CVaR (λ)", 0.0, 0.50, CFG.default_cvar_lambda, 0.05, help="λ càng cao thì lịch tuần càng bảo thủ để giảm chi phí rủi ro đuôi CVaR 90%.")

# ==============================================================================
# NOTEBOOK EXPORT MODE
# ==============================================================================
if notebook_df is not None:
    st.title("Trợ lý Nhập hàng & Xếp ca — Kết quả Notebook v11-2")
    st.caption(f"Nguồn: {data_meta['source']} · {data_meta['n_stores']} quán · {data_meta['date_min']} đến {data_meta['date_max']}")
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
            st.metric("Tiết kiệm cộng dồn (Mô phỏng)", f"{saved_cum.iloc[-1]:,.0f} VND")
            st.line_chart(saved_cum)
    st.stop()

# ==============================================================================
# DECOUPLED MODEL TRAINING + FAST SLIDER EVALUATION
# ==============================================================================
artifacts = train_models_and_scenarios(feat_df, n_scenarios=CFG.n_scenarios)
eval_res = evaluate_decisions(
    artifacts,
    cache_key=f"{data_meta.get('source')}_{data_meta.get('n_rows')}_{data_meta.get('date_max')}",
    use_genre_economics=bool(use_genre_econ),
    global_cu=float(cu_underage),
    global_co=float(co_overage),
    global_attach=float(order_rate),
    guests_per_staff=float(guests_per_staff),
    wage_fixed=float(wage_fixed),
    wage_callin=float(wage_callin),
    penalty_under=float(penalty_under),
    cvar_lambda=float(cvar_lambda),
)

test_df = eval_res["test_df"]
gating = artifacts["gating"]
scen_te = artifacts["scen_te"]
calib_df = artifacts["calib_df"]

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
        "1. Trợ lý Quyết định (NLP & What-If)",
        "2. Mô phỏng Tồn kho 3 ngày (FIFO)",
        "3. Mô phỏng 42 ngày & Nhân sự CVaR",
        "4. Chất lượng Mô hình & Chi tiết Quán",
        "5. Giả định & Giới hạn",
    ]
)

# ==============================================================================
# TAB 1: NLP QUERY + REAL-TIME DECISION SIMULATOR
# ==============================================================================
with tab1:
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

    with st.expander("Cấu trúc ý định đã trích xuất (NLP Intent)", expanded=False):
        st.info(parsed.summary)
        st.json(parsed.to_dict())

    matching_stores = test_df[test_df["air_genre_name"] == parsed.genre]["air_store_id"].unique()
    if len(matching_stores) == 0:
        matching_stores = test_df["air_store_id"].unique()

    c1, c2, c3, c4 = st.columns(4)
    sel_store = c1.selectbox("Chọn nhà hàng", sorted(matching_stores))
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

    X_cal = calib_df[FEATURE_COLS].values
    y_cal = calib_df["y_log"].values
    scores_cal = np.maximum(
        artifacts["q_models"][0.10].predict(X_cal) - y_cal,
        y_cal - artifacts["q_models"][0.90].predict(X_cal),
    )
    margin_80 = float(np.quantile(scores_cal, 0.80))
    lo_log = float(artifacts["q_models"][0.10].predict(base_row[FEATURE_COLS].values)[0]) - margin_80
    hi_log = float(artifacts["q_models"][0.90].predict(base_row[FEATURE_COLS].values)[0]) + margin_80
    acqr_lo = float(np.expm1(max(0.0, lo_log)))
    acqr_hi = float(np.expm1(max(0.0, hi_log)))

    scen_single = build_heteroscedastic_ersaa_scenarios(
        calib_df, base_row, artifacts["y_hat_cal"], np.array([y_log_pred]), n_scenarios=250
    )[0]

    eff_cu = (profile.price - profile.cost) if use_genre_econ else float(cu_underage)
    eff_co = profile.cost if use_genre_econ else float(co_overage)
    eff_rate = profile.attach_rate if use_genre_econ else float(order_rate)
    eff_share2d = profile.share_2d if use_genre_econ else 0.40
    eff_qstar = eff_cu / (eff_cu + eff_co)

    q_erdro_single = solve_erdro_newsvendor(
        scen_single, int(is_hol_in or is_eve_in), eff_cu, eff_co, eff_rate
    )
    q_ersaa_single = float(np.quantile(scen_single, eff_qstar) * eff_rate)
    q_1d = q_erdro_single * (1.0 - eff_share2d)
    q_2d = q_erdro_single * eff_share2d

    x_staff_single, _ = solve_twostage_cvar_staffing(scen_single, float(res_morn_in), realistic_morning=True)
    exp_req_morn = np.ceil((np.mean(scen_single) + 0.35 * res_morn_in) / guests_per_staff)
    r_callin_single = int(np.clip(exp_req_morn - x_staff_single, 0, CFG.max_callin))

    if is_hol_in or is_eve_in:
        st.warning("Cảnh báo lịch: Ngày lễ hoặc đêm trước lễ — hệ thống đã tự động nới biên bảo thủ ER-DRO.")

    st.markdown(
        f"<div class='note-box'><b>Hồ sơ quán {sel_store}:</b> {profile.label_vi} · "
        f"Quy mô <b>{store_tier}</b> (Ngân sách {tier_limits['budget']:,.0f} VND · Kho lạnh {tier_limits['cold_kg']:.0f} kg) · "
        f"Phân vị tới hạn <b>q* = {eff_qstar:.3f}</b> · Tỷ lệ gọi món {eff_rate*100:.0f}% "
        f"({profile.item_1d_name} {(1-eff_share2d)*100:.0f}% / {profile.item_2d_name} {eff_share2d*100:.0f}%).</div>",
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Khách dự báo (Gating)", f"{y_pred_guests:.1f}", f"{y_pred_guests - y_naive_guests:+.1f} vs Naive", help="Dự báo điểm từ Context-Aware Gating kết hợp HGB-L2, HGB-L1, Ridge và Same-DOW Naive.")
    m2.metric("Khoảng bất định ACQR 80%", f"[{acqr_lo:.0f} – {acqr_hi:.0f}]", f"Độ rộng {acqr_hi - acqr_lo:.0f} khách", help="Adaptive Conformalized Quantile Regression: khoảng tin cậy 80% tự hiệu chỉnh theo sai số gần nhất.")
    m3.metric("Đặt hàng ER-DRO (1D / 2D)", f"{q_1d:.0f} / {q_2d:.0f} suất", f"Tổng {q_erdro_single:.0f} vs ER-SAA {q_ersaa_single:.0f}", help="Empirical Residuals Distributionally Robust Optimization bảo vệ rủi ro đuôi vào dịp lễ ít mẫu.")
    m4.metric("Nhân sự (Lịch tuần + Gọi 10h)", f"{x_staff_single} + {r_callin_single} người", f"Công suất {(x_staff_single + r_callin_single) * guests_per_staff:.0f} khách", help="Nhân viên cố định chốt theo tuần + gọi khẩn cấp tối đa 2 người trước 10h sáng.")

    g_col1, g_col2 = st.columns(2)
    with g_col1:
        with st.container(border=True):
            st.markdown("**Phân bổ trọng số Context-Aware Gating (%)**")
            st.caption("Tỷ trọng đóng góp của từng mô hình thành phần theo ngữ cảnh ngày đang chọn.")
            model_names = ["HGB-L2", "HGB-L1", "Ridge", "Naive (Cùng thứ)"]
            fig_gate = px.bar(
                x=model_names,
                y=gate_probs * 100,
                labels={"x": "Mô hình thành phần", "y": "Trọng số (%)"},
                text=np.round(gate_probs * 100, 1),
                color_discrete_sequence=[CFG.primary_blue],
            )
            fig_gate.update_traces(texttemplate="%{text:.1f}%", textposition="outside", textfont=dict(color=CFG.ink_primary))
            y_gate_max = min(105.0, max(45.0, float(np.max(gate_probs * 100)) * 1.28))
            fig_gate.update_layout(yaxis_range=[0, y_gate_max], bargap=0.28)
            st.plotly_chart(style_fig(fig_gate, 320, show_legend=False), use_container_width=True, config=PLOT_CFG)

    with g_col2:
        with st.container(border=True):
            st.markdown("**Phân phối 250 kịch bản nhu cầu & Ngưỡng đặt hàng (suất)**")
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
            fig_scen.add_trace(go.Bar(x=centers, y=counts, name="Kịch bản nhu cầu", marker_color=CFG.interval_fill, marker_line=dict(color=CFG.primary_blue, width=1)))
            fig_scen.add_trace(go.Scatter(
                x=[q_ersaa_single, q_ersaa_single], y=[0, max_y * 1.08],
                mode="lines", name=f"ER-SAA: {q_ersaa_single:.0f} suất",
                line=dict(color=CFG.warning_amber, width=2.5, dash="dash"),
            ))
            fig_scen.add_trace(go.Scatter(
                x=[q_erdro_single, q_erdro_single], y=[0, max_y * 1.08],
                mode="lines", name=f"ER-DRO: {q_erdro_single:.0f} suất",
                line=dict(color=CFG.actual_amber, width=3),
            ))
            fig_scen.update_layout(xaxis_title="Nhu cầu món chính (suất)", yaxis_title="Số kịch bản", xaxis_range=[x_lo, x_hi], bargap=0.06)
            st.plotly_chart(style_fig(fig_scen, 320, show_legend=True), use_container_width=True, config=PLOT_CFG)

    with st.container(border=True):
        st.markdown("**Phiếu Đề Xuất Vận Hành Tự Động**")
        recs = build_action_recommendations(
            profile=profile,
            tier_name=store_tier,
            tier_limits=tier_limits,
            y_pred=y_pred_guests,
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
            "q_star": round(eff_qstar, 3),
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
    st.caption("Kết quả minh họa cơ chế tách nhóm nguyên liệu dùng trong ngày (không chuyển tồn) và nhóm hạn 2 ngày (xuất kho FIFO — dùng hàng cũ trước).")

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

        rows_1d.append({
            "Ngày": f"Ngày {day_idx}",
            "Khách thực tế": actual_g,
            "Nhu cầu 1D": need_1d,
            "Nhập mới": target_1d,
            "Dư / Hủy": max(0, target_1d - need_1d),
            "Thiếu": max(0, need_1d - target_1d),
        })

        buy_2d = max(0, target_2d - old_stock)
        used_old = min(old_stock, need_2d)
        rem_need = max(0, need_2d - used_old)
        used_new = min(buy_2d, rem_need)
        short_2d = max(0, rem_need - used_new)
        end_stock = buy_2d - used_new
        rows_2d.append({
            "Ngày": f"Ngày {day_idx}",
            "Tồn cũ đầu ngày": old_stock,
            "Nhập mới": buy_2d,
            "Nhu cầu 2D": need_2d,
            "Dùng cũ": used_old,
            "Dùng mới": used_new,
            "Tồn cuối (FIFO)": end_stock,
            "Thiếu": short_2d,
        })
        old_stock = end_stock

    st.info(f"Mục tiêu mỗi ngày: **{target_1d} suất** nhóm 1 ngày + tồn mục tiêu **{target_2d} suất** nhóm 2 ngày ({100 - int(sim_attach*100)}% khách còn lại dùng đồ uống / món khác).")
    c_tbl1, c_tbl2 = st.columns(2)
    with c_tbl1:
        with st.container(border=True):
            st.markdown("**Nhóm dùng trong ngày (Không chuyển tồn)**")
            st.dataframe(pd.DataFrame(rows_1d), hide_index=True, use_container_width=True)
    with c_tbl2:
        with st.container(border=True):
            st.markdown("**Nhóm hạn 2 ngày (FIFO — Dùng hàng cũ trước)**")
            st.dataframe(pd.DataFrame(rows_2d), hide_index=True, use_container_width=True)

# ==============================================================================
# TAB 3: 42-DAY SIMULATION & STAFFING CVaR 90% TRADE-OFF
# ==============================================================================
with tab3:
    st.subheader(f"Kết quả mô phỏng cuốn chiếu 42 ngày trên {data_meta.get('n_stores', 0):,} quán")
    st.caption("Lưu ý: Toàn bộ chi phí sai lệch và mức tiết kiệm bên dưới là kết quả mô phỏng dựa trên giả định kinh tế vận hành.")

    y_true = test_df["visitors"].to_numpy()
    rmsle_naive = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_naive"].to_numpy())) ** 2)))
    rmsle_gating = float(np.sqrt(np.mean((np.log1p(y_true) - np.log1p(test_df["pred_gating"].to_numpy())) ** 2)))

    cov_raw = float(np.mean((y_true >= test_df["pred_q10_raw"].to_numpy()) & (y_true <= test_df["pred_q90_raw"].to_numpy())))
    cov_acqr = float(np.mean((y_true >= test_df["acqr_lo"].to_numpy()) & (y_true <= test_df["acqr_hi"].to_numpy())))
    width_acqr = float(np.mean(test_df["acqr_hi"].to_numpy() - test_df["acqr_lo"].to_numpy()))

    inv_costs = eval_res["inv_costs"]
    staff_costs = eval_res["staff_costs"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("RMSLE (Context-Gating)", f"{rmsle_gating:.4f}", f"{rmsle_gating - rmsle_naive:+.4f} vs Naive", help="Root Mean Squared Logarithmic Error trên 42 ngày kiểm thử.")
    k2.metric("Độ phủ PICP (ACQR 80%)", f"{cov_acqr * 100:.1f}%", f"{(cov_acqr - cov_raw) * 100:+.1f}% vs Raw", help="Prediction Interval Coverage Probability: tỷ lệ ngày có khách thực tế nằm trong dải ACQR.")
    k3.metric("Chi phí tồn kho ER-DRO (42d)", f"{inv_costs['erdro_v7'] / 1e6:,.1f} M", f"{(inv_costs['erdro_v7'] - inv_costs['naive']) / 1e6:+,.1f} M vs Naive", delta_color="inverse", help="Tổng chi phí thừa + thiếu hàng mô phỏng trong 42 ngày (Triệu VND).")
    k4.metric("Chi phí nhân sự CVaR (42d)", f"{staff_costs['cvar_v7_realistic'] / 1e6:,.1f} M", f"{(staff_costs['cvar_v7_realistic'] - staff_costs['naive']) / 1e6:+,.1f} M vs Naive", delta_color="inverse", help="Tổng chi phí lương lịch tuần + gọi sáng đến 10h + phạt thiếu nhân sự mô phỏng (Triệu VND).")

    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.markdown("**So sánh Chi phí Lệch tồn kho 42 ngày (Triệu VND)**")
            st.caption("Kết quả mô phỏng giữa các chính sách đặt hàng.")
            inv_df = pd.DataFrame({
                "Phương pháp": ["Same-DOW Naive", "P50 (Median)", "ER-SAA (v6)", "ER-DRO (v7)"],
                "Chi phí (Triệu VND)": [inv_costs["naive"] / 1e6, inv_costs["p50"] / 1e6, inv_costs["ersaa_v6"] / 1e6, inv_costs["erdro_v7"] / 1e6],
            })
            fig_inv = px.bar(
                inv_df,
                x="Phương pháp",
                y="Chi phí (Triệu VND)",
                text=inv_df["Chi phí (Triệu VND)"].round(1),
                color="Phương pháp",
                color_discrete_sequence=["#94A3B8", "#64748B", CFG.warning_amber, CFG.primary_blue],
            )
            fig_inv.update_traces(textposition="outside", textfont=dict(color=CFG.ink_primary))
            c_min = float(inv_df["Chi phí (Triệu VND)"].min())
            c_max = float(inv_df["Chi phí (Triệu VND)"].max())
            fig_inv.update_layout(yaxis_range=[max(0.0, c_min * 0.80), c_max * 1.08], bargap=0.3)
            st.plotly_chart(style_fig(fig_inv, 340, show_legend=False), use_container_width=True, config=PLOT_CFG)

    with c_right:
        with st.container(border=True):
            st.markdown("**Đánh đổi Chi phí kỳ vọng vs Rủi ro đuôi CVaR 90% (theo lưới λ)**")
            st.caption(f"Đang chọn λ = {cvar_lambda:.2f} · Chi phí TB: {staff_costs['mean_per_day']:,.0f} VND/ngày · CVaR 90%: {staff_costs['cvar90_per_day']:,.0f} VND/ngày.")
            tdf = eval_res["tradeoff_df"]
            fig_trade = go.Figure()
            fig_trade.add_trace(go.Scatter(
                x=tdf["Chi phí TB/quán-ngày (VND)"],
                y=tdf["CVaR 90% (VND)"],
                mode="lines+markers+text",
                text=[f"λ={l:.2f}" for l in tdf["lambda"]],
                textposition="top center",
                line=dict(color=CFG.primary_blue, width=2.5),
                marker=dict(size=8, color=CFG.primary_blue),
                name="Đường biên hiệu quả (λ)",
            ))
            fig_trade.add_trace(go.Scatter(
                x=[staff_costs["mean_per_day"]],
                y=[staff_costs["cvar90_per_day"]],
                mode="markers",
                marker=dict(size=13, color=CFG.actual_amber, symbol="star"),
                name=f"Đang chọn (λ={cvar_lambda:.2f})",
            ))
            x_t_min = float(tdf["Chi phí TB/quán-ngày (VND)"].min())
            x_t_max = float(tdf["Chi phí TB/quán-ngày (VND)"].max())
            pad_x = max(1000.0, (x_t_max - x_t_min) * 0.14)
            fig_trade.update_layout(
                xaxis_title="Chi phí nhân sự TB / quán-ngày (VND)",
                yaxis_title="CVaR 90% (VND)",
                xaxis_range=[x_t_min - pad_x, x_t_max + pad_x],
            )
            st.plotly_chart(style_fig(fig_trade, 340, show_legend=True), use_container_width=True, config=PLOT_CFG)

    with st.container(border=True):
        st.markdown("**Độ phủ khoảng dự báo PICP theo từng ngày (Mục tiêu 80%)**")
        st.caption(f"Độ rộng trung bình ACQR: {width_acqr:.1f} khách.")
        daily = (
            test_df.assign(
                covered_acqr=((test_df["visitors"] >= test_df["acqr_lo"]) & (test_df["visitors"] <= test_df["acqr_hi"])).astype(float),
                covered_raw=((test_df["visitors"] >= test_df["pred_q10_raw"]) & (test_df["visitors"] <= test_df["pred_q90_raw"])).astype(float),
            )
            .groupby("visit_date", as_index=False)[["covered_acqr", "covered_raw"]]
            .mean()
        )
        fig_cov = go.Figure()
        fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_raw"] * 100, name="Raw Quantile (P10-P90)", line=dict(dash="dot", color="#64748B")))
        fig_cov.add_trace(go.Scatter(x=daily["visit_date"], y=daily["covered_acqr"] * 100, name="ACQR (Adaptive)", line=dict(width=3, color=CFG.primary_blue)))
        fig_cov.add_trace(go.Scatter(x=[daily["visit_date"].min(), daily["visit_date"].max()], y=[80, 80], name="Mục tiêu 80%", line=dict(dash="dash", color=CFG.success_green, width=1.8)))
        cov_min = min(float(daily["covered_raw"].min()), float(daily["covered_acqr"].min())) * 100.0
        cov_max = max(float(daily["covered_raw"].max()), float(daily["covered_acqr"].max())) * 100.0
        fig_cov.update_layout(yaxis_title="Độ phủ PICP (%)", yaxis_range=[max(40.0, cov_min - 4.0), min(100.0, cov_max + 4.0)])
        st.plotly_chart(style_fig(fig_cov, 300, show_legend=True), use_container_width=True, config=PLOT_CFG)

# ==============================================================================
# TAB 4: MODEL QUALITY (RMSLE, WAPE, PINBALL, PICP) & STORE FORECAST VIEW
# ==============================================================================
with tab4:
    st.subheader("Chất lượng mô hình theo Thể loại & Chế độ ngày")
    diag_df = test_df.copy()
    q_star_eval = eval_res["crit_fractile"]
    y_act = diag_df["visitors"].to_numpy()
    y_pred_pt = diag_df["pred_gating"].to_numpy()
    y_qstar = np.expm1(np.clip(diag_df["qstar_raw"].to_numpy(), 0.0, 8.0))
    err_q = y_act - y_qstar

    diag_df["log_err2"] = (np.log1p(y_act) - np.log1p(y_pred_pt)) ** 2
    diag_df["abs_err"] = np.abs(y_act - y_pred_pt)
    diag_df["pinball_q"] = np.maximum(q_star_eval * err_q, (q_star_eval - 1.0) * err_q)
    diag_df["covered"] = ((y_act >= diag_df["acqr_lo"].to_numpy()) & (y_act <= diag_df["acqr_hi"].to_numpy())).astype(float)
    diag_df["regime"] = np.where(
        diag_df["holiday_flg"] == 1,
        "Ngày lễ",
        np.where(diag_df["is_weekend"] == 1, "Cuối tuần", "Ngày thường"),
    )

    def _agg_metrics(grouped_df):
        rows = []
        for name, grp in grouped_df:
            rows.append({
                "Phân khúc": name,
                "Số quán": int(grp["air_store_id"].nunique()),
                "RMSLE": float(np.sqrt(grp["log_err2"].mean())),
                "WAPE (%)": float(grp["abs_err"].sum() / max(1.0, grp["visitors"].sum()) * 100.0),
                f"Pinball (q*={q_star_eval:.2f})": float(grp["pinball_q"].mean()),
                "PICP (%)": float(grp["covered"].mean() * 100.0),
            })
        return pd.DataFrame(rows)

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown("**Theo loại hình nhà hàng (`air_genre_name`)**")
        by_genre = _agg_metrics(diag_df.groupby("air_genre_name")).sort_values("RMSLE")
        st.dataframe(
            by_genre.style.format({"RMSLE": "{:.4f}", "WAPE (%)": "{:.1f}%", f"Pinball (q*={q_star_eval:.2f})": "{:.2f}", "PICP (%)": "{:.1f}%"}),
            hide_index=True,
            use_container_width=True,
        )

    with col_d2:
        st.markdown("**Theo chế độ ngày (Thường / Cuối tuần / Lễ)**")
        by_regime = _agg_metrics(diag_df.groupby("regime"))
        st.dataframe(
            by_regime.style.format({"RMSLE": "{:.4f}", "WAPE (%)": "{:.1f}%", f"Pinball (q*={q_star_eval:.2f})": "{:.2f}", "PICP (%)": "{:.1f}%"}),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("---")
    f_c1, f_c2 = st.columns([2, 1])
    pick_store = f_c1.selectbox("Chọn quán xem chuỗi 42 ngày:", sorted(test_df["air_store_id"].unique())[:300])
    sdf = test_df[test_df["air_store_id"] == pick_store].sort_values("visit_date")
    dec_date = f_c2.selectbox("Ngày ra quyết định (vạch đánh dấu):", sdf["visit_date"].dt.date.tolist(), index=len(sdf) - 1)

    with st.container(border=True):
        st.markdown(f"**Thực tế vs Dự báo & Lượng đặt bàn — {pick_store} ({sdf['air_genre_name'].iloc[0]})**")
        st.caption("Cam nét liền: Thực tế · Xanh nét đứt: Dự báo Context-Gating · Dải xanh nhạt: Khoảng ACQR 80% · Xám chấm: Đặt bàn trước.")
        fig_store = go.Figure()
        fig_store.add_trace(
            go.Scatter(
                x=pd.concat([sdf["visit_date"], sdf["visit_date"][::-1]]),
                y=pd.concat([sdf["acqr_hi"], sdf["acqr_lo"][::-1]]),
                fill="toself",
                fillcolor="rgba(214, 232, 247, 0.75)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Khoảng ACQR 80%",
            )
        )
        fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["visitors"], name="Thực tế (khách)", mode="lines+markers", line=dict(color=CFG.actual_amber, width=2.2)))
        fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["pred_gating"], name="Dự báo Gating (khách)", line=dict(color=CFG.primary_blue, width=2.5, dash="dash")))
        fig_store.add_trace(go.Scatter(x=sdf["visit_date"], y=sdf["res_adv"], name="Đặt bàn đã biết (tối t-1)", line=dict(color="#64748B", width=1.6, dash="dot")))

        dec_ts = pd.Timestamp(dec_date)
        y_top = float(max(sdf["acqr_hi"].max(), sdf["visitors"].max())) * 1.05
        fig_store.add_trace(go.Scatter(
            x=[dec_ts, dec_ts], y=[0, y_top],
            mode="lines", name=f"Ngày quyết định ({dec_date})",
            line=dict(color=CFG.ink_primary, width=1.8, dash="dashdot"),
        ))
        fig_store.update_layout(yaxis_title="Số khách")
        st.plotly_chart(style_fig(fig_store, 360, show_legend=True), use_container_width=True, config=PLOT_CFG)

# ==============================================================================
# TAB 5: ASSUMPTIONS & LIMITATIONS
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
        <b>Giới hạn & Chống rò rỉ dữ liệu cần nêu rõ:</b>
        <ul>
          <li><b>Không rò rỉ dữ liệu (Zero Leakage):</b> Quyết định ngày t chỉ dùng biến trễ quá khứ và lượng đặt bàn đã chốt đến tối t-1; thông tin đặt bàn buổi sáng (đến 10h) chỉ dùng cho quyết định gọi thêm tối đa 2 nhân viên.</li>
          <li><b>Giới hạn gọi nhân sự sau 10h:</b> Hệ thống chưa tự động gọi thêm nhân viên lần hai nếu khách walk-in tăng đột biến sau 10h sáng; lượng thiếu được ghi nhận vào chi phí phạt mô phỏng.</li>
          <li><b>Giả định món ăn & quy mô:</b> Toàn bộ chi phí, lợi nhuận là kết quả mô phỏng dựa trên giả định phân bổ nhóm món theo từng loại hình quán và 3 bậc quy mô (Nhỏ / Trung bình / Lớn).</li>
        </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
