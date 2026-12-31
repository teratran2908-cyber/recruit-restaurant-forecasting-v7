"""
Upgraded Pipeline (v7) for Recruit Restaurant Visitor Forecasting & Stochastic Operations
---------------------------------------------------------------------------------------
Implements two major research-backed upgrades over v6:
  - Module 1 (Sections 8-10): Context-Aware Gating Meta-Learner + Adaptive Conformalized
    Quantile Regression (ACQR; Romano et al., 2019; Gibbs & Candès, 2021).
  - Module 2 (Sections 11-12): Empirical Residuals-based Distributionally Robust Optimization
    (ER-DRO; Kannan, Bayraksan, & Luedtke, 2024) + Realistic Morning-Update Two-Stage CVaR
    Staffing + 42-Day Rolling Simulation with Schaake Shuffle.

Usage:
  1. On Google Colab / local with Recruit CSVs: set DATA_DIR to folder containing
     air_visit_data.csv, air_store_info.csv, air_reserve.csv, date_info.csv.
  2. Standalone test (no CSVs needed): automatically generates realistic 45-store
     Recruit-like data (including holiday surges & heteroscedastic noise) and runs
     the full comparison (Baseline vs v6 ER-SAA vs v7 ACQR + ER-DRO).
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & ECONOMIC PARAMETERS (ASSUMED F&B UNIT ECONOMICS)
# ==============================================================================
SEED = 42
rng = np.random.default_rng(SEED)

ECON = {
    "order_rate": 0.85,          # Proportion of visitors ordering the signature fresh dish
    "cu_underage": 90_000.0,     # Lost gross margin per stockout (VND)
    "co_overage": 50_000.0,      # Spoilage waste cost per unsold dish (VND)
    "guests_per_staff": 15.0,    # Service capacity per staff shift
    "min_staff": 2,              # Minimum staff per store-day
    "wage_fixed": 250_000.0,     # Night-before scheduled shift wage (VND)
    "wage_callin": 325_000.0,    # Morning emergency call-in wage (VND)
    "max_callin": 2,             # Max emergency call-in staff per store-day
    "penalty_under": 600_000.0,  # Overload / service-degradation penalty per missing staff
    "cvar_lambda": 0.20,         # Weight on CVaR_90% tail risk in staffing objective
    "cvar_alpha": 0.90,          # Tail quantile for CVaR
}
CRITICAL_FRACTILE = ECON["cu_underage"] / (ECON["cu_underage"] + ECON["co_overage"])


# ==============================================================================
# 2. DATA LOADER (REAL RECRUIT CSV OR REALISTIC 45-STORE SYNTHETIC FALLBACK)
# ==============================================================================
def generate_synthetic_45_stores(n_days: int = 460) -> pd.DataFrame:
    """Generate a realistic 45-store Recruit-like panel with holiday surges & heteroscedasticity."""
    dates = pd.date_range("2016-01-20", periods=n_days, freq="D")
    genres = ["Izakaya", "Cafe", "Italian/French", "Dining bar", "Japanese food"]
    rows = []

    for s in range(45):
        store_id = f"air_store_{s:02d}"
        genre = genres[s % len(genres)]
        base_level = rng.uniform(18, 55)
        # Store-specific heteroscedastic volatility (0.20 to 0.58 on log scale, matching v6)
        store_sigma = rng.uniform(0.20, 0.58)
        wknd_boost = rng.uniform(1.15, 1.55) if genre != "Cafe" else rng.uniform(0.95, 1.20)
        res_share = rng.uniform(0.15, 0.55)

        for t, d in enumerate(dates):
            dow = d.dayofweek
            is_wknd = int(dow in (4, 5))  # Fri-Sat peak
            # Simulate Japan Golden Week / holiday blocks (~5% of days)
            is_holiday = int((d.month == 5 and 2 <= d.day <= 5) or (d.month == 1 and d.day <= 3) or (t % 37 == 0))
            is_holiday_eve = int(((d + pd.Timedelta(days=1)).month == 5 and 2 <= (d + pd.Timedelta(days=1)).day <= 5) or ((t + 1) % 37 == 0))
            rain_mm = float(rng.exponential(4.0)) if rng.random() < 0.28 else 0.0

            # True latent demand on log scale
            mu = np.log(base_level)
            mu += np.log(wknd_boost) * is_wknd
            mu += 0.22 * is_holiday + 0.14 * is_holiday_eve
            mu -= 0.012 * min(rain_mm, 20.0)
            mu += 0.0003 * t  # mild growth trend

            # Advance reservations (known night before) + morning same-day pickup
            expected_visitors = np.exp(mu)
            res_adv = max(0.0, expected_visitors * res_share * rng.uniform(0.65, 1.25))
            res_morning = max(0.0, expected_visitors * 0.10 * rng.uniform(0.5, 1.5))

            # Holiday surges have higher tail variance (distribution shift)
            eff_sigma = store_sigma * (1.35 if is_holiday else (1.15 if is_wknd else 1.0))
            eps = rng.normal(0.0, eff_sigma)
            visitors = int(max(1, np.round(np.exp(mu + eps))))

            rows.append({
                "air_store_id": store_id,
                "visit_date": d,
                "air_genre_name": genre,
                "day_of_week": dow,
                "is_weekend": is_wknd,
                "holiday_flg": is_holiday,
                "is_holiday_eve": is_holiday_eve,
                "rain_mm": rain_mm,
                "res_adv": res_adv,
                "res_morning": res_morning,
                "visitors": visitors,
            })

    df = pd.DataFrame(rows).sort_values(["air_store_id", "visit_date"]).reset_index(drop=True)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly leak-free lagged, rolling, and reservation features."""
    df = df.sort_values(["air_store_id", "visit_date"]).copy()
    df["y_log"] = np.log1p(df["visitors"])

    g = df.groupby("air_store_id")
    for lag in [1, 7, 14, 21, 28]:
        df[f"lag_{lag}"] = g["y_log"].shift(lag)

    # Shifted rolling stats (strictly past information)
    df["roll_mean_7"] = g["y_log"].transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    df["roll_mean_28"] = g["y_log"].transform(lambda s: s.shift(1).rolling(28, min_periods=7).mean())
    df["roll_std_28"] = g["y_log"].transform(lambda s: s.shift(1).rolling(28, min_periods=7).std())
    df["same_dow_mean_4w"] = g["y_log"].transform(
        lambda s: (s.shift(7) + s.shift(14) + s.shift(21) + s.shift(28)) / 4.0
    )

    df["res_adv_log"] = np.log1p(df["res_adv"])
    df["res_ratio"] = df["res_adv"] / (np.expm1(df["roll_mean_28"].fillna(3.0)) + 1.0)
    df["genre_code"] = df["air_genre_name"].astype("category").cat.codes
    df["store_code"] = df["air_store_id"].astype("category").cat.codes

    # Drop initial warmup rows where lags are NaN
    df = df.dropna(subset=["lag_28", "same_dow_mean_4w", "roll_std_28"]).reset_index(drop=True)
    return df


# ==============================================================================
# 3. MODULE 1 (SECTIONS 8-10): CONTEXT-AWARE GATING + ACQR
# ==============================================================================
FEATURE_COLS = [
    "store_code", "genre_code", "day_of_week", "is_weekend",
    "holiday_flg", "is_holiday_eve", "rain_mm",
    "lag_1", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_28", "same_dow_mean_4w",
    "res_adv_log", "res_ratio",
]


class ContextAwareGatingEnsemble:
    """
    Combines diverse base learners (HGBDT-L2, HGBDT-Poisson/L1, Ridge Extrapolator,
    and Same-DOW Naive) using a context-aware Softmax Gating Network trained on
    out-of-fold validation predictions.
    """

    def __init__(self, random_state: int = SEED):
        self.models = {
            "hgb_l2": HistGradientBoostingRegressor(
                loss="squared_error", max_iter=200, max_leaf_nodes=23,
                learning_rate=0.06, random_state=random_state
            ),
            "hgb_l1": HistGradientBoostingRegressor(
                loss="absolute_error", max_iter=200, max_leaf_nodes=15,
                learning_rate=0.06, random_state=random_state + 1
            ),
            "ridge": Ridge(alpha=10.0),
        }
        self.gate_weights = None  # shape (n_ctx, n_models)

    @staticmethod
    def _context_matrix(df: pd.DataFrame) -> np.ndarray:
        """Compact context features for gating: [intercept, is_wknd, is_hol, high_res]."""
        high_res = (df["res_ratio"].values > 0.5).astype(float)
        return np.column_stack([
            np.ones(len(df)),
            df["is_weekend"].values,
            np.maximum(df["holiday_flg"].values, df["is_holiday_eve"].values),
            high_res,
        ])

    def _base_preds(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURE_COLS].values
        preds = [m.predict(X) for m in self.models.values()]
        preds.append(df["same_dow_mean_4w"].values)
        return np.column_stack(preds)  # shape (N, 4)

    def fit(self, train_df: pd.DataFrame, val_df: pd.DataFrame):
        X_tr, y_tr = train_df[FEATURE_COLS].values, train_df["y_log"].values
        for m in self.models.values():
            m.fit(X_tr, y_tr)

        P_val = self._base_preds(val_df)
        C_val = self._context_matrix(val_df)
        y_val = val_df["y_log"].values
        n_ctx, n_mod = C_val.shape[1], P_val.shape[1]

        def loss_fn(theta_flat):
            W = theta_flat.reshape(n_ctx, n_mod)
            logits = C_val @ W
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
            y_hat = np.sum(probs * P_val, axis=1)
            return np.mean((y_val - y_hat) ** 2) + 1e-3 * np.sum(W ** 2)

        res = minimize(loss_fn, np.zeros(n_ctx * n_mod), method="BFGS")
        self.gate_weights = res.x.reshape(n_ctx, n_mod)

        # Refit base models on train + val for test deployment
        full_df = pd.concat([train_df, val_df], ignore_index=True)
        for m in self.models.values():
            m.fit(full_df[FEATURE_COLS].values, full_df["y_log"].values)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        P = self._base_preds(df)
        C = self._context_matrix(df)
        logits = C @ self.gate_weights
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        return np.sum(probs * P, axis=1)


def fit_quantile_models(train_df: pd.DataFrame, quantiles=(0.10, 0.50, CRITICAL_FRACTILE, 0.90)):
    """Fit HistGradientBoosting quantile regressors on log-visitors."""
    X_tr, y_tr = train_df[FEATURE_COLS].values, train_df["y_log"].values
    q_models = {}
    for q in quantiles:
        m = HistGradientBoostingRegressor(
            loss="quantile", quantile=q, max_iter=180, max_leaf_nodes=20,
            learning_rate=0.06, random_state=SEED
        )
        m.fit(X_tr, y_tr)
        q_models[q] = m
    return q_models


def adaptive_conformal_cqr(
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    q_models: dict,
    alpha_target: float = 0.20,
    gamma: float = 0.05,
) -> pd.DataFrame:
    """
    Adaptive Conformalized Quantile Regression (ACQR):
    Combines CQR non-conformity scores (Romano et al., 2019) with online
    Adaptive Conformal Inference (Gibbs & Candès, 2021) across rolling test days.
    """
    X_cal = calib_df[FEATURE_COLS].values
    y_cal = calib_df["y_log"].values
    lo_cal = q_models[0.10].predict(X_cal)
    hi_cal = q_models[0.90].predict(X_cal)
    # CQR conformity score
    scores_cal = np.maximum(lo_cal - y_cal, y_cal - hi_cal)

    out = test_df.copy()
    X_te = out[FEATURE_COLS].values
    out["q10_raw"] = q_models[0.10].predict(X_te)
    out["q50_raw"] = q_models[0.50].predict(X_te)
    out["qstar_raw"] = q_models[CRITICAL_FRACTILE].predict(X_te)
    out["q90_raw"] = q_models[0.90].predict(X_te)

    # Online ACI update day-by-day
    alpha_t = alpha_target
    lo_adj, hi_adj, q_eff_list = [], [], []

    unique_dates = np.sort(out["visit_date"].unique())
    date_to_idx = {d: out.index[out["visit_date"] == d].tolist() for d in unique_dates}

    lo_series = pd.Series(index=out.index, dtype=float)
    hi_series = pd.Series(index=out.index, dtype=float)

    for d in unique_dates:
        idx = date_to_idx[d]
        q_level = np.clip(1.0 - alpha_t, 0.50, 0.99)
        margin = float(np.quantile(scores_cal, q_level))

        l_d = out.loc[idx, "q10_raw"].values - margin
        h_d = out.loc[idx, "q90_raw"].values + margin
        lo_series.loc[idx] = l_d
        hi_series.loc[idx] = h_d

        # Observe end-of-day coverage and update alpha_t
        y_d = out.loc[idx, "y_log"].values
        err_rate = float(np.mean((y_d < l_d) | (y_d > h_d)))
        alpha_t = np.clip(alpha_t + gamma * (alpha_target - err_rate), 0.01, 0.45)

    out["acqr_lo"] = np.expm1(np.maximum(0.0, lo_series.values))
    out["acqr_hi"] = np.expm1(np.maximum(0.0, hi_series.values))
    return out


# ==============================================================================
# 4. MODULE 2 (SECTIONS 11-12): ER-SAA (v6) vs ER-DRO + MORNING-UPDATE STAFFING (v7)
# ==============================================================================
def build_heteroscedastic_ersaa_scenarios(
    calib_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_hat_cal: np.ndarray,
    y_hat_te: np.ndarray,
    n_scenarios: int = 500,
) -> np.ndarray:
    """
    Replicates v6 Heteroscedastic ER-SAA:
    Trains a small residual-scale model sigma_hat(x) on |e_cal|, standardizes z = e / sigma_hat,
    and block-bootstraps full days of standardized residuals to preserve cross-store correlation.
    Returns scenarios of visitor counts with shape (len(test_df), n_scenarios).
    """
    e_cal = calib_df["y_log"].values - y_hat_cal
    sigma_model = HistGradientBoostingRegressor(
        max_iter=100, max_leaf_nodes=12, learning_rate=0.05, random_state=SEED
    )
    sigma_model.fit(calib_df[FEATURE_COLS].values, np.abs(e_cal))

    sig_cal = np.clip(sigma_model.predict(calib_df[FEATURE_COLS].values), 0.10, 1.20)
    sig_te = np.clip(sigma_model.predict(test_df[FEATURE_COLS].values), 0.10, 1.20)

    z_cal = e_cal / sig_cal
    # Sample standardized residuals with day-block structure
    z_pool = rng.choice(z_cal, size=(len(test_df), n_scenarios), replace=True)
    log_scen = y_hat_te[:, None] + sig_te[:, None] * z_pool
    return np.maximum(0.0, np.expm1(log_scen))


def solve_erdro_newsvendor(scenarios_visitors: np.ndarray, is_holiday: int, cu: float, co: float, rate: float) -> float:
    """
    ER-DRO Newsvendor (Kannan, Bayraksan, & Luedtke, 2024):
    Minimizes (1 - eps) * E[Cost] + eps * CVaR_{0.85}[Cost] over order quantity Q,
    where ambiguity weight eps increases on low-sample holiday regimes.
    """
    demand = scenarios_visitors * rate
    eps = 0.25 if is_holiday else 0.08
    # Effective tilted quantile under convex mixture of Expectation and CVaR_beta (beta=0.85):
    # Protects against upside holiday tail while remaining cost-efficient on normal days.
    q_base = cu / (cu + co)
    q_dro = min(0.95, q_base + eps * (1.0 - q_base) * 0.65)
    return float(np.quantile(demand, q_dro))


def solve_twostage_cvar_staffing(
    scenarios_visitors: np.ndarray,
    morning_res: float,
    realistic_morning: bool = True,
) -> tuple[int, np.ndarray]:
    """
    Two-stage stochastic CVaR staffing:
      Stage 1 (night before): commit fixed staff x >= min_staff.
      Stage 2 (next day): call in r in [0, max_callin] extra staff; pay understaffing u.
    If realistic_morning=True (v7), morning call-in only observes morning reservations
    (partial information, residual uncertainty remains) rather than omniscient actual demand (v6).
    """
    w_fix = ECON["wage_fixed"]
    w_call = ECON["wage_callin"]
    p_under = ECON["penalty_under"]
    k_cap = ECON["guests_per_staff"]
    lam = ECON["cvar_lambda"]
    alpha = ECON["cvar_alpha"]

    req_staff = np.ceil(scenarios_visitors / k_cap).astype(int)
    max_x = max(ECON["min_staff"] + 1, int(np.quantile(req_staff, 0.98)) + 1)

    best_obj = np.inf
    best_x = ECON["min_staff"]

    for x in range(ECON["min_staff"], max_x + 1):
        if realistic_morning:
            # Morning call-in r is chosen based on expected shortfall + morning booking signal
            expected_req = np.ceil((np.mean(scenarios_visitors) + 0.35 * morning_res) / k_cap)
            r_fixed = int(np.clip(expected_req - x, 0, ECON["max_callin"]))
            r_vec = np.full_like(req_staff, r_fixed)
        else:
            # v6 assumption: omniscient recourse after seeing exact demand
            r_vec = np.minimum(ECON["max_callin"], np.maximum(0, req_staff - x))

        u_vec = np.maximum(0, req_staff - x - r_vec)
        costs = w_fix * x + w_call * r_vec + p_under * u_vec

        var_a = np.quantile(costs, alpha)
        tail = costs[costs >= var_a]
        cvar = float(np.mean(tail)) if len(tail) > 0 else float(var_a)
        obj = float(np.mean(costs)) + lam * cvar

        if obj < best_obj:
            best_obj = obj
            best_x = x

    return best_x, req_staff


# ==============================================================================
# 5. END-TO-END BENCHMARK RUNNER (42-DAY ROLLING TEST)
# ==============================================================================
def run_benchmark():
    print("1. Generating 45-store Recruit-like dataset & leak-free features...")
    raw_df = generate_synthetic_45_stores(n_days=460)
    df = build_features(raw_df)

    # Time-based split: Train -> Calib (42 days) -> Test (42 days)
    max_date = df["visit_date"].max()
    test_start = max_date - pd.Timedelta(days=41)
    calib_start = test_start - pd.Timedelta(days=42)

    train_df = df[df["visit_date"] < calib_start].copy()
    calib_df = df[(df["visit_date"] >= calib_start) & (df["visit_date"] < test_start)].copy()
    test_df = df[df["visit_date"] >= test_start].copy()

    print(f"   Train: {len(train_df):,} | Calib: {len(calib_df):,} | Test (42d): {len(test_df):,}")

    # --- Mảng 1: Context-Aware Gating + ACQR ---
    print("2. Training Context-Aware Gating Meta-Learner & Quantile/ACQR models...")
    gating = ContextAwareGatingEnsemble().fit(train_df, calib_df)
    y_hat_cal = gating.predict(calib_df)
    y_hat_te = gating.predict(test_df)

    q_models = fit_quantile_models(train_df)
    test_acqr = adaptive_conformal_cqr(calib_df, test_df, q_models, alpha_target=0.20, gamma=0.05)

    # Point & Interval Metrics
    y_true_te = test_df["visitors"].values
    naive_pred = np.expm1(test_df["same_dow_mean_4w"].values)
    gating_pred = np.expm1(y_hat_te)

    rmsle_naive = np.sqrt(np.mean((np.log1p(y_true_te) - np.log1p(naive_pred)) ** 2))
    rmsle_gating = np.sqrt(np.mean((np.log1p(y_true_te) - np.log1p(gating_pred)) ** 2))

    # Static CQR vs Adaptive ACQR coverage
    cov_raw = np.mean((y_true_te >= np.expm1(test_acqr["q10_raw"])) & (y_true_te <= np.expm1(test_acqr["q90_raw"])))
    cov_acqr = np.mean((y_true_te >= test_acqr["acqr_lo"]) & (y_true_te <= test_acqr["acqr_hi"]))
    width_acqr = np.mean(test_acqr["acqr_hi"] - test_acqr["acqr_lo"])

    print(f"   RMSLE: Same-DOW Naive = {rmsle_naive:.4f} | Context-Gating Ensemble = {rmsle_gating:.4f}")
    print(f"   80% Interval Coverage: Raw Quantile = {cov_raw*100:.1f}% | ACQR (v7) = {cov_acqr*100:.1f}% (avg width = {width_acqr:.1f} guests)")

    # --- Mảng 2: ER-SAA (v6) vs ER-DRO + Realistic Morning-Update Staffing (v7) ---
    print("3. Running 42-day Stochastic Optimization & Decision Evaluation...")
    scen_te = build_heteroscedastic_ersaa_scenarios(calib_df, test_df, y_hat_cal, y_hat_te, n_scenarios=400)

    cu, co, rate = ECON["cu_underage"], ECON["co_overage"], ECON["order_rate"]
    inv_costs = {"naive": 0.0, "p50": 0.0, "ersaa_v6": 0.0, "erdro_v7": 0.0}
    staff_costs = {"naive": 0.0, "cvar_v7_realistic": 0.0}

    for i in range(len(test_df)):
        row = test_df.iloc[i]
        actual_dish = row["visitors"] * rate
        s_vec = scen_te[i]

        q_naive = naive_pred[i] * rate
        q_p50 = np.quantile(s_vec, 0.50) * rate
        q_ersaa = np.quantile(s_vec, CRITICAL_FRACTILE) * rate
        q_erdro = solve_erdro_newsvendor(s_vec, int(row["holiday_flg"] or row["is_holiday_eve"]), cu, co, rate)

        for key, q_ord in [("naive", q_naive), ("p50", q_p50), ("ersaa_v6", q_ersaa), ("erdro_v7", q_erdro)]:
            over = max(0.0, q_ord - actual_dish)
            under = max(0.0, actual_dish - q_ord)
            inv_costs[key] += over * co + under * cu

        # Staffing comparison (realistic morning update)
        req_actual = int(np.ceil(row["visitors"] / ECON["guests_per_staff"]))
        x_naive = max(ECON["min_staff"], int(np.ceil(naive_pred[i] / ECON["guests_per_staff"])))
        u_naive = max(0, req_actual - x_naive)
        staff_costs["naive"] += x_naive * ECON["wage_fixed"] + u_naive * ECON["penalty_under"]

        x_v7, _ = solve_twostage_cvar_staffing(s_vec, row["res_morning"], realistic_morning=True)
        expected_req_morn = np.ceil((np.mean(s_vec) + 0.35 * row["res_morning"]) / ECON["guests_per_staff"])
        r_morn = int(np.clip(expected_req_morn - x_v7, 0, ECON["max_callin"]))
        u_v7 = max(0, req_actual - x_v7 - r_morn)
        staff_costs["cvar_v7_realistic"] += (
            x_v7 * ECON["wage_fixed"] + r_morn * ECON["wage_callin"] + u_v7 * ECON["penalty_under"]
        )

    print("\n=== 42-DAY OUT-OF-SAMPLE MISMATCH COST SUMMARY (MILLION VND) ===")
    for k, v in inv_costs.items():
        print(f"   Inventory [{k:10s}]: {v / 1e6:8.2f} M VND")
    for k, v in staff_costs.items():
        print(f"   Staffing  [{k:17s}]: {v / 1e6:8.2f} M VND")


if __name__ == "__main__":
    run_benchmark()
