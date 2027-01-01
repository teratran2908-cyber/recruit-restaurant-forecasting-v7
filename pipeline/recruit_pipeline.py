# File sinh tự động từ recruit_full_pipeline_v7.ipynb (giữ nguyên code).
# Bỏ ô pip và ô ghi app.py của notebook; thêm ô xuất dữ liệu cho app ở cuối.
from __future__ import annotations
import matplotlib
matplotlib.use("Agg")
from IPython.display import display as _display

def display(x):
    print(x.data if type(x).__name__ == "Markdown" else x)

# %% cell c8c7660a

import hashlib
import json
import os
import random
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import xgboost as xgb
from catboost import CatBoostRegressor
from scipy.optimize import Bounds, LinearConstraint, linprog, milp, nnls
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, QuantileRegressor, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch import nn

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
FAST = os.environ.get("FAST") == "1"
DOWNLOADS = Path.home() / "Downloads"


@dataclass
class Config:
    data_dir: Path = Path(os.environ.get("DATA_DIR", DOWNLOADS / "recruit-restaurant-visitor-forecasting"))
    weather_csv: Path = Path(os.environ.get("WEATHER_CSV", DOWNLOADS / "quan_thoi_tiet.csv"))
    out_dir: Path = Path("outputs_v3")
    seed: int = 42
    test_days: int = 42
    n_folds: int = 4
    n_stores: int = 45
    min_days: int = 360          # v2 đặt 400 trên toàn kỳ; kỳ trước test ngắn hơn 42 ngày
    min_coverage: float = 0.80
    min_res_ratio: float = 0.30
    cutoff_hour: int = 21            # chốt đặt bàn lúc 21:00 ngày ra quyết định
    half_life: float = 180.0         # ngày, cho trọng số giảm dần theo thời gian
    coverage: float = 0.80
    aci_gamma: float = 0.02
    # ---- GIẢ ĐỊNH KINH DOANH (dữ liệu Recruit không có các số này) ----
    price: float = 140_000.0         # giá bán một suất
    cost: float = 50_000.0           # giá vốn một suất
    attach_rate: float = 0.85        # tỷ lệ khách gọi món cá (55% ăn sống + 30% nấu)
    share_2d: float = 0.40           # tỷ lệ suất dùng nguyên liệu để được 2 ngày
    guests_per_staff: int = 15
    min_staff: int = 2
    wage_shift: float = 250_000.0
    short_staff_cost: float = 600_000.0
    max_staff_change: int = 2
    mc_scenarios: int = 500 if FAST else 3000

    @property
    def cu(self) -> float:
        return self.price - self.cost

    @property
    def co(self) -> float:
        return self.cost

    @property
    def q_star(self) -> float:
        return self.cu / (self.cu + self.co)


CFG = Config()
CFG.out_dir.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = CFG.seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed()


def to_guests(log_pred):
    return np.expm1(np.clip(log_pred, 0, 8))


def rmsle(y, p):
    return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2)))


def pinball(y, p, q):
    d = np.asarray(y, float) - np.asarray(p, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def money_loss(y, order, c_over=CFG.co, c_under=CFG.cu):
    return c_over * np.maximum(order - y, 0) + c_under * np.maximum(y - order, 0)


def score(y, p):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)
    return {"RMSLE": rmsle(y, p), "MAE": np.mean(np.abs(y - p)), "RMSE": np.sqrt(np.mean((y - p) ** 2)),
            "R2": r2_score(y, p), "WAPE": np.abs(y - p).sum() / y.sum(), "pinball_q*": pinball(y, p, CFG.q_star)}


print(f"Critical fractile q* = {CFG.q_star:.3f} | FAST={FAST}")

# %% cell 39f4c2d4
from IPython.display import Markdown


def nhan_xet(thay_gi, lam_gi, y_nghia):
    """In nhận xét dưới mỗi kết quả; số liệu lấy trực tiếp từ lần chạy này."""
    display(Markdown(f"**Thấy gì:** {thay_gi}\n\n**Xử lý:** {lam_gi}\n\n**Ý nghĩa cho quán:** {y_nghia}"))

# %% cell ff729113
TABLES = ["air_visit_data", "air_reserve", "hpg_reserve", "store_id_relation", "air_store_info", "date_info"]


def find_table(name):
    for ext in (".csv", ".csv.zip", ".csv.gz"):
        path = CFG.data_dir / f"{name}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Không tìm thấy {name} trong {CFG.data_dir}")


raw = {name: pd.read_csv(find_table(name)) for name in TABLES}

data_dictionary = pd.DataFrame([
    {"bảng": t, "cột": c, "kiểu": str(df[c].dtype), "số dòng": len(df),
     "% thiếu": round(100 * df[c].isna().mean(), 2), "số giá trị khác nhau": df[c].nunique()}
    for t, df in raw.items() for c in df.columns])
display(data_dictionary)

# %% cell bc40fe95
audit, funnel = [], []


def contract(table, df, rules):
    keep = pd.Series(True, index=df.index)
    for name, ok in rules.items():
        ok = ok.fillna(False).astype(bool)
        audit.append({"bảng": table, "luật": name, "số dòng vi phạm": int((~ok).sum())})
        keep &= ok
    return df[keep].copy()


def step(name, df, key="air_store_id"):
    funnel.append({"bước": name, "số dòng": len(df), "số quán": df[key].nunique()})


v = raw["air_visit_data"].copy()
step("visit gốc", v)
v["visit_date"] = pd.to_datetime(v.visit_date, errors="coerce")
v = contract("visit", v, {"ngày hợp lệ": v.visit_date.between("2016-01-01", "2017-05-31"),
                          "mã air_": v.air_store_id.astype(str).str.startswith("air_"),
                          "0 < khách <= 1000": v.visitors.between(1, 1000)})
audit.append({"bảng": "visit", "luật": "trùng (quán, ngày) -> cộng",
              "số dòng vi phạm": int(v.duplicated(["air_store_id", "visit_date"]).sum())})
visit = v.groupby(["air_store_id", "visit_date"], as_index=False).visitors.sum()
step("visit sạch", visit)


def clean_reservations(table, id_col):
    r = raw[table].copy()
    r["visit_datetime"] = pd.to_datetime(r.visit_datetime, errors="coerce")
    r["reserve_datetime"] = pd.to_datetime(r.reserve_datetime, errors="coerce")
    r = contract(table, r, {"thời gian đọc được": r.visit_datetime.notna() & r.reserve_datetime.notna(),
                            "đặt trước giờ đến": r.reserve_datetime <= r.visit_datetime,
                            "1 <= số khách <= 100": r.reserve_visitors.between(1, 100)})
    r["dup_flag"] = r.duplicated([id_col, "visit_datetime", "reserve_datetime", "reserve_visitors"]).astype(int)
    audit.append({"bảng": table, "luật": "trùng hoàn toàn (chỉ gắn cờ)", "số dòng vi phạm": int(r.dup_flag.sum())})
    return r


relation = raw["store_id_relation"].drop_duplicates()
assert relation.hpg_store_id.is_unique and relation.air_store_id.is_unique, "Quan hệ HPG-AIR không 1-1"
air = clean_reservations("air_reserve", "air_store_id").assign(source="air")
hpg = clean_reservations("hpg_reserve", "hpg_store_id").merge(relation, on="hpg_store_id").assign(source="hpg")
cols = ["air_store_id", "visit_datetime", "reserve_datetime", "reserve_visitors", "dup_flag", "source"]
reservations = pd.concat([air[cols], hpg[cols]], ignore_index=True)
reservations["visit_date"] = reservations.visit_datetime.dt.normalize()
reservations["lead_days"] = (reservations.visit_date - reservations.reserve_datetime.dt.normalize()).dt.days

info = raw["air_store_info"].copy()
parts = info.air_area_name.astype(str).str.split(" ", n=2, expand=True).reindex(columns=[0, 1, 2])
info["prefecture"], info["city"] = parts[0].fillna("?"), parts[1].fillna("?")

calendar = raw["date_info"].rename(columns={"calendar_date": "date"})
calendar["date"] = pd.to_datetime(calendar.date)
display(pd.DataFrame(audit))

# %% cell 3bdc77ac
audit_df = pd.DataFrame(audit)
loai = audit_df[~audit_df["luật"].str.startswith("trùng")]["số dòng vi phạm"].sum()
nhan_xet(f"có {loai:,.0f} lượt vi phạm luật làm sạch trên tổng {sum(len(raw[t]) for t in ['air_visit_data', 'air_reserve', 'hpg_reserve']):,} dòng khách và đặt bàn.",
         "loại dòng vi phạm; đặt bàn trùng hoàn toàn chỉ gắn cờ vì có thể là hai nhóm khách thật.",
         "quyết định nhập hàng không bị kéo lệch bởi bản ghi vô lý.")

# %% cell 89a875d7
LAST_DATE = visit.visit_date.max()
DAY = pd.Timedelta(days=1)
TEST_START = LAST_DATE - (CFG.test_days - 1) * DAY
CALIB_START = TEST_START - CFG.test_days * DAY
FOLD_STARTS = [CALIB_START - CFG.test_days * k * DAY for k in range(CFG.n_folds, 0, -1)]
STARTS = FOLD_STARTS + [CALIB_START, TEST_START]
WINDOWS = {name: (s, s + (CFG.test_days - 1) * DAY)
           for name, s in zip([f"fold{i + 1}" for i in range(CFG.n_folds)] + ["calib", "test"], STARTS)}

pre = visit[visit.visit_date < TEST_START]
stats = pre.groupby("air_store_id").size().rename("open_days").to_frame()
stats["res_days"] = reservations[reservations.visit_date < TEST_START].groupby("air_store_id").visit_date.nunique()
stats = stats.fillna(0)
stats["coverage"] = stats.open_days / ((TEST_START - visit.visit_date.min()).days)
stats["res_ratio"] = stats.res_days / stats.open_days
eligible = stats[(stats.open_days >= CFG.min_days) & (stats.coverage >= CFG.min_coverage)
                 & (stats.res_ratio >= CFG.min_res_ratio)]
# Danh sách quán: đúng 45 quán trong file thời tiết. Không có file thì chọn theo tiêu chí.
if CFG.weather_csv.exists():
    ids = pd.read_csv(CFG.weather_csv, usecols=["air_store_id"], encoding="utf-8-sig").air_store_id.unique()
    STORES = sorted(set(ids) & set(visit.air_store_id))
    print(f"Lấy {len(STORES)}/{len(ids)} quán từ file thời tiết; "
          f"{len(set(STORES) & set(eligible.index))} quán đạt tiêu chí tính trên dữ liệu trước test")
else:
    STORES = sorted(eligible.sort_values(["coverage", "res_days"], ascending=False).head(CFG.n_stores).index)
assert len(STORES) >= 5, "Quá ít quán: kiểm tra air_store_id trong file thời tiết"
step("45 quán", visit[visit.air_store_id.isin(STORES)])
display(pd.DataFrame(funnel))
print(f"{len(STORES)} quán (đủ tiêu chí: {len(eligible)})")
display(pd.DataFrame(WINDOWS, index=["từ", "đến"]).T)

# %% cell 6a2c55c9
keep = pd.Series(True, index=stats.index)
rows_sel = [("Có dữ liệu trước test", len(keep), 0)]
for name, cond in [
    (f"Ít nhất {CFG.min_days} ngày mở cửa", stats.open_days >= CFG.min_days),
    (f"Độ phủ từ {CFG.min_coverage:.0%}", stats.coverage >= CFG.min_coverage),
    (f"Từ {CFG.min_res_ratio:.0%} số ngày có đặt bàn", stats.res_ratio >= CFG.min_res_ratio),
]:
    before = keep.sum()
    keep &= cond
    rows_sel.append((name, int(keep.sum()), int(before - keep.sum())))
selection_funnel = pd.DataFrame(rows_sel, columns=["tiêu chí", "số quán còn lại", "bị loại"])
display(selection_funnel)
selection_funnel.plot.barh(x="tiêu chí", y="số quán còn lại", legend=False, figsize=(10, 3),
                           title="Phễu chọn quán").invert_yaxis()
plt.tight_layout()
plt.savefig(CFG.out_dir / "store_funnel.png", dpi=130)
plt.show()

n_ok = len(set(STORES) & set(eligible.index))
nguon = "file thời tiết" if CFG.weather_csv.exists() else "tiêu chí chọn"
nhan_xet(f"{len(stats):,} quán ban đầu, {len(eligible)} quán đạt đủ tiêu chí. Mẫu phân tích gồm {len(STORES)} quán (lấy theo {nguon}), "
         f"trong đó {n_ok} quán đạt đủ tiêu chí.",
         "phân tích trên mẫu này. " + ("Cả mẫu đều đạt tiêu chí." if n_ok == len(STORES)
                                       else f"{len(STORES) - n_ok} quán không đạt, cần nêu rõ trong báo cáo."),
         "kết luận áp dụng cho quán hoạt động đều và có đặt bàn, chưa áp dụng cho quán mới.")

# %% cell 8faa98c9
mix = pd.DataFrame({
    "toàn bộ (%)": info.air_genre_name.value_counts(normalize=True) * 100,
    "mẫu (%)": info[info.air_store_id.isin(STORES)].air_genre_name.value_counts(normalize=True) * 100,
}).fillna(0).sort_values("mẫu (%)", ascending=False)
display(mix.round(1))
top = mix.index[0]
nhan_xet(f"thể loại nhiều nhất trong mẫu là {top} ({mix.iloc[0]['mẫu (%)']:.0f}%, toàn bộ là {mix.iloc[0]['toàn bộ (%)']:.0f}%).",
         "báo cáo sai số theo thể loại ở mục 12.",
         "thể loại chiếm ít trong mẫu thì kết quả cho thể loại đó kém chắc chắn hơn.")

# %% cell f983a2d6
WEATHER_MAP = {
    "avg_temperature": "temp", "high_temperature": "temp_high", "low_temperature": "temp_low",
    "precipitation": "precip", "hours_sunlight": "sun", "solar_radiation": "solar",
    "avg_wind_speed": "wind", "avg_humidity": "humidity", "avg_vapor_pressure": "vapor",
    "avg_sea_pressure": "pressure", "cloud_cover": "cloud",
}


def load_weather():
    if not CFG.weather_csv.exists():
        print("CẢNH BÁO: không thấy", CFG.weather_csv, "-> bỏ các feature thời tiết")
        return None
    raw_w = pd.read_csv(CFG.weather_csv, encoding="utf-8-sig", parse_dates=["calendar_date"])
    raw_w = raw_w[raw_w.air_store_id.isin(STORES)]
    assert not raw_w.duplicated(["air_store_id", "calendar_date"]).any(), "Trùng (quán, ngày)"

    w = raw_w[["air_store_id", "calendar_date", *WEATHER_MAP]].rename(
        columns={"calendar_date": "date", **WEATHER_MAP}).reset_index(drop=True)
    w["temp_range"] = w.temp_high - w.temp_low
    w["heavy_rain"] = (w.precip >= 10).astype(float).where(w.precip.notna())
    w["precip_missing"] = w.precip.isna().astype(int)
    snow = raw_w[["deepest_snowfall", "total_snowfall"]].fillna(0).max(axis=1)
    w["snow"] = (snow > 0).astype(int).to_numpy()

    print(f"{w.air_store_id.nunique()} quán | {w.date.min().date()} -> {w.date.max().date()} | {len(w):,} dòng")
    print("% thiếu:", w.isna().mean().mul(100).round(1).loc[lambda x: x > 0].to_dict())
    stations = raw_w.drop_duplicates("air_store_id")
    print(f"Số trạm: {stations.station_id.nunique()} | khoảng cách quán-trạm (km): "
          f"trung vị {stations.khoang_cach_km.median():.1f}, lớn nhất {stations.khoang_cach_km.max():.1f}")
    return w


weather = load_weather()

# %% cell 865e1a4d
dates = pd.date_range(visit.visit_date.min(), LAST_DATE)
panel = pd.MultiIndex.from_product([STORES, dates], names=["air_store_id", "date"]).to_frame(index=False)
panel = panel.merge(visit.rename(columns={"visit_date": "date"}), how="left", on=["air_store_id", "date"])
panel = panel.merge(info[["air_store_id", "air_genre_name", "prefecture", "latitude", "longitude"]],
                    on="air_store_id", how="left")
cal = calendar[["date", "holiday_flg"]].drop_duplicates("date").sort_values("date").set_index("date")
cal = cal.reindex(pd.date_range(dates.min(), LAST_DATE + 30 * DAY), fill_value=0).rename_axis("date").reset_index()
cal["dow"] = cal.date.dt.dayofweek
cal["weekend"] = (cal.dow >= 5).astype(int)
cal["pre_off"] = ((cal.holiday_flg.shift(-1) == 1) | (cal.dow.shift(-1) >= 5)).astype(int)
cal["post_holiday"] = cal.holiday_flg.shift(1).fillna(0).astype(int)
cal["payday"] = cal.date.dt.day.between(24, 27).astype(int)
md = cal.date.dt.strftime("%m-%d")
cal["golden_week"] = md.between("04-29", "05-05").astype(int)
cal["obon"] = md.between("08-13", "08-16").astype(int)
cal["year_end"] = ((md >= "12-28") | (md <= "01-03")).astype(int)
cal["month"] = cal.date.dt.month
off = cal.date[cal.holiday_flg == 1].to_numpy()
next_off = np.searchsorted(off, cal.date.to_numpy())
cal["days_to_holiday"] = [min((off[i] - d) / np.timedelta64(1, "D"), 30) if i < len(off) else 30
                          for i, d in zip(next_off, cal.date.to_numpy())]
panel = panel.merge(cal, on="date", how="left")
if weather is not None:
    panel = panel.merge(weather, on=["air_store_id", "date"], how="left")
panel = panel.sort_values(["air_store_id", "date"]).reset_index(drop=True)

eda = panel[(panel.date < TEST_START) & panel.visitors.notna()]
fig, ax = plt.subplots(3, 2, figsize=(16, 14))
sns.histplot(eda.visitors, bins=50, ax=ax[0, 0]).set_title("Phân phối số khách (lệch phải)")
sns.histplot(np.log1p(eda.visitors), bins=40, ax=ax[0, 1]).set_title("Sau log1p")
eda.groupby("date").visitors.sum().plot(ax=ax[1, 0], title="Tổng khách theo ngày")
sns.heatmap(eda.pivot_table("visitors", "air_genre_name", "dow"), ax=ax[1, 1], cmap="Blues", annot=True, fmt=".0f")
ax[1, 1].set_title("Khách trung bình: thể loại × thứ (0 = thứ Hai)")
kind = np.select([eda.holiday_flg == 1, eda.pre_off == 1, eda.post_holiday == 1],
                 ["ngày lễ", "trước ngày nghỉ", "sau lễ"], "ngày thường")
sns.boxplot(x=kind, y=eda.visitors, ax=ax[2, 0], showfliers=False).set_title("Hiệu ứng ngày lễ")
sns.heatmap(panel.pivot(index="air_store_id", columns="date", values="visitors").isna(),
            ax=ax[2, 1], cbar=False, yticklabels=False, xticklabels=60)
ax[2, 1].set_title("Ô sáng/tối: ngày không có ghi nhận")
plt.tight_layout()
plt.savefig(CFG.out_dir / "eda_overview.png", dpi=130)
plt.show()

# %% cell 470f4560
r = reservations[reservations.air_store_id.isin(STORES) & (reservations.visit_date < TEST_START)].merge(
    info[["air_store_id", "air_genre_name"]], on="air_store_id")
curve = pd.DataFrame({k: r[r.lead_days >= k].groupby("air_genre_name").reserve_visitors.sum()
                      for k in range(15)}).div(r.groupby("air_genre_name").reserve_visitors.sum(), axis=0)
curve.T.plot(figsize=(11, 4), title="Tỷ lệ khách đã đặt trước ít nhất k ngày")
plt.gca().invert_xaxis()
plt.xlabel("k ngày trước khi đến")
plt.savefig(CFG.out_dir / "eda_pickup_curve.png", dpi=130)
plt.show()

booked = r.groupby(["air_store_id", "visit_date"]).reserve_visitors.sum().rename("booked").reset_index()
pair = eda.merge(booked, left_on=["air_store_id", "date"], right_on=["air_store_id", "visit_date"])
conclusions = [
    ("Số khách lệch phải", f"skew = {eda.visitors.skew():.2f}", "Train trên log1p, báo cáo RMSLE"),
    ("Khác nhau theo thứ", f"max/min = {eda.groupby('dow').visitors.mean().pipe(lambda s: s.max() / s.min()):.2f}",
     "Trung bình cùng thứ, biến thứ"),
    ("Đặt bàn liên quan lượng khách", f"Spearman = {pair.booked.corr(pair.visitors, method='spearman'):.2f}",
     "Feature đặt bàn và pickup"),
    ("Có ngày không ghi nhận", f"{100 * panel.visitors.isna().mean():.1f}% ô", "Không điền 0, không chấm"),
]
if weather is not None and "precip" in eda:
    base = eda.groupby(["air_store_id", "dow"]).visitors.transform("median")
    rainy = eda.precip.fillna(0) >= 10
    effect = (eda.visitors / base)[rainy].median() - (eda.visitors / base)[~rainy].median()
    conclusions.append(("Mưa từ 10 mm", f"chênh {100 * effect:+.1f}% so với ngày khô",
                        "Kiểm chứng tiếp bằng ablation"))
eda_conclusions = pd.DataFrame(conclusions, columns=["phát hiện", "số liệu", "quyết định"])
display(eda_conclusions)

# %% cell f976ed8f
dow_mean = eda.groupby("dow").visitors.mean()
thu = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"]
nhan_xet(f"đông nhất là {thu[dow_mean.idxmax()]} (trung bình {dow_mean.max():.0f} khách), vắng nhất là {thu[dow_mean.idxmin()]} ({dow_mean.min():.0f} khách).",
         "đưa thứ trong tuần, trung bình cùng thứ, ngày lễ và đặt bàn vào feature.",
         "lượng nhập và số người không nên cố định cả tuần.")

# %% cell v7-2
hpg_info = pd.read_csv(find_table("hpg_store_info"))
own_hpg = dict(zip(relation.air_store_id, relation.hpg_store_id))
air_xy = info.set_index("air_store_id").loc[STORES, ["latitude", "longitude"]]
hlat, hlon = np.radians(hpg_info.latitude.to_numpy()), np.radians(hpg_info.longitude.to_numpy())
KNN_LINKS = []
for store, (la, lo) in zip(STORES, np.radians(air_xy.to_numpy())):
    d = 12742 * np.arcsin(np.sqrt(np.sin((hlat - la) / 2) ** 2 + np.cos(la) * np.cos(hlat) * np.sin((hlon - lo) / 2) ** 2))
    d = np.where(hpg_info.hpg_store_id.to_numpy() == own_hpg.get(store), np.inf, d)     # không lấy chính quán
    for j in np.argsort(d)[:20]:
        KNN_LINKS.append((store, hpg_info.hpg_store_id.iat[j], 1 / (d[j] + 0.1)))
KNN_LINKS = pd.DataFrame(KNN_LINKS, columns=["air_store_id", "hpg_store_id", "w"])

hpg_all = raw["hpg_reserve"]
hpg_all = hpg_all[hpg_all.hpg_store_id.isin(KNN_LINKS.hpg_store_id)].copy()
for col in ("visit_datetime", "reserve_datetime"):
    hpg_all[col] = pd.to_datetime(hpg_all[col])
hpg_all["visit_date"] = hpg_all.visit_datetime.dt.normalize()


def knn_demand(h):
    cut = hpg_all.visit_date - h * DAY + pd.Timedelta(hours=CFG.cutoff_hour)
    daily = hpg_all[hpg_all.reserve_datetime <= cut].groupby(["hpg_store_id", "visit_date"], as_index=False).reserve_visitors.sum()
    m = KNN_LINKS.merge(daily, on="hpg_store_id")
    m["v"] = m.w * m.reserve_visitors
    out = m.groupby(["air_store_id", "visit_date"]).v.sum() / KNN_LINKS.groupby("air_store_id").w.sum()
    return out.rename("hpg_knn_demand_idx").reset_index().rename(columns={"visit_date": "date"})


print(f"[✓] {len(KNN_LINKS)} liên kết | {len(hpg_all):,} lượt đặt HPG lân cận")

# %% cell 28f76efa
cluster_data = panel[(panel.date < FOLD_STARTS[0]) & panel.visitors.notna()]
profile = cluster_data.pivot_table("visitors", "air_store_id", "dow").reindex(STORES)
profile = profile.div(profile.mean(axis=1), axis=0).fillna(1)
clusters = pd.Series(KMeans(min(4, len(STORES)), n_init=20, random_state=CFG.seed).fit_predict(profile),
                     index=profile.index)

coords = info.set_index("air_store_id").loc[STORES, ["latitude", "longitude"]]
lat, lon = np.radians(coords.latitude.to_numpy()), np.radians(coords.longitude.to_numpy())
hav = (np.sin((lat[:, None] - lat[None]) / 2) ** 2
       + np.cos(lat[:, None]) * np.cos(lat[None]) * np.sin((lon[:, None] - lon[None]) / 2) ** 2)
DIST_KM = 6371 * 2 * np.arcsin(np.sqrt(hav))
NEIGHBOR = ((DIST_KM <= 1.5) & ~np.eye(len(STORES), dtype=bool)).astype(float)

CAT = ["air_store_id", "air_genre_name", "prefecture"]
GROUPS = {
    "lịch": ["dow", "weekend", "holiday_flg", "pre_off", "post_holiday", "payday", "golden_week", "obon",
             "year_end", "month", "days_to_holiday"],
    "lịch sử": ["last_1", "last_2", "dow_1", "dow_2", "dow_3", "dow_4", "dow_mean4", "dow_mean8", "ewm_7",
                "ewm_28", *[f"{s}_{w}" for s in ("mean", "median", "std", "open") for w in (7, 14, 28, 35)]],
    "đặt bàn": ["res_air", "res_hpg", "res_total", "res_cnt", "res_recent", "res_lead", "res_dup", "has_res"],
    "pickup": ["pickup_ratio", "pickup_est", "res_vs_usual"],
    "thời tiết": [] if weather is None else [f"wx_{c}" for c in weather.columns[2:]],
    "không gian": ["n_neighbors", "neighbor_mean7", "genre_mean7", "cluster"],
}
GROUPS["hpg lân cận"] = ["hpg_knn_demand_idx"]
ALL_FEATURES = CAT + [f for g in GROUPS.values() for f in g]


def reservation_features(res, h):
    r = res[res.air_store_id.isin(STORES)]
    r = r[r.reserve_datetime <= r.visit_date - h * DAY + pd.Timedelta(hours=CFG.cutoff_hour)]
    r = r.assign(air_g=r.reserve_visitors.where(r.source == "air", 0),
                 hpg_g=r.reserve_visitors.where(r.source == "hpg", 0),
                 recent=r.reserve_visitors.where(r.lead_days <= h + 6, 0))
    out = r.groupby(["air_store_id", "visit_date"]).agg(
        res_air=("air_g", "sum"), res_hpg=("hpg_g", "sum"), res_total=("reserve_visitors", "sum"),
        res_cnt=("reserve_visitors", "size"), res_recent=("recent", "sum"), res_lead=("lead_days", "mean"),
        res_dup=("dup_flag", "sum"))
    return out.reset_index().rename(columns={"visit_date": "date"})


def make_features(h, base=panel, res=reservations):
    df = base.merge(reservation_features(res, h), on=["air_store_id", "date"], how="left")
    df = df.sort_values(["air_store_id", "date"]).reset_index(drop=True)
    zero = ["res_air", "res_hpg", "res_total", "res_cnt", "res_recent", "res_dup"]
    df[zero] = df[zero].fillna(0)
    df["has_res"] = (df.res_total > 0).astype(int)
    df = df.merge(knn_demand(h), on=["air_store_id", "date"], how="left")
    df["hpg_knn_demand_idx"] = df.hpg_knn_demand_idx.fillna(0)

    store = df.air_store_id
    by_store = df.groupby("air_store_id").visitors

    def per_store(series, fn):                     # không bao giờ chạy xuyên qua ranh giới quán
        return series.groupby(store).transform(fn)

    known = by_store.shift(h)
    df["last_1"], df["last_2"] = known, by_store.shift(h + 1)
    first_week = int(np.ceil(h / 7)) * 7
    same = pd.concat([by_store.shift(first_week + 7 * i) for i in range(8)], axis=1)
    for i in range(4):
        df[f"dow_{i + 1}"] = same.iloc[:, i]
    df["dow_mean4"], df["dow_mean8"] = same.iloc[:, :4].mean(axis=1), same.mean(axis=1)
    for span in (7, 28):
        df[f"ewm_{span}"] = per_store(known, lambda s: s.ewm(span=span, min_periods=3).mean())
    for w in (7, 14, 28, 35):
        for stat in ("mean", "median", "std"):
            df[f"{stat}_{w}"] = per_store(known, lambda s: getattr(s.rolling(w, min_periods=3), stat)())
        df[f"open_{w}"] = per_store(known.notna().astype(float), lambda s: s.rolling(w, min_periods=1).sum())

    # pickup: tỷ lệ khách thực / khách đã đặt, học từ các tuần cùng thứ đã qua
    weeks = int(np.ceil(h / 7))
    by_sd = [df.air_store_id, df.dow]

    def past_weeks(series, window, stat):
        return series.groupby(by_sd).transform(
            lambda s: getattr(s.shift(weeks).rolling(window, min_periods=3), stat)())

    ratio = df.visitors / df.res_total.where(df.res_total > 0)
    df["pickup_ratio"] = past_weeks(ratio, 12, "median").clip(0.5, 30)
    df["pickup_est"] = df.res_total * df.pickup_ratio
    df["res_vs_usual"] = df.res_total / (past_weeks(df.res_total, 8, "mean") + 1)

    if weather is not None:
        for c in weather.columns[2:]:
            df[f"wx_{c}"] = df.groupby("air_store_id")[c].shift(h)       # thời tiết đã quan sát

    wide = df.pivot(index="date", columns="air_store_id", values="mean_7").reindex(columns=STORES)
    total = wide.fillna(0).to_numpy() @ NEIGHBOR
    count = wide.notna().astype(float).to_numpy() @ NEIGHBOR
    near = pd.DataFrame(np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0),
                        index=wide.index, columns=wide.columns).stack().rename("neighbor_mean7")
    df = df.join(near, on=["date", "air_store_id"])
    df["n_neighbors"] = df.air_store_id.map(dict(zip(STORES, NEIGHBOR.sum(axis=1))))
    df["genre_mean7"] = df.groupby(["air_genre_name", "date"]).mean_7.transform("mean")
    df["cluster"] = df.air_store_id.map(clusters)

    # Hampel nhân quả theo quán x thứ: CHỈ để làm nhãn train, không bao giờ là feature
    g = df.groupby(["air_store_id", "dow"]).visitors
    med = g.transform(lambda s: s.shift(1).rolling(8, min_periods=4).median())
    mad = g.transform(lambda s: s.shift(1).rolling(8, min_periods=4).apply(
        lambda a: np.median(np.abs(a - np.median(a))), raw=True))
    limit = 3.5 * 1.4826 * mad.clip(lower=1)
    df["y_fit"] = df.visitors.clip(med - limit, med + limit).fillna(df.visitors)
    df["clipped"] = (df.visitors.notna() & (df.y_fit != df.visitors)).astype(int)
    return df


F = make_features(1)
for c in CAT:
    F[c] = F[c].astype("category")
print(F.shape, "| feature:", len(ALL_FEATURES), "| nhãn bị chặn:", int(F.clipped.sum()))

# %% cell 7de044ea
def leakage_test(h, T=CALIB_START):
    fake = panel.copy()
    later = (fake.date > T) & fake.visitors.notna()
    fake.loc[later, "visitors"] = np.random.default_rng(1).integers(1, 500, later.sum())
    res2 = reservations[reservations.reserve_datetime <= T + pd.Timedelta(hours=CFG.cutoff_hour)]
    a, b = make_features(h), make_features(h, fake, res2)
    keep = a.date <= T + h * DAY
    cols = [f for g in GROUPS.values() for f in g]
    bad = [c for c in cols if not np.allclose(a.loc[keep, c].astype(float), b.loc[keep, c].astype(float),
                                              equal_nan=True)]
    assert not bad, f"RÒ RỈ ở h={h}: {bad}"
    print(f"h={h}: {len(cols)} feature đều đạt")


for h in (1, 7, 14):
    leakage_test(h)

# %% cell 80596f35
def rows(frame, start, end):
    return frame[frame.visitors.notna() & (frame.date >= start) & (frame.date <= end)]


def history(frame, start, months=None):
    out = frame[frame.visitors.notna() & (frame.date < start)]
    if months:
        out = out[out.date >= start - pd.DateOffset(months=months)]
    return out


def decay(frame, start):
    return 0.5 ** ((start - frame.date).dt.days.to_numpy() / CFG.half_life)


LGB_PARAMS = dict(n_estimators=120 if FAST else 900, learning_rate=0.02, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
                  random_state=CFG.seed, verbose=-1)


def fit_lgb(tr, te, features, target="y_fit", weights=None, **extra):
    model = lgb.LGBMRegressor(**{**LGB_PARAMS, **extra})
    model.fit(tr[features], np.log1p(tr[target]), sample_weight=weights)
    return model.predict(te[features])


def evaluate_setup(features, target="y_fit", months=None, use_decay=False, frame=F):
    out = {}
    for name in [f"fold{i + 1}" for i in range(CFG.n_folds)]:
        start, end = WINDOWS[name]
        tr, te = history(frame, start, months), rows(frame, start, end)
        p = fit_lgb(tr, te, features, target, decay(tr, start) if use_decay else None)
        out[name] = rmsle(te.visitors, to_guests(p))
    out["trung bình"] = np.mean(list(out.values()))
    return out


ablation, feats = {}, list(CAT)
for group, cols in GROUPS.items():
    if cols:
        feats = feats + cols
        ablation[f"+ {group}"] = evaluate_setup(feats)
ablation["không lọc Hampel"] = evaluate_setup(ALL_FEATURES, target="visitors")
ablation["cửa sổ trượt 6 tháng"] = evaluate_setup(ALL_FEATURES, months=6)
ablation["cửa sổ trượt 9 tháng"] = evaluate_setup(ALL_FEATURES, months=9)
ablation["trọng số giảm theo thời gian"] = evaluate_setup(ALL_FEATURES, use_decay=True)
if weather is not None:      # cận trên: giả sử biết chính xác thời tiết ngày cần dự báo (KHÔNG dùng thật)
    oracle = F.assign(**{f"wx_{c}": F[c] for c in weather.columns[2:]})
    ablation["thời tiết oracle (cận trên)"] = evaluate_setup(ALL_FEATURES, frame=oracle)
ablation = pd.DataFrame(ablation).T
display(ablation.round(4))

USE_DECAY = ablation.loc["trọng số giảm theo thời gian", "trung bình"] < ablation[
    ablation.index.str.startswith("+")].iloc[-1]["trung bình"]
print("Dùng trọng số thời gian:", USE_DECAY)

# %% cell 12fa1bca
steps_ab = ablation[ablation.index.str.startswith("+")]["trung bình"]
gain = -steps_ab.diff().dropna()
y_chinh = ", ".join(f"{k[2:]} ({v:+.4f})" for k, v in gain.sort_values(ascending=False).items())
nhan_xet(f"chỉ với biến lịch, RMSLE = {steps_ab.iloc[0]:.4f}; đủ các nhóm là {steps_ab.iloc[-1]:.4f}. Mức giảm sai số khi thêm lần lượt: {y_chinh} (số dương là tốt hơn).",
         "giữ đủ các nhóm; nhóm có mức giảm gần 0 hoặc âm được xem là đóng góp không rõ. Kết quả phụ thuộc thứ tự thêm.",
         f"nhóm giúp nhiều nhất là {gain.idxmax()[2:]}, nên ưu tiên thu thập đúng và đủ dữ liệu này.")

# %% cell 31b0abf2
numeric = [f for g in GROUPS.values() for f in g]
hist = history(F, TEST_START)
Z = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()).fit_transform(
    hist[numeric])
corr = np.nan_to_num(np.corrcoef(Z, rowvar=False))
vif = pd.Series(np.diag(np.linalg.pinv(corr)), index=numeric).sort_values(ascending=False)
display(vif.head(15).rename("VIF").round(1).to_frame())
lasso_diag = Lasso(alpha=0.01, max_iter=5000).fit(Z, np.log1p(hist.visitors))
print(f"Lasso giữ {np.sum(lasso_diag.coef_ != 0)}/{len(numeric)} biến")


def adversarial_auc(old, new):
    cols = [f for f in numeric if f not in GROUPS["lịch"]]      # lịch luôn khác giữa hai giai đoạn
    both = pd.concat([old, new])
    label = np.r_[np.zeros(len(old)), np.ones(len(new))]
    clf = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.05, verbose=-1, random_state=CFG.seed)
    cv = StratifiedKFold(5, shuffle=True, random_state=CFG.seed)
    p = cross_val_predict(clf, both[cols], label, cv=cv, method="predict_proba")[:, 1]
    clf.fit(both[cols], label)
    top = pd.Series(clf.booster_.feature_importance("gain"), index=cols).nlargest(6)
    return roc_auc_score(label, p), top


adv_auc, adv_top = adversarial_auc(history(F, CALIB_START), rows(F, *WINDOWS["calib"]))
print(f"Adversarial AUC = {adv_auc:.3f} (gần 0.5: ổn định; cao: dữ liệu mới khác dữ liệu cũ)")
display(adv_top.round(0).to_frame("gain"))

# %% cell 953a3cf0
linear_prep = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)], sparse_threshold=0)


def linear_model(estimator):
    def run(tr, te, start):
        pipe = make_pipeline(linear_prep, estimator)
        pipe.fit(tr[ALL_FEATURES], np.log1p(tr.y_fit))
        return pipe.predict(te[ALL_FEATURES])
    return run


def weights_for(tr, start):
    return decay(tr, start) if USE_DECAY else None


def m_naive(tr, te, start):
    return np.log1p(te.dow_mean4.fillna(te.mean_35).fillna(tr.visitors.median()).to_numpy())


def m_lgb(tr, te, start):
    return fit_lgb(tr, te, ALL_FEATURES, weights=weights_for(tr, start))


def m_xgb(tr, te, start):
    model = xgb.XGBRegressor(n_estimators=120 if FAST else 900, learning_rate=0.02, max_depth=5,
                             min_child_weight=10, subsample=0.8, colsample_bytree=0.8, reg_lambda=2,
                             enable_categorical=True, tree_method="hist", random_state=CFG.seed)
    model.fit(tr[ALL_FEATURES], np.log1p(tr.y_fit), sample_weight=weights_for(tr, start))
    return model.predict(te[ALL_FEATURES])


def m_cat(tr, te, start):
    as_text = lambda d: d[ALL_FEATURES].astype({c: str for c in CAT})
    model = CatBoostRegressor(iterations=150 if FAST else 1500, learning_rate=0.02, depth=6, l2_leaf_reg=5,
                              random_seed=CFG.seed, verbose=0, allow_writing_files=False)
    model.fit(as_text(tr), np.log1p(tr.y_fit), cat_features=CAT, sample_weight=weights_for(tr, start))
    return model.predict(as_text(te))


# ---------- Mô hình thống kê theo từng quán ----------
def filled_series(store):
    """Chuỗi ngày liên tục; ngày không ghi nhận lấy giá trị cùng thứ tuần trước (chỉ nhìn quá khứ)."""
    s = panel[panel.air_store_id == store].set_index("date").visitors
    s = s.loc[s.first_valid_index():].copy()
    for lag in range(1, 9):
        s = s.fillna(s.shift(7 * lag))
    return np.log1p(s.ffill()).asfreq("D")


def per_store_model(one_step):
    def run(tr, te, start):
        out = pd.Series(np.nan, index=te.index)
        end = te.date.max()
        for store, part in te.groupby("air_store_id", observed=True):
            s = filled_series(store).loc[:end]
            try:
                pred = one_step(s[s.index < start], s)
                out.loc[part.index] = pred.reindex(part.date).to_numpy()
            except Exception as error:
                print("  lỗi ở", store, error)
        return out.fillna(pd.Series(m_naive(tr, te, start), index=te.index)).to_numpy()
    return run


def holt_winters(train, full):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    p = ExponentialSmoothing(train, seasonal="add", seasonal_periods=7,
                             initialization_method="estimated").fit().params
    model = ExponentialSmoothing(full, seasonal="add", seasonal_periods=7, initialization_method="known",
                                 initial_level=p["initial_level"], initial_seasonal=p["initial_seasons"])
    return model.fit(smoothing_level=p["smoothing_level"], smoothing_seasonal=p["smoothing_seasonal"],
                     optimized=False).fittedvalues


def sarimax(train, full):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    holiday = cal.set_index("date").holiday_flg
    fitted = SARIMAX(train, exog=holiday.reindex(train.index), order=(1, 0, 1),
                     seasonal_order=(0, 1, 1, 7)).fit(disp=False, maxiter=60)
    return fitted.apply(full, exog=holiday.reindex(full.index)).fittedvalues


# ---------- Deep learning ----------
class TabularNet(nn.Module):
    """MLP với entity embedding cho quán, thể loại, tỉnh."""

    def __init__(self, n_num, cards, hidden=96):
        super().__init__()
        self.emb = nn.ModuleList([nn.Embedding(c, min(12, c // 2 + 1)) for c in cards])
        dim = n_num + sum(e.embedding_dim for e in self.emb)
        self.body = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.2),
                                  nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))

    def forward(self, num, cat, window):
        x = torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
        return self.body(x).squeeze(-1)


class NHiTSLite(nn.Module):
    """N-HiTS thu gọn cho tầm 1 ngày: mỗi khối nhìn chuỗi 56 ngày ở một độ phân giải (max-pool),
    trả về phần giải thích được (backcast, nội suy lại) và phần dự báo; khối sau học phần còn lại."""

    def __init__(self, n_num, cards, lookback=56, pools=(8, 4, 1), hidden=64):
        super().__init__()
        self.pools, self.lookback = pools, lookback
        self.emb = nn.ModuleList([nn.Embedding(c, min(12, c // 2 + 1)) for c in cards])
        extra = n_num + sum(e.embedding_dim for e in self.emb)
        self.blocks = nn.ModuleList([nn.Sequential(
            nn.Linear(lookback // k + extra, hidden), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Linear(hidden, lookback // k + 1)) for k in pools])

    def forward(self, num, cat, window):
        extra = torch.cat([num] + [e(cat[:, i]) for i, e in enumerate(self.emb)], dim=1)
        level = window.mean(dim=1, keepdim=True)
        residual, forecast = window - level, level.squeeze(-1)
        for k, block in zip(self.pools, self.blocks):
            pooled = nn.functional.max_pool1d(residual.unsqueeze(1), k).squeeze(1)
            out = block(torch.cat([pooled, extra], dim=1))
            back = nn.functional.interpolate(out[:, :-1].unsqueeze(1), size=self.lookback,
                                             mode="linear", align_corners=False).squeeze(1)
            residual, forecast = residual - back, forecast + out[:, -1]
        return forecast


series_cache = {s: filled_series(s) for s in STORES}


def windows_of(frame, lookback=56):
    out = np.zeros((len(frame), lookback), dtype="float32")
    for i, (store, date) in enumerate(zip(frame.air_store_id, frame.date)):
        past = series_cache[store].loc[:date - DAY].to_numpy()[-lookback:]
        if len(past):
            out[i] = np.pad(past, (lookback - len(past), 0), mode="edge")
    return torch.tensor(out)


def neural(net_class, seeds=1 if FAST else 3):
    def run(tr, te, start):
        cut = start - 28 * DAY                       # early stopping bằng 28 ngày cuối của train
        fit, es = tr[tr.date < cut], tr[tr.date >= cut]
        prep = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler())
        prep.fit(fit[numeric])

        def tensors(d):
            num = torch.tensor(prep.transform(d[numeric]), dtype=torch.float32)
            cat = torch.tensor(np.stack([d[c].cat.codes.to_numpy() for c in CAT], axis=1).astype("int64"))
            return num, cat, windows_of(d)

        a, b, t = tensors(fit), tensors(es), tensors(te)
        y = torch.tensor(np.log1p(fit.y_fit.to_numpy()), dtype=torch.float32)
        y_es = torch.tensor(np.log1p(es.visitors.to_numpy()), dtype=torch.float32)
        center = y.mean() if net_class is TabularNet else 0.0
        preds = []
        for seed in range(seeds):
            set_seed(CFG.seed + seed)
            net = net_class(len(numeric), [len(F[c].cat.categories) for c in CAT])
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-2)
            best, state, wait = np.inf, None, 0
            for epoch in range(5 if FAST else 80):
                net.train()
                for batch in torch.randperm(len(y)).split(256):
                    opt.zero_grad()
                    out = net(*(x[batch] for x in a)) + center
                    nn.functional.huber_loss(out, y[batch]).backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    loss = nn.functional.mse_loss(net(*b) + center, y_es).item()
                if loss < best:
                    best, wait = loss, 0
                    state = {k: v.clone() for k, v in net.state_dict().items()}
                else:
                    wait += 1
                if wait >= 10:
                    break
            net.load_state_dict(state)
            net.eval()
            with torch.no_grad():
                preds.append((net(*t) + center).numpy())
        return np.mean(preds, axis=0)
    return run


# ---------- Foundation model (tùy chọn) ----------
def m_chronos(tr, te, start):
    from chronos import BaseChronosPipeline
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    context = [torch.tensor(series_cache[s].loc[:d - DAY].to_numpy()[-365:], dtype=torch.float32)
               for s, d in zip(te.air_store_id, te.date)]
    out = []
    for i in range(0, len(context), 64):
        quantiles, _ = pipe.predict_quantiles(context[i:i + 64], prediction_length=1, quantile_levels=[0.5])
        out += [float(np.asarray(q).reshape(-1)[0]) for q in quantiles]
    return np.array(out)


def m_tabpfn(tr, te, start):
    from tabpfn import TabPFNRegressor
    codes = lambda d: d[ALL_FEATURES].assign(**{c: d[c].cat.codes for c in CAT})
    sample = tr.sample(min(len(tr), 10_000), random_state=CFG.seed)
    model = TabPFNRegressor(random_state=CFG.seed)
    model.fit(codes(sample), np.log1p(sample.y_fit))
    return model.predict(codes(te))


MODELS = {
    "Trung bình cùng thứ": m_naive,
    "LP hồi quy trung vị (benchmark)": linear_model(QuantileRegressor(quantile=0.5, alpha=1e-4, solver="highs")),
    "Ridge": linear_model(Ridge(alpha=20)),
    "Lasso": linear_model(Lasso(alpha=0.001, max_iter=5000)),
    "Holt-Winters": per_store_model(holt_winters),
    "SARIMAX": per_store_model(sarimax),
    "LightGBM": m_lgb, "XGBoost": m_xgb, "CatBoost": m_cat,
    "MLP embedding": neural(TabularNet),
    "N-HiTS thu gọn": neural(NHiTSLite),
    "Chronos-2": m_chronos,
    "TabPFN": m_tabpfn,
}
import importlib.util

for name, module in [("Holt-Winters", "statsmodels"), ("SARIMAX", "statsmodels"),
                     ("Chronos-2", "chronos"), ("TabPFN", "tabpfn")]:
    if importlib.util.find_spec(module) is None:
        MODELS.pop(name, None)
        print(f"Bỏ qua {name}: chưa cài {module}")

# %% cell a35ac8cc
P = F[F.visitors.notna() & (F.date >= FOLD_STARTS[0])][["air_store_id", "date", "visitors"]].copy()
P["window"] = ""
for name, (start, end) in WINDOWS.items():
    P.loc[P.date.between(start, end), "window"] = name

runtime = {}
for model_name, run in list(MODELS.items()):
    began = time.time()
    try:
        for name, (start, end) in WINDOWS.items():
            te = rows(F, start, end)
            set_seed()
            P.loc[te.index, model_name] = np.asarray(run(history(F, start), te, start), dtype=float)
    except Exception as error:
        print(f"Bỏ qua {model_name}: {type(error).__name__}: {error}")
        P = P.drop(columns=model_name, errors="ignore")
        MODELS.pop(model_name)
        continue
    runtime[model_name] = time.time() - began
    print(f"{model_name:<34s} {runtime[model_name]:7.1f} s")

# %% cell e49bb392
BASE = [m for m in MODELS if m not in ("Trung bình cùng thứ", "LP hồi quy trung vị (benchmark)")]
ORDER = list(WINDOWS)
P["y_log"] = np.log1p(P.visitors)
context = F.loc[P.index]
segment = np.where((context.weekend == 1) | (context.holiday_flg == 1) | (context.pre_off == 1), "nghỉ", "thường")
ctx = pd.get_dummies(context[["dow", "air_genre_name"]].astype(str)).astype(float)
ctx[["holiday", "pre_off", "has_res", "res_level"]] = np.c_[
    context.holiday_flg, context.pre_off, context.has_res, np.log1p(context.res_total)]
ctx = torch.tensor(ctx.to_numpy(), dtype=torch.float32)


def nnls_weights(mask):
    w, _ = nnls(P.loc[mask, BASE].to_numpy(), P.loc[mask, "y_log"].to_numpy())
    return w


def gating(train_mask, test_mask):
    set_seed()
    net = nn.Sequential(nn.Linear(ctx.shape[1], 16), nn.Tanh(), nn.Linear(16, len(BASE)))
    nn.init.zeros_(net[-1].weight)
    nn.init.zeros_(net[-1].bias)
    preds = torch.tensor(P[BASE].to_numpy(), dtype=torch.float32)
    target = torch.tensor(P.y_log.to_numpy(), dtype=torch.float32)
    tr, te = torch.tensor(train_mask), torch.tensor(test_mask)
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.05)
    for _ in range(60 if FAST else 300):
        opt.zero_grad()
        mix = (preds[tr] * net(ctx[tr]).softmax(dim=1)).sum(dim=1)
        nn.functional.mse_loss(mix, target[tr]).backward()
        opt.step()
    with torch.no_grad():
        return (preds[te] * net(ctx[te]).softmax(dim=1)).sum(dim=1).numpy()


ENSEMBLES = ["Stacking NNLS", "Stacking theo loại ngày", "Gating (MoE)"]
P[ENSEMBLES] = np.nan
stack_weights = {}
for i, name in enumerate(ORDER[1:], start=1):
    past = P.window.isin(ORDER[:i]).to_numpy()
    now = (P.window == name).to_numpy()
    w = nnls_weights(past)
    stack_weights[name] = dict(zip(BASE, w.round(3)))
    P.loc[now, "Stacking NNLS"] = P.loc[now, BASE].to_numpy() @ w
    for seg in np.unique(segment):
        w_seg = nnls_weights(past & (segment == seg))
        target = now & (segment == seg)
        P.loc[target, "Stacking theo loại ngày"] = P.loc[target, BASE].to_numpy() @ w_seg
    P.loc[now, "Gating (MoE)"] = gating(past, now)
display(pd.DataFrame(stack_weights).T)

# %% cell v7-4
from scipy.optimize import minimize

P["LightGBM L1"] = np.nan
for name, (start, end) in WINDOWS.items():
    te = rows(F, start, end)
    P.loc[te.index, "LightGBM L1"] = fit_lgb(history(F, start), te, ALL_FEATURES, objective="mae")

is_holiday = F.drop_duplicates("date").set_index("date").holiday_flg
gctx = F.loc[P.index]
high_res = (gctx.res_total / gctx.dow_mean4.clip(lower=1) > 0.5).astype(float)
hol = ((gctx.holiday_flg == 1) | (gctx.date + DAY).map(is_holiday).fillna(0).eq(1)).astype(float)
GX = np.c_[np.ones(len(P)), gctx.weekend.astype(float), hol, high_res]
GBASE = ["LightGBM", "LightGBM L1", "Ridge", "Trung bình cùng thứ"]


def softmax_rows(a):
    a = a - a.max(axis=1, keepdims=True)
    return np.exp(a) / np.exp(a).sum(axis=1, keepdims=True)


def fit_gate(X, B, y):
    def loss(w):
        W = w.reshape(X.shape[1], B.shape[1])
        p = softmax_rows(X @ W)
        mix = (p * B).sum(axis=1)
        grad_logit = (2 * (mix - y) / len(y))[:, None] * p * (B - mix[:, None])
        return np.mean((mix - y) ** 2) + 1e-3 * np.sum(W ** 2), (X.T @ grad_logit + 2e-3 * W).ravel()
    res = minimize(loss, np.zeros(X.shape[1] * B.shape[1]), jac=True, method="BFGS")
    return res.x.reshape(X.shape[1], B.shape[1])


P["Gating v7"] = np.nan
B = P[GBASE].to_numpy(dtype=float)
for i, name in enumerate(ORDER[1:], start=1):
    past, now = P.window.isin(ORDER[:i]).to_numpy(), (P.window == name).to_numpy()
    W = fit_gate(GX[past], B[past], P.y_log.to_numpy()[past])
    P.loc[now, "Gating v7"] = (softmax_rows(GX[now] @ W) * B[now]).sum(axis=1)
ENSEMBLES = ENSEMBLES + ["Gating v7"]
display(pd.DataFrame(W, index=["hằng số", "cuối tuần", "lễ / đêm trước lễ", "đặt bàn cao"], columns=GBASE).round(3))

# %% cell 5ba06d82
ALL_MODELS = list(MODELS) + ENSEMBLES


def table_for(windows):
    part = P[P.window.isin(windows)]
    return pd.DataFrame({m: score(part.visitors, to_guests(part[m])) for m in ALL_MODELS}).T


val_table = table_for(ORDER[1:CFG.n_folds])
test_table = table_for(["test"])
val_table["cải thiện so với LP"] = 1 - val_table.RMSLE / val_table.loc["LP hồi quy trung vị (benchmark)", "RMSLE"]
val_table["thời gian (s)"] = pd.Series(runtime)
CHOSEN = val_table.RMSLE.idxmin()
print("VALIDATION")
display(val_table.sort_values("RMSLE").round(4))
print("TEST (chỉ báo cáo)")
display(test_table.loc[val_table.sort_values("RMSLE").index].round(4))
print("Mô hình được chọn:", CHOSEN)


def day_bootstrap(a, b, n=200 if FAST else 2000):
    """Khoảng tin cậy 95% của RMSLE(a) - RMSLE(b) trên test, bốc lại theo ngày."""
    part = P[P.window == "test"]
    se = pd.DataFrame({"date": part.date, "a": (part[a] - part.y_log) ** 2, "b": (part[b] - part.y_log) ** 2})
    daily = se.groupby("date")[["a", "b"]].agg(["sum", "count"]).to_numpy()
    idx = np.random.default_rng(CFG.seed).integers(0, len(daily), (n, len(daily)))
    s = daily[idx].sum(axis=1)
    diff = np.sqrt(s[:, 0] / s[:, 1]) - np.sqrt(s[:, 2] / s[:, 3])
    return np.percentile(diff, [2.5, 50, 97.5]).round(4)


comparisons = pd.DataFrame(
    {f"{CHOSEN} trừ {other}": day_bootstrap(CHOSEN, other)
     for other in ["Trung bình cùng thứ", "LP hồi quy trung vị (benchmark)", "LightGBM"] if other != CHOSEN},
    index=["2.5%", "trung vị", "97.5%"]).T
display(comparisons)

part = P[P.window == "test"].join(F[["air_genre_name", "holiday_flg", "weekend", "has_res"]])
for by in ["air_genre_name", "weekend", "has_res"]:
    display(part.groupby(by, observed=True).apply(lambda g: pd.Series({
        "số dòng": len(g), "RMSLE chọn": rmsle(g.visitors, to_guests(g[CHOSEN])),
        "RMSLE cùng thứ": rmsle(g.visitors, to_guests(g["Trung bình cùng thứ"]))})).round(3))

# %% cell 0688c335
best = val_table.loc[CHOSEN]
naive_t, best_t = test_table.loc["Trung bình cùng thứ"], test_table.loc[CHOSEN]
change = 1 - best_t.RMSLE / naive_t.RMSLE
nhan_xet(f"{CHOSEN} có RMSLE validation thấp nhất ({best.RMSLE:.4f}). Trên test: RMSLE {best_t.RMSLE:.4f}, "
         f"MAE {best_t.MAE:.1f} khách, {'tốt' if change > 0 else 'kém'} hơn trung bình cùng thứ {abs(change):.1%}.",
         "chọn mô hình theo validation, test chỉ dùng để báo cáo.",
         f"trung bình mỗi quán mỗi ngày dự báo lệch khoảng {best_t.MAE:.0f} khách (cách đơn giản lệch {naive_t.MAE:.0f} khách).")

# %% cell v7-6
seg = P[P.window.isin(ORDER[1:])].join(F[["holiday_flg", "weekend", "res_total"]])
seg["ngày"] = np.where(seg.holiday_flg == 1, "lễ", np.where(seg.weekend == 1, "cuối tuần", "thường"))
seg["đặt bàn"] = np.where(seg.res_total > seg.res_total.median(), "nhiều", "ít")
seg["tập"] = np.where(seg.window == "test", "test", "validation + calib")
for by in ["ngày", "đặt bàn"]:
    display(seg.groupby(["tập", by]).apply(lambda g: pd.Series({
        "số dòng": len(g), "RMSLE": rmsle(g.visitors, to_guests(g[CHOSEN].astype(float))),
        "pinball P50": pinball(g.visitors, to_guests(g[CHOSEN].astype(float)), 0.5)})).round(3))

# %% cell v7-7
# SHAP của mô hình LightGBM (LightGBM tự tính được bằng pred_contrib)
tr, te = history(F, TEST_START), rows(F, TEST_START, LAST_DATE)
shap_model = lgb.LGBMRegressor(**LGB_PARAMS).fit(tr[ALL_FEATURES], np.log1p(tr.y_fit))
try:
    contrib = shap_model.predict(te[ALL_FEATURES], pred_contrib=True)[:, :-1]
    importance = pd.Series(np.abs(contrib).mean(axis=0), index=ALL_FEATURES).sort_values()
    try:
        import shap
        shap.summary_plot(contrib, te[ALL_FEATURES], max_display=20, show=False)
    except ImportError:
        importance.tail(20).plot.barh(figsize=(8, 6), title="Top 20 feature theo |SHAP| trung bình")
    plt.tight_layout(); plt.savefig(CFG.out_dir / "shap_top20.png", dpi=130); plt.show()
except (TypeError, ValueError) as error:
    print("Bỏ qua SHAP:", error)

# %% cell 4cfca114
HORIZONS = [1, 3, 7, 8, 11, 14] if FAST else list(range(1, 15))
long = pd.concat([make_features(h).assign(horizon=h) for h in HORIZONS], ignore_index=True)
for c in CAT:
    long[c] = pd.Categorical(long[c], categories=F[c].cat.categories)

multi = []
for name in ["calib", "test"]:
    start, end = WINDOWS[name]
    for week, group in [(1, [h for h in HORIZONS if h <= 7]), (2, [h for h in HORIZONS if h > 7])]:
        sub = long[long.horizon.isin(group)]
        # v7: train phải dừng trước ngày ra quyết định sớm nhất của nhóm tầm này
        tr, te = history(sub, start - (max(group) - 1) * DAY), rows(sub, start, end)
        if len(tr) > 150_000:
            tr = tr.sample(150_000, random_state=CFG.seed)
        pred = fit_lgb(tr, te, ALL_FEATURES + ["horizon"])
        multi.append(te[["air_store_id", "date", "visitors", "horizon", "dow_mean4"]].assign(
            window=name, week=week, pred=to_guests(pred)))
multi = pd.concat(multi)
horizon_table = multi[multi.window == "test"].groupby("horizon").apply(lambda g: pd.Series({
    "RMSLE mô hình": rmsle(g.visitors, g.pred),
    "RMSLE cùng thứ": rmsle(g.visitors, g.dow_mean4.fillna(g.visitors.median()))}))
display(horizon_table.round(4))
horizon_table.plot(marker="o", figsize=(10, 4), title="Sai số theo tầm dự báo (test)")
plt.savefig(CFG.out_dir / "error_by_horizon.png", dpi=130)
plt.show()

# %% cell 0e0a4b89
first, last = horizon_table.iloc[0], horizon_table.iloc[-1]
nhan_xet(f"RMSLE ở tầm {horizon_table.index[0]} ngày là {first['RMSLE mô hình']:.4f}, ở tầm {horizon_table.index[-1]} ngày là {last['RMSLE mô hình']:.4f}.",
         "dùng mô hình riêng cho tuần 1 và tuần 2.",
         "có thể lên kế hoạch sơ bộ từ sớm, rồi chốt lượng nhập bằng dự báo gần ngày nhất.")

# %% cell 302ccd7b
quantiles = {}
for name in ["calib", "test"]:
    start, end = WINDOWS[name]
    tr, te = history(F, start), rows(F, start, end)
    q = np.column_stack([fit_lgb(tr, te, ALL_FEATURES, objective="quantile", alpha=a) for a in (0.1, 0.5, 0.9)])
    q = np.sort(q, axis=1)
    quantiles[name] = te[["air_store_id", "date", "visitors"]].assign(lo=q[:, 0], mid=q[:, 1], hi=q[:, 2])

cal_q, test_q = quantiles["calib"], quantiles["test"].copy()


def conformity(d):
    y = np.log1p(d.visitors)
    return np.maximum(d.lo - y, y - d.hi).to_numpy()


def finite_quantile(values, level):
    n = len(values)
    return np.quantile(values, min(1.0, np.ceil((n + 1) * level) / n), method="higher")


q_static = finite_quantile(conformity(cal_q), CFG.coverage)
test_q["cqr_lo"] = to_guests(test_q.lo - q_static)
test_q["cqr_hi"] = np.maximum(to_guests(test_q.hi + q_static), test_q.cqr_lo)

pool, alpha, aci_path = list(conformity(cal_q)), 1 - CFG.coverage, []
for date, day in test_q.groupby("date"):
    q_t = finite_quantile(np.array(pool[-2000:]), 1 - alpha)
    lo, hi = to_guests(day.lo - q_t), to_guests(day.hi + q_t)
    test_q.loc[day.index, "aci_lo"], test_q.loc[day.index, "aci_hi"] = lo, np.maximum(hi, lo)
    miss = float(np.mean((day.visitors < lo) | (day.visitors > hi)))
    aci_path.append((date, alpha, 1 - miss))
    alpha = float(np.clip(alpha + CFG.aci_gamma * ((1 - CFG.coverage) - miss), 0.02, 0.6))
    pool += list(conformity(day))

interval_table = pd.DataFrame({
    kind: {"PICP": np.mean((test_q.visitors >= lo) & (test_q.visitors <= hi)),
           "độ rộng trung bình": np.mean(hi - lo),
           "pinball cận dưới": pinball(test_q.visitors, lo, 0.1),
           "pinball cận trên": pinball(test_q.visitors, hi, 0.9)}
    for kind, lo, hi in [("LightGBM thô", to_guests(test_q.lo), to_guests(test_q.hi)),
                         ("CQR", test_q.cqr_lo, test_q.cqr_hi),
                         ("ACI", test_q.aci_lo, test_q.aci_hi)]}).T
display(interval_table.round(3))
print("Mục tiêu PICP:", CFG.coverage)

# %% cell 1a86053c
aci = interval_table.loc["ACI"]
nhan_xet(f"khoảng ACI chứa đúng {aci.PICP:.1%} số ngày (mục tiêu {CFG.coverage:.0%}), rộng trung bình {aci['độ rộng trung bình']:.0f} khách.",
         "dùng khoảng ACI cho ứng dụng và gắn cờ ngày rủi ro cao.",
         "quản lý thấy được ngày nào khó đoán để chuẩn bị phương án dự phòng.")

# %% cell a0f18ca2
def relative_width(d):
    return (to_guests(d.hi + q_static) - to_guests(d.lo - q_static)) / (to_guests(d.mid) + 1)


test_q["high_risk"] = relative_width(test_q) > relative_width(cal_q).quantile(0.8)

# %% cell opt-v6-3
OPT = dict(S=1000, S_lp=200, S_sim=300,
           wage_call=1.3 * CFG.wage_shift,  # GIẢ ĐỊNH: lương một ca gọi thêm
           max_call=2,                      # GIẢ ĐỊNH: số người gọi thêm tối đa mỗi quán-ngày
           lam=0.2, cvar_alpha=0.90)        # trọng số và mức của CVaR
STORE_IDX = {s: i for i, s in enumerate(STORES)}
assert len(ORDER) >= 5, "Cần ít nhất 3 fold để học sigma ngoài mẫu"
display(pd.DataFrame({"giá trị": {**OPT, "giá bán": CFG.price, "giá vốn": CFG.cost, "q*": CFG.q_star,
                                  "lương ca thường": CFG.wage_shift, "phạt thiếu người": CFG.short_staff_cost}}))
print("[✓] Đã nạp cấu hình tối ưu")

# %% cell opt-v6-5
oos = P[P.window.isin(ORDER[1:])].copy()
oos["air_store_id"] = oos.air_store_id.astype(str)
oos["err"] = oos.y_log - oos[CHOSEN]
oos = oos.sort_values(["air_store_id", "date"])
display(oos.groupby("window", sort=False).err.agg(["size", "mean", "std"]).round(3))

# %% cell opt-v6-7
spread = oos.groupby("air_store_id").err.std().sort_values()
ax = spread.plot.bar(figsize=(14, 4), title="Độ lệch chuẩn của sai số theo quán")
ax.axhline(oos.err.std(), color="red", ls="--", label="gộp mọi quán")
ax.set_xticks([])
ax.legend()
plt.show()
nhan_xet(f"độ dao động giữa các quán từ {spread.min():.2f} đến {spread.max():.2f} (gấp {spread.max() / spread.min():.1f} lần).",
         "nếu chênh lệch lớn, mỗi quán-ngày cần một σ riêng.",
         "quán khó đoán cần mức dự phòng khác quán ổn định.")

# %% cell opt-v6-9
past_abs = oos.err.abs().groupby(oos.air_store_id).transform(
    lambda s: s.shift(1).rolling(28, min_periods=5).mean())

ctx_f = F.loc[oos.index]
X_sig = pd.DataFrame({
    "pred": oos[CHOSEN].astype(float), "store_abs": past_abs,
    "dow": ctx_f.dow, "holiday": ctx_f.holiday_flg, "pre_off": ctx_f.pre_off, "has_res": ctx_f.has_res,
    "res": np.log1p(ctx_f.res_total), "std_28": ctx_f.std_28,
    "genre": ctx_f.air_genre_name.astype("category").cat.codes,
    "store": oos.air_store_id.map(STORE_IDX)}, index=oos.index)
display(X_sig.describe().T.round(3))

# %% cell opt-v6-11
oos["sigma"] = np.nan
for k, window in enumerate(ORDER[2:], start=2):
    past, now = oos.window.isin(ORDER[1:k]), oos.window == window
    target = oos.err[past].abs()
    model = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                              reg_lambda=5.0, random_state=CFG.seed, verbose=-1)
    model.fit(X_sig[past], target)
    oos.loc[now, "sigma"] = np.clip(model.predict(X_sig[now]), target.quantile(0.25), target.quantile(0.99))
display(oos.groupby("window", sort=False).sigma.describe().round(3))
if hasattr(model, "feature_importances_"):
    pd.Series(model.feature_importances_, index=X_sig.columns).sort_values().plot.barh(
        title="Feature quan trọng của mô hình σ (cửa sổ cuối)", figsize=(8, 4))
    plt.show()

# %% cell opt-v6-13
valid = oos.dropna(subset=["sigma"])
bins = pd.qcut(valid.sigma.rank(method="first"), 5, labels=["rất thấp", "thấp", "vừa", "cao", "rất cao"])
sigma_check = pd.DataFrame({"σ dự báo TB": valid.sigma.groupby(bins, observed=True).mean(),
                            "|sai số| thật TB": valid.err.abs().groupby(bins, observed=True).mean()})
display(sigma_check.round(3))
sigma_check.plot.bar(figsize=(8, 3), rot=0)
plt.show()

# %% cell opt-v6-15
oos["z"] = oos.err / oos.sigma

zmat = oos.dropna(subset=["z"]).pivot(index="date", columns="air_store_id", values="z").reindex(columns=STORES)
fill_rng = np.random.default_rng(CFG.seed)
for store in STORES:                      # quán nghỉ ngày đó: bốc z khác của chính quán (chỉ từ quá khứ)
    col = zmat[store].to_numpy(copy=True)
    for i in np.flatnonzero(np.isnan(col)):
        seen = col[:i][~np.isnan(col[:i])]
        col[i] = fill_rng.choice(seen) if len(seen) else 0.0
    zmat[store] = col
assert not zmat.isna().any().any()
print(f"[✓] Ma trận z: {zmat.shape[0]} ngày × {zmat.shape[1]} quán")

# %% cell opt-v6-17
def prepare(window):
    """Lấy các dòng của một cửa sổ kèm σ̂."""
    frame = P[P.window == window].copy()
    frame["air_store_id"] = frame.air_store_id.astype(str)
    frame["sigma"] = oos.sigma.reindex(frame.index)
    return frame


def scenarios(frame, S=OPT["S"]):
    """Mảng (số dòng, S) số khách. Mỗi ngày chỉ dùng z của các ngày trước đó."""
    out = np.zeros((len(frame), S))
    store = frame.air_store_id.map(STORE_IDX).to_numpy()
    for date, pos in frame.groupby("date").indices.items():
        pool = zmat[zmat.index < date].to_numpy()
        days = np.random.default_rng([CFG.seed, date.toordinal()]).integers(0, len(pool), S)
        z = pool[days][:, store[pos]].T
        part = frame.iloc[pos]
        out[pos] = to_guests(part[CHOSEN].to_numpy()[:, None] + part.sigma.to_numpy()[:, None] * z)
    return out


def pooled_guests(frame, level, column=CHOSEN):
    """Cách cũ: một phân vị sai số chung cho mọi quán."""
    err = (P.y_log - P[column])[P.window.isin(ORDER[1:])]
    out = pd.Series(0.0, index=frame.index)
    for date, day in frame.groupby("date"):
        past = err[P.loc[err.index, "date"] < date].to_numpy()[-3000:]
        out.loc[day.index] = to_guests(day[column] + np.quantile(past, level))
    return out.to_numpy()
print("[✓] prepare / scenarios / pooled_guests")

# %% cell opt-v6-18
calib_rows, test_rows = prepare("calib"), prepare("test")
G_calib, G_test = scenarios(calib_rows), scenarios(test_rows)
print(f"Kịch bản test: {G_test.shape} | sigma trung vị {test_rows.sigma.median():.3f}")

# %% cell opt-v6-20
demo = int(np.argsort(test_rows.sigma.to_numpy())[len(test_rows) // 2])     # quán-ngày có σ trung vị
row, g = test_rows.iloc[demo], G_test[demo]
plt.figure(figsize=(10, 3))
plt.hist(g, bins=40, color="steelblue")
for value, label, color in [(np.median(g), "P50", "black"), (np.quantile(g, CFG.q_star), "q*", "red"),
                            (row.visitors, "thực tế", "green")]:
    plt.axvline(value, color=color, label=f"{label} = {value:.0f}")
plt.title(f"{row.air_store_id} — {row.date.date()} | σ = {row.sigma:.2f}")
plt.legend()
plt.show()

# %% cell opt-v6-22
y = test_rows.visitors.to_numpy()
table = {}
for name, q in {
    "Gộp mọi quán (cũ)": {a: pooled_guests(test_rows, a) for a in (0.1, CFG.q_star, 0.9)},
    "Heteroscedastic ER-SAA": {a: np.quantile(G_test, a, axis=1) for a in (0.1, CFG.q_star, 0.9)},
}.items():
    inside = pd.Series((y >= q[0.1]) & (y <= q[0.9]), index=test_rows.index)
    by_store = inside.groupby(test_rows.air_store_id).mean()
    table[name] = {"độ phủ P10-P90": inside.mean(), "lệch độ phủ theo quán (MAE so với 0.8)": (by_store - 0.8).abs().mean(),
                   "độ rộng TB": np.mean(q[0.9] - q[0.1]), "pinball q*": pinball(y, q[CFG.q_star], CFG.q_star)}
scenario_table = pd.DataFrame(table).T
display(scenario_table.round(3))
nhan_xet(f"lệch độ phủ theo quán: gộp {scenario_table.iloc[0, 1]:.3f}, ER-SAA {scenario_table.iloc[1, 1]:.3f}; "
         f"pinball q*: {scenario_table.iloc[0, 3]:.3f} và {scenario_table.iloc[1, 3]:.3f}.",
         "đọc cả hai chỉ số vì độ phủ tốt hơn chưa chắc làm quyết định rẻ hơn.",
         "đây là căn cứ để giữ hoặc không giữ σ riêng.")

# %% cell opt-v6-24
portions = G_test[demo] * CFG.attach_rate
orders = np.arange(int(portions.min()), int(np.quantile(portions, 0.99)) + 2)
expected = [money_loss(portions, q).mean() for q in orders]
q_star_order = np.ceil(np.quantile(G_test[demo], CFG.q_star) * CFG.attach_rate)
plt.figure(figsize=(10, 3))
plt.plot(orders, expected)
plt.axvline(q_star_order, color="red", ls="--", label=f"newsvendor = {q_star_order:.0f} suất")
plt.xlabel("số suất nhập"); plt.ylabel("chi phí kỳ vọng (VNĐ)"); plt.legend(); plt.show()

# %% cell opt-v6-26
test_rows["p50_guests"] = to_guests(test_rows[CHOSEN])
test_rows["nv_guests"] = np.quantile(G_test, CFG.q_star, axis=1)
demand = test_rows.visitors * CFG.attach_rate
policies = {
    "Trung bình cùng thứ": to_guests(test_rows["Trung bình cùng thứ"]),
    "Cùng thứ + q*": pooled_guests(test_rows, CFG.q_star, "Trung bình cùng thứ"),
    "Dự báo P50": test_rows.p50_guests,
    "Newsvendor cũ (phân vị gộp)": pooled_guests(test_rows, CFG.q_star),
    "Newsvendor q*": test_rows.nv_guests,          # mới: ER-SAA
    "Biết trước nhu cầu (không đạt được)": test_rows.visitors,
}
print(f"[✓] {len(policies)} chính sách")

# %% cell opt-v6-28
policy_rows, daily_money = {}, {}
for name, guests in policies.items():
    order = np.ceil(np.asarray(guests, float) * CFG.attach_rate)
    loss = money_loss(demand, order)
    daily_money[name] = pd.Series(loss, index=test_rows.index).groupby(test_rows.date).sum()
    policy_rows[name] = {"chi phí thừa + thiếu (VNĐ)": loss.sum(),
                         "suất hủy": np.maximum(order - demand, 0).sum(),
                         "suất thiếu": np.maximum(demand - order, 0).sum(),
                         "% quán-ngày thiếu": 100 * np.mean(order < demand),
                         "lợi nhuận (VNĐ)": (CFG.price * np.minimum(order, demand) - CFG.cost * order).sum()}
policy_table = pd.DataFrame(policy_rows).T
display(policy_table.round(0))

# %% cell opt-v6-30
policy_table["chi phí thừa + thiếu (VNĐ)"].drop("Biết trước nhu cầu (không đạt được)").sort_values().plot.barh(
    figsize=(10, 3), title="Chi phí thừa + thiếu (thấp là tốt)")
plt.tight_layout(); plt.show()

cost_col = "chi phí thừa + thiếu (VNĐ)"
cost_of = policy_table[cost_col]
saving = cost_of["Trung bình cùng thứ"] - cost_of["Newsvendor q*"]
nhan_xet(f"Newsvendor ER-SAA tốn {cost_of['Newsvendor q*']:,.0f} VNĐ. Chênh so với cùng thứ: {saving:+,.0f}; "
         f"so với cùng thứ + q*: {cost_of['Cùng thứ + q*'] - cost_of['Newsvendor q*']:+,.0f}; "
         f"so với phân vị gộp: {cost_of['Newsvendor cũ (phân vị gộp)'] - cost_of['Newsvendor q*']:+,.0f} (số dương là tiết kiệm).",
         "tách phần lợi do dự báo (so với cùng thứ + q*) và phần lợi do kịch bản (so với phân vị gộp).",
         "chỉ kết luận phương pháp mới tốt hơn ở những chênh lệch dương, theo giá giả định.")

# %% cell opt-v6-32
trade = []
for level in np.linspace(0.2, 0.95, 16):
    order = np.ceil(np.quantile(G_test, level, axis=1) * CFG.attach_rate)
    trade.append({"phân vị": level, "suất hủy": np.maximum(order - demand, 0).sum(),
                  "% thiếu": 100 * np.mean(order < demand), "chi phí": money_loss(demand, order).sum()})
trade = pd.DataFrame(trade)
fig, ax = plt.subplots(1, 2, figsize=(14, 4))
ax[0].plot(trade["suất hủy"], trade["% thiếu"], marker="o")
ax[0].set(xlabel="suất hủy", ylabel="% quán-ngày thiếu")
ax[1].plot(trade["phân vị"], trade["chi phí"], marker="o")
ax[1].axvline(CFG.q_star, color="red", ls="--")
ax[1].set(xlabel="phân vị nhập", ylabel="chi phí (VNĐ)")
plt.savefig(CFG.out_dir / "tradeoff.png", dpi=130); plt.show()

# %% cell opt-v6-34
def day_type(frame):
    """"nghỉ" nếu cuối tuần, ngày lễ hoặc trước ngày nghỉ."""
    c = F.loc[frame.index]
    return np.where((c.weekend == 1) | (c.holiday_flg == 1) | (c.pre_off == 1), "nghỉ", "thường")


def group_of(frame):
    return (frame.air_store_id.map(clusters).astype(str) + "|" + day_type(frame)).to_numpy()


def simulate_2day(frame, target_guests):
    """Chạy FIFO theo từng quán; trả về số suất nhập, hủy, thiếu và chi phí."""
    target = np.ceil(np.asarray(target_guests) * CFG.attach_rate * CFG.share_2d)
    need = np.round(frame.visitors.to_numpy() * CFG.attach_rate * CFG.share_2d)
    total = {"nhập": 0.0, "hủy": 0.0, "thiếu": 0.0}
    dates = frame.date.to_numpy()
    for pos in frame.groupby("air_store_id").indices.values():
        old, previous = 0.0, None
        for i in pos[np.argsort(dates[pos])]:
            if previous is not None and dates[i] - previous > np.timedelta64(1, "D"):
                total["hủy"] += old
                old = 0.0
            new = max(0.0, target[i] - old)
            from_old = min(old, need[i])
            from_new = min(new, need[i] - from_old)
            total["nhập"] += new
            total["hủy"] += old - from_old
            total["thiếu"] += need[i] - from_old - from_new
            old, previous = new - from_new, dates[i]
        total["hủy"] += old
    total["chi phí"] = total["hủy"] * CFG.co + total["thiếu"] * CFG.cu
    return total
print("[✓] day_type / group_of / simulate_2day")

# %% cell opt-v6-36
unit = CFG.attach_rate * CFG.share_2d
toy = pd.DataFrame({"air_store_id": "toy", "date": pd.date_range("2017-01-01", periods=2),
                    "visitors": [round(6 / unit), round(12 / unit)]})
result = simulate_2day(toy, np.full(2, 9.5 / unit))
assert (result["nhập"], result["hủy"], result["thiếu"]) == (16, 0, 2), result
print("[✓] FIFO đúng với ví dụ tính tay:", result)

# %% cell opt-v6-38
levels = np.round(np.r_[np.arange(0.30, 0.96, 0.05), 0.97, 0.99], 2)
Q_cal = np.quantile(G_calib, levels, axis=1)
Q_test = np.quantile(G_test, levels, axis=1)
g_cal, g_test = group_of(calib_rows), group_of(test_rows)


def pick(Q, choice, groups):
    idx = np.searchsorted(levels, [choice[g] for g in groups])
    return Q[idx, np.arange(len(groups))]


best_global = min(levels, key=lambda a: simulate_2day(calib_rows, Q_cal[np.searchsorted(levels, a)])["chi phí"])
curve = pd.Series({a: simulate_2day(calib_rows, Q_cal[k])["chi phí"] for k, a in enumerate(levels)})
curve.plot(marker="o", figsize=(9, 3), title=f"Chi phí calib theo α (tốt nhất {best_global})")
plt.show()

# %% cell opt-v6-40
alpha_by_group = {g: best_global for g in np.unique(np.r_[g_cal, g_test])}
best_cost = simulate_2day(calib_rows, pick(Q_cal, alpha_by_group, g_cal))["chi phí"]
for _ in range(2):                                   # tối ưu lần lượt từng nhóm
    for g in np.unique(g_cal):
        for a in levels:
            trial = {**alpha_by_group, g: a}
            cost = simulate_2day(calib_rows, pick(Q_cal, trial, g_cal))["chi phí"]
            if cost < best_cost:
                best_cost, alpha_by_group = cost, trial
alpha_table = pd.Series(alpha_by_group).rename_axis("g").reset_index(name="α")
alpha_table[["nhóm quán", "loại ngày"]] = alpha_table.g.str.split("|", expand=True)
sns.heatmap(alpha_table.pivot(index="nhóm quán", columns="loại ngày", values="α"), annot=True, cmap="Blues")
plt.title("α theo nhóm quán × loại ngày"); plt.show()

# %% cell opt-v6-42
old_level = min(levels, key=lambda a: simulate_2day(calib_rows, pooled_guests(calib_rows, a))["chi phí"])
target_old = pooled_guests(test_rows, old_level)
target_new = pick(Q_test, alpha_by_group, g_test)
two_day_table = pd.DataFrame({
    "Cũ: phân vị gộp": simulate_2day(test_rows, target_old),
    "ER-SAA, một α chung": simulate_2day(test_rows, Q_test[np.searchsorted(levels, best_global)]),
    "ER-SAA + base-stock theo nhóm": simulate_2day(test_rows, target_new)}).T
display(two_day_table.round(0))
extra = two_day_table["chi phí"].iloc[0] - two_day_table["chi phí"].iloc[-1]
nhan_xet(f"base-stock theo nhóm chênh {extra:+,.0f} VNĐ so với phân vị gộp (số dương là tiết kiệm).",
         "nếu âm, α theo nhóm đã quá khớp calib: dùng cấu hình rẻ hơn.",
         "hàng còn dùng được hôm sau được trừ trước khi nhập.")

# %% cell opt-v6-44
from scipy import sparse

ITEMS = pd.DataFrame({"tỷ lệ gọi": [0.55, 0.30], "giá": [140_000, 90_000], "vốn": [50_000, 30_000],
                      "kg/suất": [0.35, 0.30]}, index=["cá ăn sống", "cá để nấu"])
RATE, PRICE, COST, KG = (ITEMS[c].to_numpy() for c in ["tỷ lệ gọi", "giá", "vốn", "kg/suất"])
display(ITEMS)

# %% cell opt-v6-46
def allocate(need, budget=3_500_000, cold_kg=45.0):
    """need: (số kịch bản, số món). max E[giá * min(nhập, nhu cầu)] - vốn * nhập."""
    n, k = need.shape
    c = np.r_[COST, -np.tile(PRICE, n) / n]
    sell = sparse.hstack([-sparse.vstack([sparse.eye(k)] * n), sparse.eye(n * k)])
    limits = sparse.csr_matrix(np.hstack([np.vstack([COST, KG]), np.zeros((2, n * k))]))
    res = linprog(c, A_ub=sparse.vstack([sell, limits]).tocsr(), b_ub=np.r_[np.zeros(n * k), budget, cold_kg],
                  bounds=np.c_[np.zeros(k + n * k), np.r_[np.full(k, np.inf), need.ravel()]], method="highs")
    assert res.success, res.message
    return np.floor(res.x[:k] + 1e-6)
print("[✓] allocate()")

# %% cell opt-v6-48
rng = np.random.default_rng(CFG.seed)
g = G_test[demo, :OPT["S_lp"]]
fixed, random_ = g[:, None] * RATE, rng.binomial(np.rint(g).astype(int)[:, None], RATE).astype(float)
display(pd.DataFrame({"tỷ lệ cố định": allocate(fixed), "tỷ lệ ngẫu nhiên": allocate(random_)}, index=ITEMS.index))
print(f"Tương quan nhu cầu hai món: cố định {np.corrcoef(fixed.T)[0, 1]:.2f} | ngẫu nhiên {np.corrcoef(random_.T)[0, 1]:.2f}")

# %% cell opt-v6-50
rng = np.random.default_rng(CFG.seed)
err_before = (P.y_log - P[CHOSEN])[P.window.isin(ORDER[1:]) & (P.date < TEST_START)].to_numpy()
profit = {"LP cũ (tỷ lệ cố định, phân vị gộp)": [], "Tỷ lệ cố định + ER-SAA": [], "Ngẫu nhiên + ER-SAA": []}
plan = []
for i, (pred, visitors) in enumerate(zip(test_rows[CHOSEN], test_rows.visitors)):
    g_new = G_test[i, :OPT["S_lp"]]
    g_old = to_guests(pred + rng.choice(err_before, OPT["S_lp"]))
    buys = [allocate(g_old[:, None] * RATE), allocate(g_new[:, None] * RATE),
            allocate(rng.binomial(np.rint(g_new).astype(int)[:, None], RATE).astype(float))]
    real = rng.binomial(int(visitors), RATE, size=(500, len(RATE)))     # cùng nhu cầu cho cả ba
    for name, buy in zip(profit, buys):
        profit[name].append((PRICE * np.minimum(buy, real)).mean(axis=0).sum() - COST @ buy)
    plan.append(buys[-1])
lp_table = pd.Series({k: np.sum(v) for k, v in profit.items()}, name="lợi nhuận kỳ vọng trên test (VNĐ)").to_frame()
allocation = pd.DataFrame(plan, columns=ITEMS.index, index=pd.MultiIndex.from_frame(test_rows[["air_store_id", "date"]]))

# %% cell opt-v6-52
display(lp_table.round(0))
display(allocation.head(10))
base_value = lp_table.iloc[0, 0]
nhan_xet("chênh so với LP cũ: " + ", ".join(f"{k} {v - base_value:+,.0f} VNĐ" for k, v in lp_table.iloc[1:, 0].items()) + ".",
         "giữ phương án có lợi nhuận kỳ vọng cao nhất; đây là kết quả trên nhu cầu giả lập.",
         "cần ghi nhận số bán theo món để thay giả định binomial.")

# %% cell opt-v6-54
def required_staff(guests, capacity=CFG.guests_per_staff):
    """Số người cần để phục vụ."""
    return np.ceil(np.asarray(guests) / capacity)


def stage_cost(x, req, max_call, wage_call):
    """Chi phí từng kịch bản khi đã chốt x."""
    call = np.clip(req - x, 0, max_call)
    short = np.maximum(req - x - max_call, 0)
    return CFG.wage_shift * x + wage_call * call + CFG.short_staff_cost * short


def objective(cost, lam):
    """Kỳ vọng + λ·CVaR (trung bình phần đuôi đắt nhất)."""
    tail = max(1, int(np.ceil((1 - OPT["cvar_alpha"]) * len(cost))))
    return cost.mean() + lam * np.sort(cost)[-tail:].mean()
print("[✓] required_staff / stage_cost / objective")

# %% cell opt-v6-56
def two_stage(req, low, high, max_call, wage_call, lam):
    xs = np.arange(low, high + 1)
    return int(xs[np.argmin([objective(stage_cost(x, req, max_call, wage_call), lam) for x in xs])])


def roll_staff(frame, G, max_call=OPT["max_call"], wage_call=OPT["wage_call"], lam=OPT["lam"]):
    plan = np.zeros(len(frame))
    dates = frame.date.to_numpy()
    for pos in frame.groupby("air_store_id").indices.values():
        previous = None
        for i in pos[np.argsort(dates[pos])]:
            req = required_staff(G[i])
            top = max(CFG.min_staff, int(req.max()))
            low, high = CFG.min_staff, top
            if previous is not None:                       # không đổi quá max_staff_change người
                low = max(CFG.min_staff, previous - CFG.max_staff_change)
                high = previous + CFG.max_staff_change
            previous = plan[i] = two_stage(req, low, high, max_call, wage_call, lam)
    return plan
print("[✓] two_stage / roll_staff")

# %% cell opt-v6-58
req = required_staff(G_test[demo])
rows_x = []
for x in range(CFG.min_staff, max(CFG.min_staff, int(req.max())) + 1):
    cost_s = stage_cost(x, req, OPT["max_call"], OPT["wage_call"])
    rows_x.append({"x": x, "kỳ vọng": cost_s.mean(), "mục tiêu (λ)": objective(cost_s, OPT["lam"]),
                   "kỳ vọng + CVaR (λ=1)": objective(cost_s, 1.0)})
demo_staff = pd.DataFrame(rows_x).set_index("x")
demo_staff.plot(marker="o", figsize=(10, 3), title="Chi phí theo số người cố định")
plt.show()
display(demo_staff.round(0))

# %% cell opt-v6-60
def two_stage_milp(req, max_call=OPT["max_call"], wage_call=OPT["wage_call"], lam=OPT["lam"]):
    """Dạng MILP đầy đủ. Biến: x, r(s), thiếu(s), eta, xi(s)."""
    S, a = len(req), OPT["cvar_alpha"]
    c = np.r_[CFG.wage_shift, np.full(S, wage_call / S), np.full(S, CFG.short_staff_cost / S),
              lam, np.full(S, lam / ((1 - a) * S))]
    I, one, zero = np.eye(S), np.ones((S, 1)), np.zeros((S, S))
    cover = LinearConstraint(np.hstack([one, I, I, 0 * one, zero]), lb=req)
    tail = LinearConstraint(np.hstack([-CFG.wage_shift * one, -wage_call * I, -CFG.short_staff_cost * I, one, I]), lb=0)
    lb = np.r_[CFG.min_staff, np.zeros(2 * S), -np.inf, np.zeros(S)]
    ub = np.r_[np.inf, np.full(S, max_call), np.full(S, np.inf), np.inf, np.full(S, np.inf)]
    res = milp(c, constraints=[cover, tail], bounds=Bounds(lb, ub),
               integrality=np.r_[np.ones(1 + 2 * S), np.zeros(1 + S)], options={"time_limit": 60})
    assert res.x is not None, res.message
    return int(round(res.x[0])), res.fun
print("[✓] two_stage_milp()")

# %% cell opt-v6-62
for i in (0, len(test_rows) // 2, len(test_rows) - 1):          # đối chiếu duyệt hết với MILP
    req = required_staff(G_test[i, :100])
    x_milp, value = two_stage_milp(req)
    x_enum = two_stage(req, CFG.min_staff, max(CFG.min_staff, int(req.max())), OPT["max_call"], OPT["wage_call"], OPT["lam"])
    enum_value = objective(stage_cost(x_enum, req, OPT["max_call"], OPT["wage_call"]), OPT["lam"])
    assert np.isclose(value, enum_value, rtol=2e-4), (value, enum_value)
print("Duyệt hết khớp với MILP")

# %% cell opt-v6-64
def staff_need(log_center, errors):
    """Cách cũ: số người tối thiểu hóa chi phí kỳ vọng."""
    demand_s = to_guests(log_center + errors)
    choices = np.arange(CFG.min_staff, int(np.ceil(demand_s.max() / CFG.guests_per_staff)) + CFG.min_staff + 1)
    required = np.ceil(demand_s / CFG.guests_per_staff)
    cost = [CFG.wage_shift * n + CFG.short_staff_cost * np.maximum(required - n, 0).mean() for n in choices]
    return int(choices[int(np.argmin(cost))])


def schedule(need):
    """Cách cũ: MILP làm mượt cả kỳ."""
    n = len(need)
    c = np.r_[np.full(n, CFG.wage_shift), np.full(n, CFG.short_staff_cost)]
    cover = LinearConstraint(np.hstack([np.eye(n), np.eye(n)]), lb=need)
    step_matrix = np.hstack([np.eye(n, k=1) - np.eye(n), np.zeros((n, n))])[:-1]
    smooth = LinearConstraint(step_matrix, -CFG.max_staff_change, CFG.max_staff_change)
    res = milp(c, constraints=[cover, smooth], integrality=np.ones(2 * n),
               bounds=Bounds(np.r_[np.full(n, CFG.min_staff), np.zeros(n)], np.inf), options={"time_limit": 5})
    return np.round(res.x[:n]) if res.x is not None else need
print("[✓] staff_need / schedule")

# %% cell opt-v6-66
errors = np.random.default_rng(CFG.seed).choice(err_before, 500)
old_need = pd.Series([staff_need(x, errors) for x in test_rows[CHOSEN]], index=test_rows.index)
test_rows["staff_old"] = 0.0
for _, day in test_rows.sort_values("date").groupby("air_store_id"):
    test_rows.loc[day.index, "staff_old"] = schedule(old_need.loc[day.index].to_numpy())
test_rows["staff_plan"] = roll_staff(test_rows, G_test)              # mới
x_nocall = roll_staff(test_rows, G_test, max_call=0)
x_naive = np.maximum(required_staff(to_guests(test_rows["Trung bình cùng thứ"])), CFG.min_staff)
print("[✓] Đã lập lịch")

# %% cell opt-v6-68
def staff_metrics(x, max_call, wage_call=OPT["wage_call"]):
    req = required_staff(test_rows.visitors)
    call, short = np.clip(req - x, 0, max_call), np.maximum(req - x - max_call, 0)
    return {"ca cố định": x.sum(), "ca gọi thêm": call.sum(), "ca còn thiếu": short.sum(),
            "% quán-ngày quá tải": 100 * np.mean(short > 0),
            "chi phí lương + phạt (VNĐ)": np.sum(CFG.wage_shift * x + wage_call * call + CFG.short_staff_cost * short)}


staff_table = pd.DataFrame({
    "Cùng thứ, không gọi thêm": staff_metrics(x_naive, 0),
    "MILP cũ, không gọi thêm": staff_metrics(test_rows.staff_old.to_numpy(), 0),
    "MILP cũ + gọi thêm": staff_metrics(test_rows.staff_old.to_numpy(), OPT["max_call"]),
    "Two-stage, không gọi thêm": staff_metrics(x_nocall, 0),
    "Two-stage + CVaR + gọi thêm": staff_metrics(test_rows.staff_plan.to_numpy(), OPT["max_call"])}).T
display(staff_table.round(1))
staff_table["chi phí lương + phạt (VNĐ)"].sort_values().plot.barh(figsize=(10, 3), title="Chi phí nhân sự (thấp là tốt)")
plt.tight_layout(); plt.show()
cost_col_staff = "chi phí lương + phạt (VNĐ)"
a = staff_table.loc["MILP cũ + gọi thêm", cost_col_staff]
b = staff_table.loc["Two-stage + CVaR + gọi thêm", cost_col_staff]
nhan_xet(f"khi cả hai đều được gọi thêm, two-stage chênh {a - b:+,.0f} VNĐ so với MILP cũ (số dương là tiết kiệm).",
         "đây là phần đóng góp của mô hình; phần còn lại là nhờ có quyền gọi thêm.",
         "λ > 0 chấp nhận trả thêm chi phí trung bình để bớt ngày xấu.")

# %% cell opt-v6-70
one = test_rows[test_rows.air_store_id == test_rows.air_store_id.iloc[demo]].sort_values("date")
plt.figure(figsize=(14, 4))
plt.step(one.date, required_staff(one.visitors), where="mid", color="black", label="cần thực tế")
plt.step(one.date, one.staff_old, where="mid", ls="--", label="MILP cũ")
plt.step(one.date, one.staff_plan, where="mid", label="two-stage (cố định)")
plt.ylabel("số người"); plt.legend(); plt.show()

# %% cell opt-v6-72
sens = []
for ratio in (1.1, 1.3, 1.8):
    for lam in (0.0, 0.2, 1.0):
        x = roll_staff(test_rows, G_test, wage_call=ratio * CFG.wage_shift, lam=lam)
        sens.append({"lương gọi thêm / ca thường": ratio, "λ": lam,
                     **staff_metrics(x, OPT["max_call"], ratio * CFG.wage_shift)})
staff_sensitivity = pd.DataFrame(sens)
display(staff_sensitivity.round(1))
sns.heatmap(staff_sensitivity.pivot(index="lương gọi thêm / ca thường", columns="λ", values="ca còn thiếu"),
            annot=True, fmt=".0f", cmap="Reds")
plt.title("Số ca còn thiếu"); plt.show()

# %% cell v7-9
def reservation_counts(res):
    r = res[res.air_store_id.isin(STORES)]
    night = r.visit_date - DAY + pd.Timedelta(hours=CFG.cutoff_hour)
    morning = r.visit_date + pd.Timedelta(hours=10)
    out = r.assign(res_night=r.reserve_visitors.where(r.reserve_datetime <= night, 0),
                   res_morning=r.reserve_visitors.where((r.reserve_datetime > night) & (r.reserve_datetime <= morning), 0))
    return out.groupby(["air_store_id", "visit_date"])[["res_night", "res_morning"]].sum()


RC = reservation_counts(reservations)


def morning_m(frame):
    key = pd.MultiIndex.from_arrays([frame.air_store_id.astype(str), frame.date])
    c = RC.reindex(key).fillna(0)
    return np.log1p((c.res_night + c.res_morning).to_numpy()) - np.log1p(c.res_night.to_numpy())


oos["m"] = morning_m(oos)


def signal_for(frame):
    """Dịch chuyển log dự kiến do đặt bàn buổi sáng; β chỉ học từ ngày trước cửa sổ."""
    past = oos[oos.date < frame.date.min()]
    center = past.m.mean()
    beta = np.cov(past.m, past.err)[0, 1] / max(past.m.var(), 1e-9)
    hist_signal = beta * (past.m.to_numpy() - center)
    bins = np.array([b.mean() for b in np.array_split(np.sort(hist_signal), 5)])
    return beta * (morning_m(frame) - center), bins, beta


print(f"β = {signal_for(test_rows)[2]:.3f} | quán-ngày test có đặt bàn buổi sáng: {100 * np.mean(morning_m(test_rows) > 0):.1f}%")

# %% cell v7-11
def best_call(x, req, wage_call, lam):
    """Trả về (r tốt nhất, chi phí từng kịch bản) khi chưa biết chắc nhu cầu."""
    options = []
    for r in range(OPT["max_call"] + 1):
        cost = CFG.wage_shift * x + wage_call * r + CFG.short_staff_cost * np.maximum(req - x - r, 0)
        options.append((objective(cost, lam), r, cost))
    _, r, cost = min(options, key=lambda t: t[0])
    return r, cost


def roll_staff_morning(frame, G, wage_call=OPT["wage_call"], lam=OPT["lam"]):
    plan = np.zeros(len(frame))
    _, bins, _ = signal_for(frame)
    logs, dates = np.log1p(G), frame.date.to_numpy()
    for pos in frame.groupby("air_store_id").indices.values():
        previous = None
        for i in pos[np.argsort(dates[pos])]:
            reqs = [required_staff(np.expm1(logs[i] + v)) for v in bins]
            low, high = CFG.min_staff, max(CFG.min_staff, int(max(q.max() for q in reqs)))
            if previous is not None:
                low, high = max(CFG.min_staff, previous - CFG.max_staff_change), previous + CFG.max_staff_change
            values = [objective(np.concatenate([best_call(x, q, wage_call, lam)[1] for q in reqs]), lam)
                      for x in range(int(low), int(high) + 1)]
            previous = plan[i] = int(low) + int(np.argmin(values))
    return plan


def morning_call(frame, G, x, wage_call=OPT["wage_call"], lam=OPT["lam"]):
    signal = signal_for(frame)[0]
    return np.array([best_call(x[i], required_staff(np.expm1(np.log1p(G[i]) + signal[i])), wage_call, lam)[0]
                     for i in range(len(frame))], dtype=float)


x_perfect = test_rows.staff_plan.to_numpy().copy()                  # v6: tối ưu với giả định biết đúng
test_rows["staff_plan"] = roll_staff_morning(test_rows, G_test)     # v7


def morning_metrics(x, call):
    req = required_staff(test_rows.visitors)
    short = np.maximum(req - x - call, 0)
    return {"ca cố định": x.sum(), "ca gọi thêm": call.sum(), "ca còn thiếu": short.sum(),
            "% quán-ngày quá tải": 100 * np.mean(short > 0),
            "chi phí lương + phạt (VNĐ)": np.sum(CFG.wage_shift * x + OPT["wage_call"] * call + CFG.short_staff_cost * short)}


old_x, new_x = test_rows.staff_old.to_numpy(), test_rows.staff_plan.to_numpy()
morning_table = pd.DataFrame({
    "MILP cũ, không gọi thêm": morning_metrics(old_x, 0 * old_x),
    "MILP cũ + gọi buổi sáng": morning_metrics(old_x, morning_call(test_rows, G_test, old_x)),
    "Two-stage v7 + gọi buổi sáng": morning_metrics(new_x, morning_call(test_rows, G_test, new_x)),
    "(Cận trên) MILP cũ + biết đúng nhu cầu": staff_metrics(old_x, OPT["max_call"]),
    "(Cận trên) Two-stage v6 + biết đúng nhu cầu": staff_metrics(x_perfect, OPT["max_call"])}).T
display(morning_table[list(morning_metrics(old_x, old_x * 0))].round(1))

# %% cell opt-v6-74
def schaake_scenarios(frame, S=OPT["S_sim"]):
    """Phân phối biên của từng quán, ghép theo thứ hạng của các tuần lịch sử (giữ phụ thuộc giữa ngày và giữa quán)."""
    rng = np.random.default_rng(CFG.seed)
    past = zmat[zmat.index < frame.date.min()]
    days = pd.date_range(frame.date.min(), frame.date.max())
    values, index = past.to_numpy(), past.index
    template = np.zeros((S, len(days), len(STORES)))
    for start in range(0, len(days), 7):
        length = min(7, len(days) - start)
        ok = [i for i in range(len(index) - 6) if index[i].dayofweek == days[start].dayofweek
              and (index[i + 6] - index[i]).days == 6]
        for s, i in enumerate(rng.choice(ok, S)):
            template[s, start:start + length] = values[i:i + length]
    ranks = (template + 1e-9 * rng.random(template.shape)).argsort(axis=0).argsort(axis=0)
    margins = np.quantile(values, (np.arange(S) + 0.5) / S, axis=0)          # (S, số quán)
    t = days.get_indexer(frame.date)
    i = frame.air_store_id.map(STORE_IDX).to_numpy()
    z = margins[ranks[:, t, i], i[None, :]].T                                # (số dòng, S)
    return to_guests(frame[CHOSEN].to_numpy()[:, None] + frame.sigma.to_numpy()[:, None] * z)
world = schaake_scenarios(test_rows)
print(f"[✓] Kịch bản: {world.shape[0]} quán-ngày × {world.shape[1]} quỹ đạo")

# %% cell opt-v6-76
indep = np.random.default_rng(1).permuted(world, axis=1)
def daily_std(w):
    return pd.DataFrame(w, index=test_rows.date.to_numpy()).groupby(level=0).sum().std(axis=1).mean()
print(f"Độ lệch chuẩn của tổng khách/ngày — Schaake: {daily_std(world):.1f} | ghép độc lập: {daily_std(indep):.1f}")

# %% cell opt-v6-78
def simulate(frame, world, policy, price=CFG.price, cost=CFG.cost, capacity=CFG.guests_per_staff, return_paths=False):
    """world: (số dòng, số quỹ đạo) số khách."""
    n_path = world.shape[1]
    fresh = np.ceil(policy["order"] * CFG.attach_rate * (1 - CFG.share_2d))
    target = np.ceil(policy["target_2d"] * CFG.attach_rate * CFG.share_2d)
    profit, waste, short_food, overload, sold_total, need_total = (np.zeros(n_path) for _ in range(6))
    dates = frame.date.to_numpy()
    for pos in frame.groupby("air_store_id").indices.values():
        old, previous = np.zeros(n_path), None
        for i in pos[np.argsort(dates[pos])]:
            if previous is not None and dates[i] - previous > np.timedelta64(1, "D"):
                waste += old
                old = np.zeros(n_path)
            guests = world[i]
            portions = np.round(guests * CFG.attach_rate)
            need2 = np.round(portions * CFG.share_2d)
            need1 = portions - need2
            sold1 = np.minimum(fresh[i], need1)
            new = np.maximum(target[i] - old, 0)
            from_old = np.minimum(old, need2)
            from_new = np.minimum(new, need2 - from_old)
            waste += fresh[i] - sold1 + old - from_old
            sold = sold1 + from_old + from_new
            sold_total += sold
            need_total += portions
            req = required_staff(guests, capacity)
            x = policy["staff"][i]
            # có "call": số người gọi thêm đã chốt từ buổi sáng; không có: giả định biết đúng nhu cầu (v6)
            call = policy["call"][i] if "call" in policy else np.clip(req - x, 0, policy["max_call"])
            gap = np.maximum(req - x - call, 0)
            profit += (price * sold - cost * (fresh[i] + new) - CFG.wage_shift * x
                       - OPT["wage_call"] * call - CFG.short_staff_cost * gap)
            short_food += portions > sold
            overload += gap > 0
            old, previous = new - from_new, dates[i]
        waste += old
    if return_paths:
        return profit
    worst = np.sort(profit)[:max(1, int(np.ceil(0.05 * n_path)))]
    return {"lợi nhuận TB": profit.mean(), "lợi nhuận P5": np.quantile(profit, 0.05), "CVaR 5% xấu nhất": worst.mean(),
            "suất hủy TB": waste.mean(), "% suất đáp ứng": 100 * sold_total.sum() / need_total.sum(),
            "% quán-ngày thiếu hàng": 100 * short_food.mean() / len(frame),
            "% quán-ngày quá tải": 100 * overload.mean() / len(frame)}
print("[✓] simulate()")

# %% cell opt-v6-80
naive_guests = pooled_guests(test_rows, CFG.q_star, "Trung bình cùng thứ")
PACKAGES = {
    "Cùng thứ": {"order": naive_guests, "target_2d": naive_guests, "staff": x_naive, "max_call": 0},
    "Cũ": {"order": pooled_guests(test_rows, CFG.q_star), "target_2d": target_old,
           "staff": test_rows.staff_old.to_numpy(), "max_call": 0},
    "Cũ + gọi thêm": {"order": pooled_guests(test_rows, CFG.q_star), "target_2d": target_old,
                      "staff": test_rows.staff_old.to_numpy(), "max_call": OPT["max_call"]},
    "Mới": {"order": test_rows.nv_guests.to_numpy(), "target_2d": target_new,
            "staff": test_rows.staff_plan.to_numpy(), "max_call": OPT["max_call"]},
}
# v7: số người gọi thêm chốt bằng thông tin BUỔI SÁNG, cùng một quy tắc cho cũ và mới
PACKAGES["Mới (v6: biết đúng nhu cầu)"] = {**PACKAGES["Mới"], "staff": x_perfect}
PACKAGES["Cũ + gọi thêm"]["call"] = morning_call(test_rows, G_test, test_rows.staff_old.to_numpy())
test_rows["staff_call"] = morning_call(test_rows, G_test, test_rows.staff_plan.to_numpy())
PACKAGES["Mới"]["call"] = test_rows.staff_call.to_numpy()
print("[✓]", list(PACKAGES))

# %% cell opt-v6-82
realized = pd.DataFrame({k: simulate(test_rows, test_rows.visitors.to_numpy()[:, None], p)
                         for k, p in PACKAGES.items()}).T
print("Trên số khách THẬT (bằng chứng chính). P5 và CVaR trùng trung bình vì chỉ có một quỹ đạo.")
display(realized.round(1))
realized["lợi nhuận TB"].sort_values().plot.barh(figsize=(10, 3), title="Lợi nhuận sau lương và phạt, số khách thật")
plt.tight_layout(); plt.show()

# %% cell opt-v6-84
plt.figure(figsize=(12, 4))
for name, policy in PACKAGES.items():
    plt.hist(simulate(test_rows, world, policy, return_paths=True), bins=30, alpha=0.5, label=name)
plt.xlabel("lợi nhuận 42 ngày (VNĐ)"); plt.ylabel("số quỹ đạo"); plt.legend(); plt.show()

# %% cell opt-v6-86
hist = history(F, TEST_START)
ratio_to_usual = hist.visitors / hist.groupby(["air_store_id", "dow"], observed=True).visitors.transform("median")


def effect_of(mask):
    return float(ratio_to_usual[mask].median() / ratio_to_usual[~mask].median()) if mask.sum() >= 20 else 1.0


rain_effect = effect_of(hist.precip.fillna(0) >= 10) if "precip" in hist else 1.0
holiday_effect = effect_of(hist.holiday_flg == 1)
STRESS = {"Bình thường": {}, "Mưa lớn mọi ngày": {"shift": rain_effect}, "Cầu kiểu ngày lễ": {"shift": holiday_effect},
          "Giá vốn +20%": {"cost": CFG.cost * 1.2}, "Giá bán -20%": {"price": CFG.price * 0.8},
          "Năng suất -20%": {"capacity": CFG.guests_per_staff * 0.8}}
rows_sim = {}
for stress, kw in STRESS.items():
    kw = dict(kw)
    shifted = world * kw.pop("shift", 1.0)
    for name, policy in PACKAGES.items():
        rows_sim[(stress, name)] = simulate(test_rows, shifted, policy, **kw)
simulation = pd.DataFrame(rows_sim).T
print(f"Kịch bản Schaake | mưa lớn x{rain_effect:.3f} | ngày lễ x{holiday_effect:.3f}")
display(simulation.round(1))
simulation["lợi nhuận TB"].unstack().plot.barh(figsize=(11, 6), title="Lợi nhuận theo kịch bản")
plt.tight_layout(); plt.show()

# %% cell v7-13
def robust_orders(frame, G, eps_normal=0.08, eps_holiday=0.25):
    hol = ((F.loc[frame.index].holiday_flg == 1) | (frame.date + DAY).map(is_holiday).fillna(0).eq(1)).to_numpy()
    out = np.zeros(len(frame))
    tail = int(np.ceil(0.15 * G.shape[1]))
    for i in range(len(frame)):
        d = G[i] * CFG.attach_rate
        q = np.arange(np.floor(np.quantile(d, 0.3)), np.ceil(np.quantile(d, 0.995)) + 1)[:, None]
        cost = CFG.co * np.maximum(q - d, 0) + CFG.cu * np.maximum(d - q, 0)
        e = eps_holiday if hol[i] else eps_normal
        score = (1 - e) * cost.mean(axis=1) + e * np.partition(cost, -tail, axis=1)[:, -tail:].mean(axis=1)
        out[i] = q[np.argmin(score), 0]
    return out, hol


rows_dro = []
for window in ["fold4", "calib", "test"]:
    frame = prepare(window)
    G = scenarios(frame)
    real = frame.visitors.to_numpy() * CFG.attach_rate
    saa = np.ceil(np.quantile(G, CFG.q_star, axis=1) * CFG.attach_rate)
    dro, hol = robust_orders(frame, G)
    for seg_name, mask in [("thường", ~hol), ("lễ / đêm trước lễ", hol)]:
        for name, order in [("ER-SAA", saa), ("Kỳ vọng + CVaR", dro)]:
            rows_dro.append({"cửa sổ": window, "loại ngày": seg_name, "phương án": name, "quán-ngày": mask.sum(),
                             "chi phí": money_loss(real[mask], order[mask]).sum(),
                             "% thiếu": 100 * np.mean(order[mask] < real[mask]) if mask.any() else np.nan})
dro_table = pd.DataFrame(rows_dro).pivot_table(index=["cửa sổ", "loại ngày", "quán-ngày"], columns="phương án",
                                              values=["chi phí", "% thiếu"])
display(dro_table.round(1))

# %% cell v7-15
def log_band(G):
    return np.log1p(np.quantile(G, 0.1, axis=1)), np.log1p(np.quantile(G, 0.9, axis=1))


lo_c, hi_c = log_band(G_calib)
y_c = np.log1p(calib_rows.visitors.to_numpy())
pool = list(np.maximum(lo_c - y_c, y_c - hi_c))
lo_t, hi_t = log_band(G_test)
alpha, adj_lo, adj_hi = 0.20, np.zeros(len(test_rows)), np.zeros(len(test_rows))
for date, pos in sorted(test_rows.groupby("date").indices.items()):
    q = finite_quantile(np.array(pool[-2000:]), 1 - alpha)
    adj_lo[pos], adj_hi[pos] = np.expm1(lo_t[pos] - q), np.expm1(np.maximum(hi_t[pos] + q, lo_t[pos] - q))
    y_t = np.log1p(test_rows.visitors.to_numpy()[pos])
    miss = np.mean((np.expm1(y_t) < adj_lo[pos]) | (np.expm1(y_t) > adj_hi[pos]))
    alpha = float(np.clip(alpha + 0.05 * (0.20 - miss), 0.01, 0.45))
    pool += list(np.maximum(lo_t[pos] - y_t, y_t - hi_t[pos]))
v = test_rows.visitors.to_numpy()
cover_table = pd.DataFrame({
    name: {"độ phủ": np.mean((v >= a) & (v <= b)), "độ rộng": np.mean(b - a)}
    for name, a, b in [("ER-SAA thô", np.expm1(lo_t), np.expm1(hi_t)), ("ER-SAA + ACI", adj_lo, adj_hi)]}).T
display(cover_table.round(3))

# %% cell v7-17
from dataclasses import replace


def evaluate_assumption(**change):
    global CFG
    base = CFG
    CFG = replace(base, **change)
    try:
        real = test_rows.visitors.to_numpy() * CFG.attach_rate
        nv_old = money_loss(real, np.ceil(pooled_guests(test_rows, CFG.q_star) * CFG.attach_rate)).sum()
        nv_new = money_loss(real, np.ceil(np.quantile(G_test, CFG.q_star, axis=1) * CFG.attach_rate)).sum()
        a_old = min(levels, key=lambda a: simulate_2day(calib_rows, pooled_guests(calib_rows, a))["chi phí"])
        a_new = min(range(len(levels)), key=lambda k: simulate_2day(calib_rows, Q_cal[k])["chi phí"])
        d_old = simulate_2day(test_rows, pooled_guests(test_rows, a_old))["chi phí"]
        d_new = simulate_2day(test_rows, Q_test[a_new])["chi phí"]
        return {"newsvendor cũ": nv_old, "newsvendor mới": nv_new, "% giảm NV": 100 * (1 - nv_new / nv_old),
                "2 ngày cũ": d_old, "2 ngày mới": d_new, "% giảm 2 ngày": 100 * (1 - d_new / d_old)}
    finally:
        CFG = base


settings = {"cơ sở": {}}
settings.update({f"hàng 2 ngày {int(100 * s)}%": {"share_2d": s} for s in (0.2, 0.3, 0.6)})
settings.update({f"khách gọi cá {int(100 * a)}%": {"attach_rate": a} for a in (0.7, 1.0)})
settings.update({f"giá vốn {int(100 * f)}% giá bán": {"cost": f * CFG.price} for f in (0.25, 0.45)})
sensitivity = pd.DataFrame({k: evaluate_assumption(**v) for k, v in settings.items()}).T
display(sensitivity.round(1))

# %% cell v7-18
# mức phạt thiếu người
penalty_rows = []
for penalty in (400_000, 600_000, 900_000):
    base = CFG
    CFG = replace(base, short_staff_cost=penalty)
    x_new = roll_staff_morning(test_rows, G_test)
    for name, x in [("MILP cũ + gọi sáng", test_rows.staff_old.to_numpy()), ("Two-stage v7 + gọi sáng", x_new)]:
        penalty_rows.append({"phạt": penalty, "phương án": name, **morning_metrics(x, morning_call(test_rows, G_test, x))})
    CFG = base
penalty_table = pd.DataFrame(penalty_rows)
display(penalty_table.round(1))

# trần ngân sách nguyên liệu: trần nào thì bắt đầu có tác dụng?
budget_rows = []
rng = np.random.default_rng(CFG.seed)
for budget in (1_000_000, 1_500_000, 3_500_000):
    old_p, new_p, hit = 0.0, 0.0, 0
    for i, (pred, visitors) in enumerate(zip(test_rows[CHOSEN], test_rows.visitors)):
        g_old = to_guests(pred + rng.choice(err_before, 100))
        buy_old = allocate(g_old[:, None] * RATE, budget=budget)
        buy_new = allocate(rng.binomial(np.rint(G_test[i, :100]).astype(int)[:, None], RATE).astype(float), budget=budget)
        real = rng.binomial(int(visitors), RATE, size=(300, len(RATE)))
        old_p += (PRICE * np.minimum(buy_old, real)).mean(axis=0).sum() - COST @ buy_old
        new_p += (PRICE * np.minimum(buy_new, real)).mean(axis=0).sum() - COST @ buy_new
        hit += COST @ buy_new > 0.97 * budget
    budget_rows.append({"ngân sách": budget, "lợi nhuận cũ": old_p, "lợi nhuận mới": new_p,
                        "% quán-ngày chạm trần": 100 * hit / len(test_rows)})
budget_table = pd.DataFrame(budget_rows)
display(budget_table.round(1))

# %% cell opt-v6-88
staff_cost = staff_table["chi phí lương + phạt (VNĐ)"]
summary_opt = pd.DataFrame([
    ("Newsvendor: chi phí", policy_table.loc["Newsvendor cũ (phân vị gộp)"].iloc[0], policy_table.loc["Newsvendor q*"].iloc[0], "thấp"),
    ("Hàng 2 ngày: chi phí", two_day_table["chi phí"].iloc[0], two_day_table["chi phí"].iloc[-1], "thấp"),
    ("Nhiều nguyên liệu: lợi nhuận", lp_table.iloc[0, 0], lp_table.iloc[-1, 0], "cao"),
    ("Xếp ca: chi phí (cả hai gọi buổi sáng)", morning_table.loc["MILP cũ + gọi buổi sáng"].iloc[-1], morning_table.loc["Two-stage v7 + gọi buổi sáng"].iloc[-1], "thấp"),
    ("Mô phỏng: lợi nhuận", realized.loc["Cũ + gọi thêm", "lợi nhuận TB"], realized.loc["Mới", "lợi nhuận TB"], "cao"),
], columns=["chỉ số", "cũ", "mới", "tốt khi"])
better = np.where(summary_opt["tốt khi"] == "thấp", summary_opt["mới"] < summary_opt["cũ"], summary_opt["mới"] > summary_opt["cũ"])
summary_opt["kết luận"] = np.where(better, "mới tốt hơn", "mới CHƯA tốt hơn")
display(summary_opt)

# %% cell opt-v6-90
for name, table in {"13_scenarios": scenario_table, "14_two_day": two_day_table, "15_lp": lp_table,
                    "16_staff": staff_table, "17_staff_sensitivity": staff_sensitivity,
                    "18_realized": realized,
                    "19_summary": summary_opt, "20_morning_staff": morning_table, "21_dro": dro_table,
                    "22_coverage": cover_table, "23_sensitivity": sensitivity, "24_penalty": penalty_table,
                    "25_budget": budget_table}.items():
    table.to_csv(CFG.out_dir / f"{name}.csv", encoding="utf-8-sig")
(CFG.out_dir / "opt_assumptions.json").write_text(json.dumps(OPT, indent=2), encoding="utf-8")
print("[✓] Đã lưu vào", CFG.out_dir)

# %% cell 20a8fc1a
scoreboard = (daily_money["Trung bình cùng thứ"] - daily_money["Newsvendor q*"]).cumsum()
scoreboard.plot(figsize=(11, 4), title="Tiền tiết kiệm cộng dồn so với nhập theo trung bình cùng thứ (VNĐ)")
plt.axhline(0, c="k", lw=0.8)
plt.savefig(CFG.out_dir / "scoreboard.png", dpi=130)
plt.show()

app_data = test_rows[["air_store_id", "date", "visitors", "p50_guests", "nv_guests", "staff_plan", "staff_call"]].join(
    test_q[["aci_lo", "aci_hi", "high_risk"]]).join(F[["res_total", "holiday_flg", "pre_off"]])
app_data["baseline_guests"] = to_guests(test_rows["Trung bình cùng thứ"])
assumptions = {k: v for k, v in asdict(CFG).items() if not isinstance(v, Path)}

outputs = {
    "01_data_dictionary": data_dictionary, "02_funnel": pd.DataFrame(funnel), "03_audit": pd.DataFrame(audit),
    "04_eda_conclusions": eda_conclusions, "05_ablation": ablation, "06_vif": vif.to_frame("vif"),
    "07_validation": val_table, "08_test": test_table, "09_horizon": horizon_table,
    "10_intervals": interval_table, "11_policies": policy_table, "12_simulation": simulation,
}
for name, table in outputs.items():
    table.to_csv(CFG.out_dir / f"{name}.csv", encoding="utf-8-sig")
app_data.to_csv(CFG.out_dir / "app_data.csv", index=False)
P.to_csv(CFG.out_dir / "predictions_log1p.csv", index=False)

manifest = {
    "assumptions": assumptions, "stores": STORES, "features": ALL_FEATURES, "chosen": CHOSEN,
    "windows": {k: [str(a.date()), str(b.date())] for k, (a, b) in WINDOWS.items()},
    "panel_hash": hashlib.sha256(pd.util.hash_pandas_object(
        panel[["air_store_id", "date", "visitors"]]).values.tobytes()).hexdigest()[:16],
    "adversarial_auc": adv_auc,
}
(CFG.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print("Đã xuất vào", CFG.out_dir.resolve())

# %% cell 5acd1d51
summary = pd.DataFrame({
    "Chỉ số": ["Mô hình được chọn", "RMSLE test", "MAE test (khách)", "Độ phủ khoảng ACI",
               "Tiết kiệm trong kỳ test (VNĐ)", "Tổng số ca"],
    "Giá trị": [CHOSEN, f"{best_t.RMSLE:.4f}", f"{best_t.MAE:.1f}", f"{aci.PICP:.1%}",
                f"{saving:,.0f}", f"{(test_rows.staff_plan + test_rows.staff_call).sum():,.0f}"],
})
display(summary)

ket_luan = ("Nhập hàng theo mô hình rẻ hơn cách lấy trung bình cùng thứ trong kỳ test." if saving > 0 else
            "Trong kỳ test, mô hình CHƯA rẻ hơn cách lấy trung bình cùng thứ; chưa nên triển khai.")
display(Markdown(f"""
**Kết luận:** {ket_luan}

**Khuyến nghị sử dụng**
1. Mỗi tối lúc {CFG.cutoff_hour}:00, chạy dự báo cho ngày hôm sau và chốt lượng nhập theo mức q*.
2. Ngày bị gắn cờ rủi ro cao: quản lý xem lại, chuẩn bị nguyên liệu dự phòng và người gọi thêm.
3. Ghi lại số suất hủy, số lần hết món để thay các giả định bằng số thật.

**Lộ trình:** chạy song song với cách làm cũ ở vài quán, so chi phí thực tế, đạt thì mới mở rộng.
Huấn luyện lại hằng tuần và theo dõi độ phủ khoảng dự báo để phát hiện dữ liệu thay đổi.
"""))

# %% xuất cho app Streamlit (thêm ngoài notebook, không đổi kết quả)
APP_LEVELS = np.round(np.arange(0.05, 0.96, 0.01), 2)
scen = pd.DataFrame(np.quantile(G_test, APP_LEVELS, axis=1).T, columns=[f"q{int(round(a*100)):02d}" for a in APP_LEVELS])
scen.insert(0, "date", test_rows.date.to_numpy()); scen.insert(0, "air_store_id", test_rows.air_store_id.to_numpy())
scen.round(2).to_csv(CFG.out_dir / "app_scenarios.csv", index=False)
info[info.air_store_id.isin(STORES)][["air_store_id", "air_genre_name", "air_area_name"]].to_csv(CFG.out_dir / "app_stores.csv", index=False)
print("[✓] Đã xuất dữ liệu cho app")
