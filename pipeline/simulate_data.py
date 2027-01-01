"""Sinh dữ liệu MÔ PHỎNG theo đúng tên file và cột của bộ Recruit, để chạy thử pipeline và app.

Nguyên tắc tránh thiên lệch:
- Tham số được chốt trước, không chỉnh lại sau khi xem kết quả của mô hình.
- Bộ sinh không dùng feature, mô hình hay kịch bản nào của pipeline.
- Hiệu ứng thứ, lễ, mưa của từng quán được bốc ngẫu nhiên, có quán tăng và có quán giảm.
- Lưu ý: mỗi quán có độ dao động riêng (thực tế cũng vậy), điều này hợp với giả định của ER-SAA.
Kết quả trên dữ liệu này CHỈ để kiểm tra code chạy đúng, không phải bằng chứng cho báo cáo.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GENRES = ["Izakaya", "Cafe/Sweets", "Dining bar", "Italian/French", "Japanese food", "Bar/Cocktail"]
AREAS = [("Tōkyō-to Shibuya-ku Shibuya", 35.66, 139.70), ("Tōkyō-to Minato-ku Shiba", 35.66, 139.75),
         ("Ōsaka-fu Ōsaka-shi Ōgimachi", 34.70, 135.50), ("Fukuoka-ken Fukuoka-shi Daimyō", 33.59, 130.40),
         ("Hokkaidō Sapporo-shi Minami", 43.06, 141.35)]
HOLIDAYS = """2016-01-01 2016-01-02 2016-01-03 2016-01-11 2016-02-11 2016-03-21 2016-04-29 2016-05-03 2016-05-04
2016-05-05 2016-07-18 2016-08-11 2016-09-19 2016-09-22 2016-10-10 2016-11-03 2016-11-23 2016-12-23 2016-12-31
2017-01-01 2017-01-02 2017-01-03 2017-01-09 2017-02-11 2017-03-20 2017-04-29 2017-05-03 2017-05-04 2017-05-05""".split()


def main(out: Path, seed: int):
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    days = pd.date_range("2016-01-01", "2017-04-22")
    cal_days = pd.date_range("2016-01-01", "2017-05-31")
    holiday = cal_days.strftime("%Y-%m-%d").isin(HOLIDAYS).astype(int)
    n_days, dow = len(days), days.dayofweek.to_numpy()
    hol = holiday[: n_days]
    month = days.dayofyear.to_numpy()

    # thời tiết theo vùng
    weather = []
    for _, lat, _lon in AREAS:
        base = 16 - 0.6 * (lat - 35) - 10 * np.cos(2 * np.pi * (month - 20) / 365.25)
        temp = base + rng.normal(0, 2.5, n_days)
        rain = np.where(rng.random(n_days) < 0.3, rng.gamma(0.8, 12, n_days), 0.0)
        weather.append((temp, rain))

    n_air, n_hpg_extra = 80, 400
    air_ids = [f"air_sim{i:04d}" for i in range(n_air)]
    area_of = rng.integers(0, len(AREAS), n_air)
    stores, visits, air_res, hpg_res, relation, hpg_info, meta = [], [], [], [], [], [], []
    area_shock = rng.normal(0, 0.08, (len(AREAS), n_days))

    def reservations(rows, key, sid, day, guests):
        """Tách `guests` khách thành các nhóm đặt bàn với thời gian đặt trước ngẫu nhiên."""
        left = int(guests)
        while left > 0:
            size = min(left, int(rng.integers(1, 7)))
            left -= size
            visit = day + pd.Timedelta(hours=int(rng.integers(12, 23)))
            u = rng.random()
            if u < 0.12:      # đặt ngay buổi sáng hôm đến
                booked = day + pd.Timedelta(hours=int(rng.integers(0, 11)))
            else:
                lead = int(rng.geometric(0.22))
                booked = day - pd.Timedelta(days=lead) + pd.Timedelta(hours=int(rng.integers(8, 24)))
            rows.append({key: sid, "visit_datetime": visit, "reserve_datetime": min(booked, visit),
                         "reserve_visitors": size})

    for i, sid in enumerate(air_ids):
        a = area_of[i]
        name, lat, lon = AREAS[a]
        lat, lon = lat + rng.normal(0, 0.012), lon + rng.normal(0, 0.012)
        genre = GENRES[rng.integers(len(GENRES))]
        stores.append({"air_store_id": sid, "air_genre_name": genre, "air_area_name": name,
                       "latitude": lat, "longitude": lon})
        level = rng.normal(np.log(20), 0.45)
        week = rng.normal(0, 0.10, 7) + rng.uniform(0, 0.45) * np.isin(np.arange(7), [4, 5])
        e_hol, e_rain, e_temp = rng.normal(0.05, 0.15), rng.normal(-0.05, 0.08), rng.normal(0, 0.004)
        drift = np.zeros(n_days)
        for t in range(1, n_days):
            drift[t] = 0.97 * drift[t - 1] + rng.normal(0, 0.03)
        temp, rain = weather[a]
        mu = np.exp(level + week[dow] + e_hol * hol + e_rain * (rain >= 10) + e_temp * (temp - 16)
                    + drift + area_shock[a])
        shape = rng.uniform(4, 25)                       # độ dao động riêng của quán
        y = np.maximum(rng.poisson(rng.gamma(shape, mu / shape)), 1)
        open_rate = rng.uniform(0.70, 0.99)
        is_open = (rng.random(n_days) < open_rate) & (dow != rng.integers(7) if rng.random() < 0.3 else True)
        share_air, share_hpg = rng.uniform(0.05, 0.35), rng.uniform(0.0, 0.2)
        hid = None
        if rng.random() < 0.7:
            hid = f"hpg_sim{i:05d}"
            relation.append({"air_store_id": sid, "hpg_store_id": hid})
            hpg_info.append({"hpg_store_id": hid, "hpg_genre_name": genre, "hpg_area_name": name,
                             "latitude": lat, "longitude": lon})
        for t in np.flatnonzero(is_open):
            visits.append({"air_store_id": sid, "visit_date": days[t].date(), "visitors": int(y[t])})
            n_air_res = rng.binomial(y[t], share_air)
            reservations(air_res, "air_store_id", sid, days[t], n_air_res)
            if hid:
                reservations(hpg_res, "hpg_store_id", hid, days[t], rng.binomial(y[t] - n_air_res, share_hpg))
        meta.append((sid, a, is_open.mean()))

    for j in range(n_hpg_extra):                          # quán HPG lân cận, không khớp AIR
        a = rng.integers(len(AREAS))
        name, lat, lon = AREAS[a]
        hid = f"hpg_near{j:05d}"
        hpg_info.append({"hpg_store_id": hid, "hpg_genre_name": GENRES[rng.integers(len(GENRES))],
                         "hpg_area_name": name, "latitude": lat + rng.normal(0, 0.015),
                         "longitude": lon + rng.normal(0, 0.015)})
        mean = rng.gamma(2, 1.5) * np.exp(area_shock[a] + 0.2 * np.isin(dow, [4, 5]))
        for t in np.flatnonzero(rng.random(n_days) < 0.5):
            reservations(hpg_res, "hpg_store_id", hid, days[t], rng.poisson(mean[t]))

    # 45 quán có thời tiết: bốc ngẫu nhiên trong các quán mở đủ đều
    good = [(s, a) for s, a, r in meta if r >= 0.86]
    if len(good) < 45:
        good = [(s, a) for s, a, r in sorted(meta, key=lambda m: -m[2])[:45]]
    chosen = [good[k] for k in rng.choice(len(good), 45, replace=False)]
    wx = []
    for sid, a in chosen:
        temp, rain = weather[a]
        wx.append(pd.DataFrame({
            "air_store_id": sid, "calendar_date": days, "station_id": f"sim_station_{a}", "khoang_cach_km": 2.0,
            "avg_temperature": temp, "high_temperature": temp + 4, "low_temperature": temp - 4,
            "precipitation": rain, "hours_sunlight": np.where(rain > 0, 1.0, 7.0),
            "solar_radiation": np.where(rain > 0, 6.0, 15.0), "avg_wind_speed": rng.gamma(4, 0.6, n_days),
            "avg_humidity": np.where(rain > 0, 80, 60) + rng.normal(0, 6, n_days),
            "avg_vapor_pressure": 6 + 0.4 * temp, "avg_sea_pressure": 1013 + rng.normal(0, 6, n_days),
            "cloud_cover": np.where(rain > 0, 9.0, 4.0), "deepest_snowfall": np.nan, "total_snowfall": np.nan}))

    tables = {"air_visit_data": visits, "air_reserve": air_res, "hpg_reserve": hpg_res,
              "store_id_relation": relation, "air_store_info": stores, "hpg_store_info": hpg_info,
              "date_info": pd.DataFrame({"calendar_date": cal_days.date, "day_of_week": cal_days.day_name(),
                                         "holiday_flg": holiday})}
    for name, data in tables.items():
        pd.DataFrame(data).to_csv(out / f"{name}.csv", index=False)
    pd.concat(wx).round(2).to_csv(out / "quan_thoi_tiet.csv", index=False, encoding="utf-8-sig")
    (out / "SIMULATED").write_text(f"seed={seed}\n")
    print(f"Đã sinh dữ liệu mô phỏng (seed={seed}) vào {out.resolve()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("data_sim"))
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args()
    main(args.out, args.seed)
